#!/usr/bin/env python3
"""A run with coding rules (decision_eval.py build --rules) or CIHI standards (build --standards) against the same build
without them. Read-only.

  python3 rules_eval.py parity --base BASE_RUN --rules-run RULES_RUN [--show 3]
  python3 rules_eval.py flips  --base BASE_RUN --rules-run RULES_RUN [--model DREX] [--sources "A"] [--examples 15]

parity (before any GPU run): every request of RULES_RUN must equal BASE_RUN's request of the same id in every field;
the context may differ only by the rules block added at its end, and that block must be exactly the one rebuilt now from
the rules file recorded in RULES_RUN/build_meta.json (its sha256 is checked). Prints counts; --show N prints N blocks
alone (CIHI text and codes, no note text).

flips (after the run): stage 1's top code with and without the rules, per request ('original' order): fixed (wrong ->
right), broken (right -> wrong), net, and an exact McNemar p over the fixed/broken counts. Split by what the block held,
with BASE's pick as the reference point:
  no block               the request is unchanged (any flip is run-to-run noise)
  ref + pick covered     the block has a rule on the reference code and one on BASE's pick
  ref covered only       a rule on the reference code, none on BASE's pick
  pick covered only      a rule on BASE's pick, none on the reference code
  other codes only       rules only on other listed codes (the risky group for right picks)
Then the rules behind the flips (a rule counts for a flip when it covers the reference, BASE's pick or the new pick) and
the most frequent code pairs. Codes, counts and rule texts only. Standard library only.
A --prompt stage2 run (both runs built with it) holds the block inside the context, before "<entity>", and asks
stage2_prompt.QUESTION_STANDARDS where a block is shown (QUESTION otherwise); parity checks both.
For a --standards run, a "rule" is a direction shown in the request's block (cihi_block.py's choice under the build's
character limit), named by its title, level and sheet rows; it covers the listed codes in its "applies to".
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402
import cihi_block  # noqa: E402
import stage2_prompt  # noqa: E402
from decision_eval import SOURCES, load_rules, plain, rules_block, sha  # noqa: E402
from hier_build import load_run, ranked_keys, stop  # noqa: E402
from run_decision_model import model_view, parse_sources, retriever_rankings  # noqa: E402

GROUPS = ("no block", "ref + pick covered", "ref covered only", "pick covered only", "other codes only")


def read_requests(run):
    p = Path(run) / "requests.jsonl"
    if not p.is_file():
        stop(f"{p} not found")
    return {r["request_id"]: r for r in map(json.loads, open(p, encoding="utf8"))}


class Blocks:
    """The block a run's build added, rebuilt from the file recorded in its build_meta.json (sha256 checked):
    block(codes) -> (text appended to the context, number of rules/directions); covered(codes) -> {listed code: ids of the
    rules/directions in the block that cover it}; text[id] -> its name; top: how many of the ranking's codes it reads."""

    def __init__(self, run, override=None):
        meta = json.loads((Path(run) / "build_meta.json").read_text())
        self.stage2 = meta.get("prompt") == "stage2"
        self.kind = "rules" if meta.get("rules") else "standards" if meta.get("standards") else None
        if self.kind is None:
            stop(f"{run} was not built with --rules or --standards")
        path = override or meta[self.kind]
        if not Path(path).is_file():
            stop(f"the {self.kind} file {path} is not found (give its new path with --rules FILE; for a "
                 f"--standards run, the standards file)")
        if sha(path) != meta[f"{self.kind}_sha256"]:
            stop(f"{path} differs from the {self.kind} file {run} was built with (sha256 in build_meta.json)")
        if self.kind == "rules":
            self.rules_of, self.text, _ = load_rules(path, meta["rules_keep_dated"])
            self.top, self.desc = meta["rules_top"], f"rules: {meta['rules_distinct']} distinct"
        else:
            self.rows = cihi_block.load_standards(path, meta["standards_levels"])
            self.max_chars, self.top = meta["standards_max_chars"], meta["standards_top"]
            self.desc, self.text = f"standards: {len(self.rows)} directions, at most {self.max_chars} characters", {}

    def block(self, codes):
        if self.kind == "rules":
            return rules_block(codes, self.rules_of, self.text)
        blk, k, _ = cihi_block.standards_block(codes, self.rows, self.max_chars)
        return ("\n\n" + blk if k else ""), k

    def expected(self, base_state, codes):
        """(the context the block run should hold for a base request with base_state, number of rules/directions)."""
        blk, k = self.block(codes)
        if not k:
            return base_state, 0
        if not self.stage2:
            return base_state + blk, k
        parts = stage2_prompt.parse_context(base_state)
        if parts is None or parts[1]:
            return None, k   # not a stage-2 context without a block: cannot be the base
        return stage2_prompt.context(parts[0], blk[2:], parts[2]), k

    def covered(self, codes):
        if self.kind == "rules":
            return {c: set(self.rules_of.get(plain(c), ())) for c in codes if self.rules_of.get(plain(c))}
        out = collections.defaultdict(set)
        for d in cihi_block.select_standards(codes, self.rows, self.max_chars):
            if d["shown"]:
                rid = f"{d['title']} ({d['level']} level; sheet rows {','.join(map(str, d['sheet_rows']))})"
                self.text[rid] = rid
                for c in d["applies_to"]:
                    out[c].add(rid)
        return dict(out)


def cmd_parity(args):
    blocks = Blocks(args.rules_run, args.rules)
    base, new = read_requests(args.base), read_requests(args.rules_run)
    base_meta = json.loads((Path(args.base) / "build_meta.json").read_text())
    if (base_meta.get("prompt") == "stage2") != blocks.stage2:
        stop("one run was built with --prompt stage2 and the other without; compare runs built the same way")
    missing = sorted(set(new) - set(base))
    if missing:
        stop(f"{len(missing)} request(s) of the rules run are not in the base run (first: {missing[:3]})")
    rankings = retriever_rankings(new.values())
    c, bad, shown = collections.Counter(), [], 0
    for i, r in new.items():
        b = base[i]
        st_new, st_base = r["record"]["state"], b["record"]["state"]
        qid = lh_core.QUESTION_ID
        rest = lambda x: {**x, "record": {**x["record"], "state": None, "questions": {  # noqa: E731
            qid: {**x["record"]["questions"][qid], "instructions": None}}}}
        if rest(r) != rest(b):
            c["other field differs"] += 1
            bad.append(i)
            continue
        want, k = blocks.expected(st_base, rankings[(r["entity_id"], r["source"])][:blocks.top])
        q_new, q_base = r["record"]["questions"][qid]["instructions"], b["record"]["questions"][qid]["instructions"]
        if q_new != (stage2_prompt.question(bool(k)) if blocks.stage2 else q_base):
            c["question differs"] += 1
            bad.append(i)
            continue
        blk = blocks.block(rankings[(r["entity_id"], r["source"])][:blocks.top])[0]
        if st_new == st_base:
            c["no block, identical" if not k else "block expected, none found"] += 1
            if k:
                bad.append(i)
        elif k and st_new == want:
            c["base context + expected block"] += 1
            if shown < args.show and r["order"] == "original":
                shown += 1
                print(f"--- {r['source']} (block {len(blk)} characters, {k} {blocks.kind})\n{blk.strip()}\n")
        else:
            c["context differs otherwise"] += 1
            bad.append(i)
    print(f"parity: {len(new)} requests of {Path(args.rules_run).name} vs {Path(args.base).name} "
          f"({blocks.desc}, first {blocks.top} codes)")
    for k_, v in c.most_common():
        print(f"  {k_:<32} {v}")
    print("PASS" if not bad else f"FAIL: {len(bad)} request(s), first: {bad[:5]}")
    sys.exit(1 if bad else 0)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def cmd_flips(args):
    blocks = Blocks(args.rules_run, args.rules)
    bm, breqs, bpreds, _, _ = load_run(Path(args.base).resolve(), args.model)
    nm, nreqs, npreds, _, _ = load_run(Path(args.rules_run).resolve(), args.model)
    limit = lh_core.MODELS_INFO[args.model]["max_options"]
    rank_b, rank_n = retriever_rankings(breqs.values()), retriever_rankings(nreqs.values())
    have = sorted({nreqs[i]["source"] for i in npreds})
    sources = [s for s in SOURCES if s in have and (not args.sources or s in args.sources)]
    if not sources:
        stop(f"no predictions of {args.model} in {args.rules_run} for the asked sources")
    top1 = lambda r, p, rk: ranked_keys(model_view(r, limit, rk) if r["n_options"] > limit else r, p)[0]  # noqa: E731
    rule_fx, rule_br = collections.Counter(), collections.Counter()
    pair_fx, pair_br = collections.Counter(), collections.Counter()
    for s in sources:
        g = {k: collections.Counter() for k in GROUPS + ("all",)}
        lacking = 0
        for i, r in nreqs.items():
            if r["source"] != s or r["order"] != "original" or i not in npreds:
                continue
            if i not in bpreds:
                lacking += 1
                continue
            gt = r["gt_code"]
            pb, pn = top1(breqs[i], bpreds[i], rank_b), top1(r, npreds[i], rank_n)
            covered = blocks.covered(rank_n[(r["entity_id"], s)][:blocks.top])   # code in the block -> its rules
            ref_c, pick_c = gt in covered, pb in covered
            grp = ("no block" if not covered else "ref + pick covered" if ref_c and pick_c and gt != pb
                   else "ref covered only" if ref_c else "pick covered only" if pick_c else "other codes only")
            for k in (grp, "all"):
                x = g[k]
                x["n"] += 1
                x["base"] += pb == gt
                x["rules"] += pn == gt
                x["fixed"] += pb != gt and pn == gt
                x["broken"] += pb == gt and pn != gt
                x["moved, both wrong"] += pb != gt and pn != gt and pb != pn
            if (pb == gt) != (pn == gt):
                fixed = pn == gt
                for rid in set().union(*(covered.get(c, set()) for c in {gt, pb, pn})):
                    (rule_fx if fixed else rule_br)[rid] += 1
                (pair_fx if fixed else pair_br)[(gt, pb if fixed else pn)] += 1
        print(f"\n{s} ({args.model}, original order): stage-1 top code, {Path(args.base).name} -> "
              f"{Path(args.rules_run).name}" + (f"; {lacking} request(s) without a base prediction skipped" if lacking else ""))
        print(f"  {'group':<20} {'n':>5} {'@1 base':>8} {'@1 rules':>9} {'fixed':>6} {'broken':>7} {'net':>5} "
              f"{'McNemar p':>10} {'moved, both wrong':>18}")
        for k in GROUPS + ("all",):
            x = g[k]
            if not x["n"]:
                continue
            print(f"  {k:<20} {x['n']:>5} {x['base'] / x['n']:>8.3f} {x['rules'] / x['n']:>9.3f} {x['fixed']:>6} "
                  f"{x['broken']:>7} {x['fixed'] - x['broken']:>+5} {mcnemar(x['fixed'], x['broken']):>10.3g} "
                  f"{x['moved, both wrong']:>18}")
    print("\n  groups use the base run's pick: 'pick covered' = a rule on the code stage 1 chose without rules")
    for name, cnt, other in (("fixed", rule_fx, rule_br), ("broken", rule_br, rule_fx)):
        if cnt:
            print(f"\n  rules behind the {name} requests (also counted: the other side):")
            for rid, m in cnt.most_common(args.examples):
                t = " ".join(blocks.text[rid].split())
                print(f"    {name} {m:3d} / {'broken' if name == 'fixed' else 'fixed'} {other[rid]:3d}  "
                      f"{t[:100]}{'...' if len(t) > 100 else ''}")
    for name, cnt, arrow in (("fixed", pair_fx, "reference <- base pick"), ("broken", pair_br, "reference -> new pick")):
        if cnt:
            print(f"\n  {name}, {arrow}:")
            for (a, b), m in cnt.most_common(args.examples):
                print(f"    {m:4d}  {a} {'<-' if name == 'fixed' else '->'} {b}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("parity", "flips"):
        s = sub.add_parser(name)
        s.add_argument("--base", required=True, help="the run built without --rules (e.g. drex_med_desc_notewin500)")
        s.add_argument("--rules-run", required=True, help="the same build with --rules")
        s.add_argument("--rules", help="the rules file, if it moved since the build (its sha256 must match)")
    sub.choices["parity"].add_argument("--show", type=int, default=0, help="print N blocks (original order)")
    f = sub.choices["flips"]
    f.add_argument("--model", default="DREX", type=str.upper, choices=list(lh_core.MODELS_INFO))
    f.add_argument("--sources", type=parse_sources, default=None, metavar="'A B'")
    f.add_argument("--examples", type=int, default=15)
    args = ap.parse_args()
    {"parity": cmd_parity, "flips": cmd_flips}[args.cmd](args)


if __name__ == "__main__":
    main()
