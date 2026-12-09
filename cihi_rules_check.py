#!/usr/bin/env python3
"""Before any DM run with coding rules: how often would the rules (cihi_rules.py's jsonl) be shown, how large would the
rules block be, and which stage-1 errors could they speak to. Read-only, CPU only.

  python3 cihi_rules_check.py --dm-run RUN --rules .../cihi_rules.jsonl [--model DREX] [--top 20] [--sources "A B"]
                              [--keep-dated] [--examples 15]

RUN is a finished stage-1 DM run (e.g. drex_med_desc_notewin500). For each source, over the 'original' requests as the
model read them (a list longer than the model's limit is cut to the retriever's first codes, as in the reports):

  who gets a block   a request gets a rules block when a code in its list has a rule. Two scopes: the whole list the
                     model read, and the retriever's first --top codes (a cut list). Block size = distinct rules, and
                     characters as it would be shown ("- [codes] text" per rule).
  errors             stage 1's top code is wrong. ref ruled / pick ruled = a rule covers the reference / the pick.
                     differ = the two codes' rules differ (a rule only one of them has): only there can a rule point
                     away from the pick and toward the reference. ref not in list: no rule can help.
  right picks        pick ruled; 'other ruled' = another code in the list has a rule the pick does not (a rule could
                     pull the model off a right answer).
  @1 with / without  stage 1's @1 on the requests that would / would not get a block (whole list).

A rule with an 'effective' date (taking effect after the reference codes were assigned) is left out unless
--keep-dated. Prints codes, counts and the first characters of rule texts (CIHI text, no patient text).
Standard library only.
"""
import argparse
import collections
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402
from decision_eval import SOURCES, plain  # noqa: E402
from hier_build import load_run, ranked_keys, stop  # noqa: E402
from run_decision_model import model_view, parse_sources, retriever_rankings  # noqa: E402


def load_rules(path, keep_dated):
    """code -> frozenset of rule ids; rule id -> text; and how many dated rules were left out."""
    rules_of, text_id, dated = {}, {}, set()
    with open(path, encoding="utf8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            if "code" not in d or not isinstance(d.get("rules"), list):
                stop(f"{path} line {n}: not a cihi_rules.py line (needs 'code' and 'rules')")
            ids = set()
            for r in d["rules"]:
                if r.get("effective") and not keep_dated:
                    dated.add(r["text"])
                    continue
                ids.add(text_id.setdefault(r["text"], len(text_id)))
            code = plain(d["code"])
            if code in rules_of:
                stop(f"{path}: code {code} appears twice")
            if ids:
                rules_of[code] = frozenset(ids)
    return rules_of, {i: t for t, i in text_id.items()}, len(dated)


def block(codes, rules_of, text):
    """The distinct rules over `codes` and the block's characters as it would be shown."""
    by_rule = collections.defaultdict(list)
    for c in codes:
        for i in rules_of.get(plain(c), ()):
            by_rule[i].append(c)
    chars = sum(len(f"- [{', '.join(cs)}] {text[i]}\n") for i, cs in by_rule.items())
    return len(by_rule), chars


def spread(xs):
    if not xs:
        return "-"
    xs = sorted(xs)
    return f"{statistics.median(xs):g} / {xs[int(0.9 * (len(xs) - 1))]:g} / {xs[-1]:g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dm-run", required=True, help="the finished stage-1 DM run")
    ap.add_argument("--rules", required=True, help="cihi_rules.jsonl from cihi_rules.py")
    ap.add_argument("--model", default="DREX", type=str.upper, choices=list(lh_core.MODELS_INFO))
    ap.add_argument("--top", type=int, default=20, help="the cut-list scope: the retriever's first codes (default 20)")
    ap.add_argument("--sources", type=parse_sources, default=None, metavar="'A B C'")
    ap.add_argument("--keep-dated", action="store_true", help="also use rules with an effective date")
    ap.add_argument("--examples", type=int, default=15, help="rules and code pairs listed under 'differ' (default 15)")
    args = ap.parse_args()

    rules_of, text, n_dated = load_rules(args.rules, args.keep_dated)
    if not rules_of:
        stop(f"no rules read from {args.rules}")
    print(f"rules: {len(text)} distinct over {len(rules_of)} codes"
          + (f"; {n_dated} dated rule(s) left out (--keep-dated to use)" if n_dated else ""))

    run = Path(args.dm_run).resolve()
    meta, reqs, preds, _, _ = load_run(run, args.model)
    if meta.get("made_by") == "hier_build.py":
        stop(f"{run} is a hierarchical step; give the stage-1 run")
    limit = lh_core.MODELS_INFO[args.model]["max_options"]
    rankings = retriever_rankings(reqs.values())
    have = sorted({r["source"] for r in reqs.values()})
    sources = [s for s in SOURCES if s in have and (not args.sources or s in args.sources)]
    if args.sources and set(args.sources) - set(sources):
        stop(f"source(s) {sorted(set(args.sources) - set(sources))} are not in {run}")
    R = lambda c: rules_of.get(plain(c), frozenset())  # noqa: E731

    rule_hits, pair_hits = collections.Counter(), collections.Counter()
    rows = []
    for s in sources:
        c = collections.Counter()
        sizes = {"list": [], "top": []}
        chars = {"list": [], "top": []}
        n_opts = []
        for r in reqs.values():
            if r["source"] != s or r["order"] != "original" or r["request_id"] not in preds:
                continue
            view = model_view(r, limit, rankings) if r["n_options"] > limit else r
            order = ranked_keys(view, preds[r["request_id"]])
            shown = view["codes"]
            gt, pick = r["gt_code"], order[0]
            c["n"] += 1
            n_opts.append(len(shown))
            for scope, codes in (("list", shown), ("top", rankings[(r["entity_id"], s)][:args.top])):
                k, ch = block(codes, rules_of, text)
                if k:
                    c[f"block_{scope}"] += 1
                    sizes[scope].append(k)
                    chars[scope].append(ch)
            has = any(R(x) for x in shown)
            if pick == gt:
                c["right"] += 1
                c["right_block" if has else "right_noblock"] += 1
                c["right_pick_ruled"] += bool(R(pick))
                c["right_other_ruled"] += any(R(x) - R(pick) for x in shown if x != pick)
                continue
            c["err"] += 1
            c["err_block" if has else "err_noblock"] += 1
            if gt not in shown:
                c["err_out"] += 1
                continue
            a, b = R(gt), R(pick)
            c["ref_ruled"] += bool(a)
            c["pick_ruled"] += bool(b)
            c["either"] += bool(a or b)
            if a != b:
                c["differ"] += 1
                c["differ_same_cat"] += gt[:3] == pick[:3]
                pair_hits[(gt, pick)] += 1
                for i in a ^ b:
                    rule_hits[i] += 1
        if c["n"]:
            rows.append((s, c, sizes, chars, n_opts))

    pct = lambda x, d: f"{x} ({x / d:.1%})" if d else "0"  # noqa: E731
    acc = lambda x, d: f"{x / d:.3f}" if d else "-"  # noqa: E731
    print(f"\nstage 1: {run.name} ({args.model}); whole list = the options the model read; top = retriever's first "
          f"{args.top}")
    print(f"\n1) who gets a rules block (size: median / p90 / max)")
    print(f"  {'source':<16} {'n':>5} {'options':>8} | {'block, whole list':>18} {'rules':>12} {'characters':>18} | "
          f"{f'block, top {args.top}':>16} {'rules':>10} {'characters':>16}")
    for s, c, sz, ch, no in rows:
        print(f"  {s:<16} {c['n']:>5} {statistics.median(no):>8g} | {pct(c['block_list'], c['n']):>18} "
              f"{spread(sz['list']):>12} {spread(ch['list']):>18} | {pct(c['block_top'], c['n']):>16} "
              f"{spread(sz['top']):>10} {spread(ch['top']):>16}")
    print(f"\n2) stage-1 errors (ref not in list: no rule can help; the rest are over errors with the reference in the list)")
    print(f"  {'source':<16} {'@1':>6} {'errors':>6} {'ref not in list':>16} | {'ref ruled':>12} {'pick ruled':>12} "
          f"{'either':>12} {'differ':>12} {'differ, same cat':>17}")
    for s, c, *_ in rows:
        e = c["err"] - c["err_out"]
        print(f"  {s:<16} {c['right'] / c['n']:>6.3f} {c['err']:>6} {pct(c['err_out'], c['err']):>16} | "
              f"{pct(c['ref_ruled'], e):>12} {pct(c['pick_ruled'], e):>12} {pct(c['either'], e):>12} "
              f"{pct(c['differ'], e):>12} {c['differ_same_cat']:>17}")
    print(f"\n3) right picks, and @1 with / without a block (whole list)")
    print(f"  {'source':<16} {'right':>6} {'pick ruled':>14} {'other ruled':>14} | {'@1 with block':>14} "
          f"{'@1 without':>11}")
    for s, c, *_ in rows:
        w, wo = c["right_block"] + c["err_block"], c["right_noblock"] + c["err_noblock"]
        print(f"  {s:<16} {c['right']:>6} {pct(c['right_pick_ruled'], c['right']):>14} "
              f"{pct(c['right_other_ruled'], c['right']):>14} | {acc(c['right_block'], w):>6} (n={w}) "
              f"{acc(c['right_noblock'], wo):>6} (n={wo})")
    print("\n  differ = reference and pick are covered by different rules (the only errors a rule could move toward the"
          "\n  reference); other ruled = a right pick where another listed code has a rule the pick lacks (could mislead)")
    if rule_hits:
        print(f"\n  rules behind 'differ' (all sources; count = errors):")
        for i, m in rule_hits.most_common(args.examples):
            t = " ".join(text[i].split())
            print(f"    {m:4d}  {t[:110]}{'...' if len(t) > 110 else ''}")
        print(f"\n  reference <- pick behind 'differ' (all sources; count = errors):")
        for (g, p), m in pair_hits.most_common(args.examples):
            print(f"    {m:4d}  {g} <- {p}   ref rules {len(R(g))}, pick rules {len(R(p))}")


if __name__ == "__main__":
    main()
