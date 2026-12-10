#!/usr/bin/env python3
"""Examples for the failure analysis: a few entities from each group, with both lists side by side.

  python3 failure_examples.py --retriever-dir PICKER_RESULTS_DIR/LLM15k_on_retriever_fusion \
      --dm-dir PICKER_RESULTS_DIR/LLM15k_on_DM_nonote --source rrf_csv+fsn+syn

Reads the same two picker folders as failure_analysis.py (reads only). Writes one new file, examples.md, in a new
folder (--out-dir, default <dm-dir>/failure_examples_<UTC time>), and prints only where it saved it.

For each group below it picks --per-group entities at random (--seed), spread over the LLM's outcomes (right or wrong
on each list), and shows: the right code, the retriever's and the DM's top K (codes and their descriptions, side by
side), which codes share the right code's category, the DM's first code and confidence, and the LLM's pick on each
list. The groups (K = --k, DM = --dm):
  Part A, where the right code is (A1-A4 split all entities; A5 cuts across them):
  A1 both top-K lists contain the right code   A2 only the DM's top K           A3 only the retriever's top K
  A4 neither top K                             A5 the two lists share fewer than a quarter of their codes
  Part B, what the LLM did (groups overlap):
  B1 LLM right with the retriever's list, wrong with the DM's list (the right code is in both)
  B2 LLM wrong: chose the "unspecified" code of the right category instead of the specific right code
  B3 the DM's first code wrong, LLM right with the DM's list (the LLM fixed the DM)
  B4 the DM's first code right, LLM wrong with the DM's list (the LLM broke the DM)

The file holds ids, codes and code descriptions (the code dictionary). With --with-entity-text it also holds each
entity's text from the predictions file: patient text, so the file must then stay on this server. Never note text.
Standard library only.
"""
import argparse
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from decision_eval import load_descriptions  # noqa: E402
from failure_analysis import RETRIEVER, dm_confidence, load_picker, request_ids, sha256, show, stop  # noqa: E402
from picker_report import dotless  # noqa: E402


def cell_text(text):
    return (text or "").replace("|", "/").replace("\n", " ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retriever-dir", required=True, help="picker folder built with --candidates retriever")
    ap.add_argument("--dm-dir", required=True, help="picker folder built on DM candidates")
    ap.add_argument("--source", default="rrf_csv+fsn+syn")
    ap.add_argument("--dm", default="DREX", help="the DM whose list is compared (default DREX)")
    ap.add_argument("--k", type=int, default=20, help="the list length the LLM saw (default 20)")
    ap.add_argument("--per-group", type=int, default=4, help="examples per group (default 4)")
    ap.add_argument("--seed", type=int, default=0, help="seed for choosing the examples (default 0)")
    ap.add_argument("--with-entity-text", action="store_true",
                    help="also write each entity's text (patient text: keep the file on this server)")
    ap.add_argument("--out-dir", default=None, help="a new folder (default <dm-dir>/failure_examples_<UTC time>)")
    args = ap.parse_args()
    if args.k < 1 or args.per_group < 1:
        stop("--k and --per-group must be 1 or more")

    R = load_picker(args.retriever_dir, args.source)
    D = load_picker(args.dm_dir, args.source)
    if R["settings"].get("candidates") != "retriever" or list(R["truth"]) != [RETRIEVER]:
        stop(f"{R['dir']} is not a --candidates retriever build")
    if D["settings"].get("candidates", "dm") != "dm":
        stop(f"{D['dir']} is not a build on DM candidates")
    dm, k = args.dm, args.k
    if dm not in D["truth"]:
        stop(f"{D['dir']} has no {dm} entities for {args.source} (it has {' '.join(D['truth'])})")
    for folder, lst in ((R, RETRIEVER), (D, dm)):
        if (lst, k) not in folder["preds"]:
            stop(f"{folder['dir']} has no finished predictions for {lst} K={k}")
    pr, pd = R["preds"][(RETRIEVER, k)], D["preds"][(dm, k)]
    tr, td = R["truth"][RETRIEVER], D["truth"][dm]
    ents = sorted(set(pr) & set(pd))
    if not ents:
        stop("the two folders have no entity in common")

    s = D["settings"]
    desc_path = Path(s["descriptions"])
    # the DM build's sha256, or the one picker_build.py checked when the file had changed since (descriptions_sha256_now)
    if not desc_path.is_file() or sha256(desc_path) not in {s["descriptions_sha256"], s.get("descriptions_sha256_now")}:
        stop(f"{desc_path} is missing or has changed since the picker build (sha256 differs)")
    desc, pretty = {}, {}
    for code, text in load_descriptions(desc_path).items():
        desc.setdefault(dotless(code), text)
        pretty.setdefault(dotless(code), code)
    unspec = {c: "unspecified" in t.lower() for c, t in desc.items()}

    req_of = request_ids(s["dm_run"], args.source, s["order"], s["requests_sha256"])
    conf = dm_confidence(s["dm_run"], dm, req_of, s["predictions_sha256"][dm])

    rows = {}
    for e in ents:
        gt = dotless(tr[e]["gt_code"])
        if dotless(td[e]["gt_code"]) != gt or dotless(pr[e]["icd_code"]) != gt or dotless(pd[e]["icd_code"]) != gt:
            stop(f"entity {e} has different reference codes in the two folders: are they built on the same data?")
        if e not in conf:
            stop(f"entity {e} has no {dm} result in {s['dm_run']}")
        lr, ld = [dotless(c) for c in pr[e]["top_k"]], [dotless(c) for c in pd[e]["top_k"]]
        rows[e] = {"gt": gt, "lr": lr, "ld": ld, "pick_r": dotless(pr[e]["llm_icd_code"]),
                   "pick_d": dotless(pd[e]["llm_icd_code"]), "dm_top1": dotless(td[e]["dm_top1"]),
                   "p1": conf[e][1], "margin": conf[e][2], "note_id": pd[e].get("note_id", ""),
                   "text": pd[e].get("entity_text", "")}

    def in_r(v):
        return v["gt"] in v["lr"]

    def in_d(v):
        return v["gt"] in v["ld"]

    def shared(v):
        return len(set(v["lr"]) & set(v["ld"])) / k

    R_, D_ = "the retriever's", f"{show(dm)}'s"
    nm = show(dm).replace("DM - ", "")   # "Drex"
    groups = [
        # part A: where the right code is (A1-A4 split all entities; A5 cuts across them)
        (f"A1. Both top-{k} lists contain the right code",
         f"The right code is in the retriever's top {k} and in {nm}'s top {k}.",
         lambda v: in_r(v) and in_d(v)),
        (f"A2. Only {nm}'s top {k} contains the right code",
         f"{nm}'s top {k} has the right code; the retriever's top {k} does not. These are the only entities where "
         f"{nm}'s list gives the LLM a chance the retriever's list does not.",
         lambda v: in_d(v) and not in_r(v)),
        (f"A3. Only the retriever's top {k} contains the right code",
         f"The retriever's top {k} has the right code; {nm} pushed it out of its top {k}.",
         lambda v: in_r(v) and not in_d(v)),
        (f"A4. Neither top {k} contains the right code",
         f"Neither list has the right code, so the LLM cannot be right on either. Is the right code close to what "
         "the lists hold?",
         lambda v: not in_r(v) and not in_d(v)),
        (f"A5. The two top-{k} lists share fewer than {math.ceil(k / 4)} codes",
         f"The lists have little in common: {nm} brought in mostly other codes. These entities also belong to one "
         "of A1-A4.",
         lambda v: shared(v) < 0.25),
        # part B: what the LLM did (groups overlap)
        (f"B1. LLM right with the retriever's list, wrong with {nm}'s list",
         f"The right code is in both lists. The LLM picks it from the retriever's list but picks another code from "
         f"{nm}'s list. Look at what {nm} added: often codes of the same category (marked *same cat.*).",
         lambda v: in_r(v) and in_d(v) and v["pick_r"] == v["gt"] and v["pick_d"] != v["gt"]),
        (f"B2. LLM wrong: chose the \"unspecified\" code instead of the specific right code",
         f"From {nm}'s list, the LLM picks a code of the right category whose description says \"unspecified\", "
         "while the right code is more specific. The picker prompt tells the LLM to prefer the unspecified code.",
         lambda v: v["pick_d"] and v["pick_d"] != v["gt"] and v["pick_d"][:3] == v["gt"][:3]
         and unspec.get(v["pick_d"], False) and not unspec.get(v["gt"], False)),
        (f"B3. {nm}'s first code wrong, LLM right (the LLM fixed {nm})",
         f"{nm}'s first code is wrong; the LLM, given {nm}'s list, picks the right code. Note {nm}'s confidence: "
         "fixes happen mostly when it is low.",
         lambda v: v["dm_top1"] != v["gt"] and v["pick_d"] == v["gt"]),
        (f"B4. {nm}'s first code right, LLM wrong (the LLM broke {nm})",
         f"{nm}'s first code is right; the LLM, given {nm}'s list, changes it to a wrong code.",
         lambda v: v["dm_top1"] == v["gt"] and v["pick_d"] != v["gt"]),
    ]

    def outcome(v):
        return (f"LLM {'right' if v['pick_r'] == v['gt'] else 'wrong'} on the retriever's list, "
                f"{'right' if v['pick_d'] == v['gt'] else 'wrong'} on {nm}'s list")

    def choose(m):
        """Up to --per-group entities, spread over the outcomes: one from each outcome in turn (random within)."""
        by = {}
        for e in rng.sample(m, len(m)):
            by.setdefault(outcome(rows[e]), []).append(e)
        keys, picked = sorted(by), []
        while len(picked) < min(args.per_group, len(m)):
            for key in keys:
                if by[key] and len(picked) < args.per_group:
                    picked.append(by[key].pop())
        return picked

    def fmt(c):
        return pretty.get(c, c) if c else "(no answer)"

    def mark(c, v, pick):
        tags = []
        if c == v["gt"]:
            tags.append("**RIGHT**")
        elif c[:3] == v["gt"][:3]:
            tags.append("same cat.")
        if c == pick:
            tags.append("**← LLM**")
        return ", ".join(tags)

    def pick_line(name, pick, v, shown):
        where = f"position {shown.index(pick) + 1}" if pick in shown else "not in the list"
        verdict = "right" if pick == v["gt"] else ("wrong, same category" if pick[:3] == v["gt"][:3] else "wrong")
        return f"- LLM pick, given {name} list: `{fmt(pick)}` ({where}; {verdict}) {cell_text(desc.get(pick, ''))}"

    rng = random.Random(args.seed)
    md = [f"# Failure analysis examples: {args.source}, K={k}, {show(dm)}\n",
          f"Made {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by failure_examples.py from "
          f"`{R['dir']}` and `{D['dir']}`. Entities in both: {len(ents)}. Examples chosen at random (seed {args.seed}).\n",
          ("**This file holds patient text (the entity text). Keep it on this server.**\n" if args.with_entity_text
           else "Holds ids, codes and code descriptions only (no patient text).\n"),
          "How to read an example: the two lists are the codes the LLM saw, in order. **RIGHT** = the reference code. "
          "*same cat.* = shares the right code's first 3 characters (its category, for example E11 for type 2 "
          "diabetes). **← LLM** = the code the LLM picked from that list.\n"]
    members = [[e for e in ents if test(rows[e])] for _, _, test in groups]
    n_all = len(ents)
    for part, head in (("A", f"**Part A: where the right code is.** Each of the {n_all} entities (diagnosis mentions) "
                             "is in exactly one of A1-A4, so they add up to all of them. A5 cuts across A1-A4."),
                       ("B", f"**Part B: what the LLM did.** These groups overlap with Part A and with each other, so "
                             f"they do not add up. B2-B4 use the LLM's pick from {nm}'s top {k}.")):
        md.append(head + "\n")
        md.append("| Group | Entities | Share of all | Examples shown |\n|---|---|---|---|")
        for (title, _, _), m in zip(groups, members):
            if title.startswith(part):
                md.append(f"| {title} | {len(m)} | {len(m) / n_all:.1%} | {min(args.per_group, len(m))} |")
        md.append("")
    for (title, explain, _), m in zip(groups, members):
        md.append(f"\n## {title}\n\n{explain} Entities in this group: {len(m)} of {n_all}.\n")
        for i, e in enumerate(choose(m), 1):
            v = rows[e]
            md.append(f"### {title.split('.')[0]}.{i}: entity `{e}` (note `{v['note_id']}`): {outcome(v)}\n")
            if args.with_entity_text:
                md.append(f"- Entity (as the LLM saw it): {cell_text(v['text'])}")
            md.append(f"- Right code (GT): `{fmt(v['gt'])}` {cell_text(desc.get(v['gt'], ''))}"
                      + (" *(unspecified)*" if unspec.get(v["gt"]) else ""))
            pos_r = v["lr"].index(v["gt"]) + 1 if in_r(v) else f"not in the top {k}"
            pos_d = v["ld"].index(v["gt"]) + 1 if in_d(v) else f"not in the top {k}"
            md.append(f"- Position of the right code: retriever's list {pos_r}, {nm}'s list {pos_d}. "
                      f"The lists share {len(set(v['lr']) & set(v['ld']))} of their codes.")
            md.append(f"- {nm}'s first code (without the LLM): `{fmt(v['dm_top1'])}` "
                      f"({'right' if v['dm_top1'] == v['gt'] else 'wrong'}), its probability {v['p1']:.2f} "
                      f"(second best {v['p1'] - v['margin']:.2f})")
            md.append(pick_line("the retriever's", v["pick_r"], v, v["lr"]))
            md.append(pick_line(f"{nm}'s", v["pick_d"], v, v["ld"]) + "\n")
            md.append(f"| # | Retriever's list | | | {nm}'s list | | |\n|---|---|---|---|---|---|---|")
            for j in range(max(len(v["lr"]), len(v["ld"]))):
                a = v["lr"][j] if j < len(v["lr"]) else ""
                b = v["ld"][j] if j < len(v["ld"]) else ""
                md.append(f"| {j + 1} | `{fmt(a)}` | {cell_text(desc.get(a, ''))} | {mark(a, v, v['pick_r']) if a else ''} "
                          f"| `{fmt(b)}` | {cell_text(desc.get(b, ''))} | {mark(b, v, v['pick_d']) if b else ''} |")
            md.append("")

    out = Path(args.out_dir).resolve() if args.out_dir else \
        D["dir"] / f"failure_examples_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if out.exists() and any(out.iterdir()):
        stop(f"{out} is not empty; use a new --out-dir")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "examples.md", "x", encoding="utf8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"saved {out / 'examples.md'}")


if __name__ == "__main__":
    main()
