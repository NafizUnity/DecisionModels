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
  A1 the right code is in both lists          A2 only in the DM's list          A3 only in the retriever's list
  A4 in neither list                          A5 the two lists share less than a quarter of their codes
  B1 the right code is in both lists; the LLM is right on the retriever's list and wrong on the DM's
  B2 the LLM picks an "unspecified" code of the right category where the right code is not "unspecified"
  B3 the DM's first code is wrong and the LLM (on the DM's list) fixes it
  B4 the DM's first code is right and the LLM (on the DM's list) changes it to a wrong one

The file holds ids, codes and code descriptions (the code dictionary). With --with-entity-text it also holds each
entity's text from the predictions file: patient text, so the file must then stay on this server. Never note text.
Standard library only.
"""
import argparse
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
    if not desc_path.is_file() or sha256(desc_path) != s["descriptions_sha256"]:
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
    groups = [
        # part A: where the right code is
        ("A1. The right code is in both lists",
         f"The right code is in both top-{k} lists. The examples are spread over the four outcomes (LLM right on "
         "both lists, only on one, on neither).",
         lambda v: in_r(v) and in_d(v)),
        (f"A2. The right code is only in {D_} list",
         f"{show(dm)} brought the right code into its top {k}; the retriever's top {k} does not have it.",
         lambda v: in_d(v) and not in_r(v)),
        (f"A3. The right code is only in {R_} list",
         f"The retriever's top {k} has the right code; {show(dm)} pushed it out of its top {k}.",
         lambda v: in_r(v) and not in_d(v)),
        ("A4. The right code is in neither list",
         f"Neither top {k} has the right code, so the LLM cannot be right. Is the right code close to what the lists hold?",
         lambda v: not in_r(v) and not in_d(v)),
        ("A5. The two lists have few codes in common",
         f"The lists share less than a quarter of their {k} codes: {show(dm)} brought in mostly other codes.",
         lambda v: shared(v) < 0.25),
        # part B: what the LLM did
        ("B1. The DM's list made the LLM miss",
         f"The right code is in both lists. The LLM picks it from the retriever's list but picks another code from "
         f"{D_} list. Look at what {show(dm)} added: often codes of the same category (marked *same cat.*).",
         lambda v: in_r(v) and in_d(v) and v["pick_r"] == v["gt"] and v["pick_d"] != v["gt"]),
        ("B2. The LLM picked an \"unspecified\" code",
         f"On {D_} list, the LLM picks a code of the right category whose description says \"unspecified\", "
         "while the right code is more specific. The picker prompt tells the LLM to prefer the unspecified code.",
         lambda v: v["pick_d"] and v["pick_d"] != v["gt"] and v["pick_d"][:3] == v["gt"][:3]
         and unspec.get(v["pick_d"], False) and not unspec.get(v["gt"], False)),
        ("B3. The LLM fixed the DM's answer",
         f"{D_.capitalize()} first code is wrong; the LLM, on {D_} list, picks the right code. Note the DM's "
         "confidence: fixes happen mostly when it is low.",
         lambda v: v["dm_top1"] != v["gt"] and v["pick_d"] == v["gt"]),
        ("B4. The LLM broke the DM's answer",
         f"{D_.capitalize()} first code is right; the LLM, on {D_} list, changes it to a wrong code.",
         lambda v: v["dm_top1"] == v["gt"] and v["pick_d"] != v["gt"]),
    ]

    def outcome(v):
        return (f"LLM {'right' if v['pick_r'] == v['gt'] else 'wrong'} on the retriever list, "
                f"{'right' if v['pick_d'] == v['gt'] else 'wrong'} on the {show(dm)} list")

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
        return f"- LLM on the {name} list: `{fmt(pick)}` ({where}; {verdict}) {cell_text(desc.get(pick, ''))}"

    rng = random.Random(args.seed)
    md = [f"# Failure analysis examples: {args.source}, K={k}, {show(dm)}\n",
          f"Made {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by failure_examples.py from "
          f"`{R['dir']}` and `{D['dir']}`. Entities in both: {len(ents)}. Examples chosen at random (seed {args.seed}).\n",
          ("**This file holds patient text (the entity text). Keep it on this server.**\n" if args.with_entity_text
           else "Holds ids, codes and code descriptions only (no patient text).\n"),
          "How to read an example: the two lists are the codes the LLM saw, in order. **RIGHT** = the reference code. "
          "*same cat.* = shares the right code's first 3 characters (its category, for example E11 for type 2 "
          "diabetes). **← LLM** = the code the LLM picked from that list.\n"]
    md.append("| Group | Entities |\n|---|---|")
    members = []
    for title, _, test in groups:
        m = [e for e in ents if test(rows[e])]
        members.append(m)
        md.append(f"| {title} | {len(m)} |")
    for (title, explain, _), m in zip(groups, members):
        md.append(f"\n## {title}\n\n{explain} Entities in this group: {len(m)}.\n")
        for i, e in enumerate(choose(m), 1):
            v = rows[e]
            md.append(f"### {title.split('.')[0]}.{i}: entity `{e}` (note `{v['note_id']}`): {outcome(v)}\n")
            if args.with_entity_text:
                md.append(f"- Entity (as the LLM saw it): {cell_text(v['text'])}")
            md.append(f"- Right code (GT): `{fmt(v['gt'])}` {cell_text(desc.get(v['gt'], ''))}"
                      + (" *(unspecified)*" if unspec.get(v["gt"]) else ""))
            pos_r = v["lr"].index(v["gt"]) + 1 if in_r(v) else f"not in the top {k}"
            pos_d = v["ld"].index(v["gt"]) + 1 if in_d(v) else f"not in the top {k}"
            md.append(f"- Position of the right code: retriever {pos_r}, {show(dm)} {pos_d}. "
                      f"The lists share {len(set(v['lr']) & set(v['ld']))} of their codes.")
            md.append(f"- {show(dm)}'s first code: `{fmt(v['dm_top1'])}` "
                      f"({'right' if v['dm_top1'] == v['gt'] else 'wrong'}), its probability {v['p1']:.2f} "
                      f"(second best {v['p1'] - v['margin']:.2f})")
            md.append(pick_line("retriever", v["pick_r"], v, v["lr"]))
            md.append(pick_line(f"{show(dm)}", v["pick_d"], v, v["ld"]) + "\n")
            md.append(f"| # | Retriever list | | | {show(dm)} list | | |\n|---|---|---|---|---|---|---|")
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
