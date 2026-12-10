"""How the LLM picker's choices differ from the DM's first code, on one picker folder built on DM candidates.
Prints codes and counts only, never entity or note text, so the output can leave the server.

  python3 picker_errors.py --picker-dir PICKER_RESULTS_DIR/<picker folder> [--source rrf_csv+fsn+syn] [--dm DREX] [--k 20]

Needs no retriever folder (failure_analysis.py does). Right = the same code as the reference, as in picker_report.py,
so the first lines repeat the report's dm_top1, llm_top1, fixed and broke for this source, DM and K.

  1 when the LLM keeps the DM's first code and when it changes it; where its other picks sit in the list
  2 a wrong pick against the reference, the DM's wrong first codes next to the LLM's wrong picks, and the same for the
    entities the LLM broke (DM right, LLM wrong): less specific, more specific, sibling (same category), same chapter,
    other chapter (an R finding code, a Z status / history / observation code, other)
  3 accuracy on references whose description says "unspecified" and on the others, DM and LLM
  4 R and Z codes: how often each picks one when the reference is not one, and accuracy on references that are
  5 the most frequent confusions among the entities the LLM broke (reference -> LLM pick) and the ones it fixed
Reads only. Standard library only, plus decision_eval.load_descriptions for the "unspecified" flags.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from drex_errors import chapter, dotless  # noqa: E402

KINDS = ["less specific (same category)", "more specific (same category)", "sibling (same category)",
         "same chapter, other category", "other chapter: an R code (finding)", "other chapter: a Z code (status etc.)",
         "other chapter: other"]


def kind(g, p, unspec):
    """How a wrong pick p relates to the reference g (dotless codes)."""
    if g[:3] == p[:3]:
        if g.startswith(p) or (unspec.get(p) and not unspec.get(g)):
            return KINDS[0]
        if p.startswith(g) or (unspec.get(g) and not unspec.get(p)):
            return KINDS[1]
        return KINDS[2]
    if chapter(g) == chapter(p):
        return KINDS[3]
    return KINDS[4] if p[:1] == "R" else KINDS[5] if p[:1] == "Z" else KINDS[6]


def load(picker_dir, source, dm, k):
    out = Path(picker_dir).resolve()
    meta_path = out / "build_meta.json"
    if not meta_path.is_file():
        sys.exit(f"STOPPED: {meta_path} not found (is --picker-dir a picker folder?)")
    s = json.loads(meta_path.read_text())["settings"]
    if s.get("candidates", "dm") != "dm":
        sys.exit("STOPPED: this picker folder was built on the retriever's list, not a DM's")
    truth = {}
    for line in open(out / "truth.jsonl", encoding="utf8"):
        t = json.loads(line)
        if t["source"] == source and t["dm"] == dm:
            truth[t["entity_id"]] = t
    if not truth:
        sys.exit(f"STOPPED: no {source} / {dm} entities in {out / 'truth.jsonl'}")
    path = out / "predictions" / f"{source}__{dm}__k{k}.jsonl"
    if not path.is_file():
        sys.exit(f"STOPPED: {path} not found (not run, or another K)")
    preds = {p["entity_id"]: p for p in map(json.loads, open(path, encoding="utf8"))}
    if set(preds) != set(truth):
        sys.exit(f"STOPPED: {path.name} does not cover the built entities; rebuild or rerun")
    from decision_eval import load_descriptions  # noqa: E402
    unspec, desc = {}, Path(s["descriptions"]) if s.get("descriptions") else None
    if desc and desc.is_file():
        for code, text in load_descriptions(desc).items():
            unspec.setdefault(dotless(code), "unspecified" in text.lower())
    rows = []
    for e in sorted(truth):
        t, p = truth[e], preds[e]
        top_k = [dotless(c) for c in p["top_k"]]
        pick = dotless(p["llm_icd_code"])
        rows.append({"gt": dotless(t["gt_code"]), "dm": dotless(t["dm_top1"]), "llm": pick, "status": p["status"],
                     "llm_pos": top_k.index(pick) + 1 if pick in top_k else None})
    print(f"picker folder {out} | {source} | {dm} | K {k} | unspecified flags from "
          f"{desc if unspec else 'none (descriptions not found)'}", file=sys.stderr)
    return rows, unspec


def analyse(rows, unspec, dm):
    n = len(rows)
    dm_ok = [r["dm"] == r["gt"] for r in rows]
    llm_ok = [r["llm"] == r["gt"] for r in rows]
    both = sum(a and b for a, b in zip(dm_ok, llm_ok))
    fixed = [r for r, a, b in zip(rows, dm_ok, llm_ok) if b and not a]
    broke = [r for r, a, b in zip(rows, dm_ok, llm_ok) if a and not b]
    print(f"entities {n}; {dm} right {sum(dm_ok)} ({sum(dm_ok) / n:.3f}); LLM right {sum(llm_ok)} ({sum(llm_ok) / n:.3f}); "
          f"both {both}; fixed (LLM only) {len(fixed)}; broke ({dm} only) {len(broke)}; neither {n - both - len(fixed) - len(broke)}; "
          f"LLM status not ok {sum(r['status'] != 'ok' for r in rows)}")

    # 1. keep or change
    kept = [r for r in rows if r["llm"] == r["dm"]]
    changed = [r for r in rows if r["llm"] != r["dm"]]
    acc = lambda sel, key: sum(r[key] == r["gt"] for r in sel) / len(sel) if sel else 0   # noqa: E731
    print(f"\n1. The LLM keeps {dm}'s first code on {len(kept)} ({len(kept) / n:.3f}), right {acc(kept, 'llm'):.3f}; "
          f"changes it on {len(changed)}")
    print(f"  of the changes: LLM right {sum(r['llm'] == r['gt'] for r in changed)}, {dm} right "
          f"{sum(r['dm'] == r['gt'] for r in changed)}, both wrong {sum(r['gt'] not in (r['llm'], r['dm']) for r in changed)}")
    pos = collections.Counter("2" if r["llm_pos"] == 2 else "3" if r["llm_pos"] == 3 else "4-5" if r["llm_pos"] and r["llm_pos"] <= 5
                              else "6-20" if r["llm_pos"] else "not in the list" for r in changed)
    print("  position of the changed pick in the list: " + ", ".join(f"{k} {pos[k]}" for k in ("2", "3", "4-5", "6-20", "not in the list")))

    # 2. how wrong picks relate to the reference
    def kinds(sel, key):
        return collections.Counter(kind(r["gt"], r[key], unspec) for r in sel if r[key] != r["gt"] and r[key])
    dm_w, llm_w, br = kinds(rows, "dm"), kinds(rows, "llm"), kinds(broke, "llm")
    fx = kinds(fixed, "dm")
    print("\n2. A wrong pick against the reference")
    print(f"  {'':<40} {dm + ' wrong':>11} {'LLM wrong':>10} {'LLM broke':>10} {dm + ' wrong, LLM fixed':>22}")
    for k in KINDS:
        print(f"  {k:<40} {dm_w[k]:11} {llm_w[k]:10} {br[k]:10} {fx[k]:22}")
    print(f"  {'total':<40} {sum(dm_w.values()):11} {sum(llm_w.values()):10} {sum(br.values()):10} {sum(fx.values()):22}")
    empty = sum(not r["llm"] for r in rows)
    if empty:
        print(f"  (no LLM answer: {empty}, not counted above)")

    # 3. unspecified references
    print("\n3. Accuracy by the reference's description")
    for label, val in (("reference unspecified", True), ("reference specific", False)):
        sel = [r for r in rows if bool(unspec.get(r["gt"])) == val]
        print(f"  {label:<24} {len(sel):5} entities: {dm} {acc(sel, 'dm'):.3f}, LLM {acc(sel, 'llm'):.3f}; "
              f"picks an unspecified code: {dm} {sum(bool(unspec.get(r['dm'])) for r in sel)}, "
              f"LLM {sum(bool(unspec.get(r['llm'])) for r in sel)}")

    # 4. R and Z codes
    print("\n4. R (findings) and Z (status, history, observation) codes")
    for letter in ("R", "Z"):
        not_ref = [r for r in rows if r["gt"][:1] != letter]
        ref = [r for r in rows if r["gt"][:1] == letter]
        print(f"  {letter}: reference not {letter} ({len(not_ref)}): picks one: {dm} "
              f"{sum(r['dm'][:1] == letter for r in not_ref)}, LLM {sum(r['llm'][:1] == letter for r in not_ref)}; "
              f"reference {letter} ({len(ref)}): right {dm} {acc(ref, 'dm'):.3f}, LLM {acc(ref, 'llm'):.3f}")

    # 5. confusions
    print(f"\n5. Most frequent among the {len(broke)} the LLM broke (reference = {dm}'s pick -> LLM pick)")
    for (g, p), v in collections.Counter((r["gt"], r["llm"]) for r in broke).most_common(15):
        print(f"  {g:<8} -> {p:<8} {v:3}   {kind(g, p, unspec) if p else 'no answer'}")
    print(f"  distinct: {len(set((r['gt'], r['llm']) for r in broke))}")
    print(f"\n   and among the {len(fixed)} it fixed ({dm}'s pick -> reference = LLM pick)")
    for (d, g), v in collections.Counter((r["dm"], r["gt"]) for r in fixed).most_common(10):
        print(f"  {d:<8} -> {g:<8} {v:3}   {dm}'s pick was: {kind(g, d, unspec)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picker-dir", required=True, help="a picker folder built on DM candidates")
    ap.add_argument("--source", default="rrf_csv+fsn+syn")
    ap.add_argument("--dm", default="DREX")
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()
    rows, unspec = load(args.picker_dir, args.source, args.dm.upper(), args.k)
    analyse(rows, unspec, args.dm.upper())


if __name__ == "__main__":
    main()
