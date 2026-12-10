"""Drex's own errors (no LLM). Prints codes and counts only, never entity or note text, so the output can leave the server.

  python3 drex_errors.py PICKER_RESULTS_DIR/<picker folder>/failure_analysis_<time>/entity_table.csv
  python3 drex_errors.py --dm-run RESULTS_DIR/<dataset>/<DM run> [--source rrf_csv+fsn+syn] [--order original] [--dm DREX]

The first reads failure_analysis.py's per-entity table (needs LLM picker runs); the second reads a DM run folder
directly (requests.jsonl, predictions_<DM>.jsonl, build_meta.json), with the same rules as picker_build.py and
failure_analysis.py, so both give the same output on the same run. With --dm-run, a short header (run, source, order,
entities left out) goes to stderr.

  1 where the reference code sits in Drex's list when Drex is wrong (rank 2, 3, ..., not in the list)
  2 how far Drex's wrong first code is from the reference (same category, same chapter, other chapter)
  3 accuracy by Drex's confidence, and close calls (top-1 minus second < 0.1) among the errors
  4 the most frequent confusions (reference -> Drex's pick), how often each reference occurs, and the reverse
  5 reference codes (5+ entities) Drex gets wrong most often
  6 how the errors spread over notes
  7 accuracy on references whose description says "unspecified" and on the others
Reads only. Standard library only.
"""
import argparse
import bisect
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

# ICD-10 chapters by first code, as in picker_report.py
CHAPTER_STARTS = [("A00", "I"), ("C00", "II"), ("D50", "III"), ("E00", "IV"), ("F00", "V"), ("G00", "VI"), ("H00", "VII"),
                  ("H60", "VIII"), ("I00", "IX"), ("J00", "X"), ("K00", "XI"), ("L00", "XII"), ("M00", "XIII"),
                  ("N00", "XIV"), ("O00", "XV"), ("P00", "XVI"), ("Q00", "XVII"), ("R00", "XVIII"), ("S00", "XIX"),
                  ("U00", "XXII"), ("V00", "XX"), ("Z00", "XXI")]
_STARTS = [c for c, _ in CHAPTER_STARTS]


def chapter(code):
    c = (code or "").upper().replace(".", "")
    if len(c) < 3 or not c[0].isalpha() or not c[1:3].isdigit():
        return None
    return CHAPTER_STARTS[bisect.bisect_right(_STARTS, c[:3]) - 1][1]

COLUMNS = ("entity_id", "gt_code", "gt_chapter", "gt_unspecified", "note_id", "drex_rank", "drex_top1", "drex_p1",
           "drex_margin")


def dotless(code):
    return (code or "").upper().replace(".", "")


def rows_from_table(path):
    rows = list(csv.DictReader(open(path, encoding="utf8")))
    if not rows:
        sys.exit(f"STOPPED: {path} has no rows")
    for col in COLUMNS:
        if col not in rows[0]:
            sys.exit(f"STOPPED: column {col} not in {path} (is it a failure_analysis entity_table.csv with Drex?)")
    return rows


def rows_from_dm_run(run_dir, source, order, dm):
    """One row per entity of the DM run for this source and order, in the entity table's format and order (sorted
    entity ids): picker_build.py's DM order (rank_options over the options the DM read, model_view when the list is
    longer than the DM reads) and failure_analysis.py's confidence (top-1 probability, top-1 minus second)."""
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    import lh_core  # noqa: E402
    from decision_eval import load_descriptions  # noqa: E402
    from picker_build import note_links  # noqa: E402
    from run_decision_model import model_view, rank_options, retriever_rankings  # noqa: E402

    run = Path(run_dir).resolve()
    req_path, meta_path = run / "requests.jsonl", run / "build_meta.json"
    pred_path = run / f"predictions_{dm}.jsonl"
    for f in (req_path, meta_path, pred_path):
        if not f.is_file():
            sys.exit(f"STOPPED: {f} not found (is --dm-run a DM run folder, and has {dm} run?)")
    build = json.loads(meta_path.read_text())
    reqs = [json.loads(line) for line in open(req_path, encoding="utf8") if line.strip()]
    sources = sorted({r["source"] for r in reqs})
    if source not in sources:
        sys.exit(f"STOPPED: source {source} not in {req_path} (it has {' '.join(sources)})")
    pmeta = pred_path.with_name(pred_path.name + ".meta.json")
    req_sha = hashlib.sha256(req_path.read_bytes()).hexdigest()
    if pmeta.is_file() and json.loads(pmeta.read_text()).get("requests_sha256") not in (None, req_sha):
        sys.exit(f"STOPPED: {pred_path.name} was not made from this requests.jsonl (requests_sha256 differs)")
    preds = {}
    for line in open(pred_path, encoding="utf8"):
        if line.strip():
            p = json.loads(line)
            if p.get("status") == "ok":
                preds[p["request_id"]] = p   # a retried request keeps its last ok row
    limit = lh_core.MODELS_INFO[dm]["max_options"]
    rankings = retriever_rankings(reqs)
    links = note_links(reqs, build)[0]
    desc_path = Path(build["descriptions"]) if build.get("descriptions") else None
    unspec = {}
    if desc_path and desc_path.is_file():
        for code, text in load_descriptions(desc_path).items():
            unspec.setdefault(dotless(code), "unspecified" in text.lower())
    out, skipped = {}, 0
    for r in reqs:
        if r["source"] != source or r["order"] != order:
            continue
        p = preds.get(r["request_id"])
        if p is None:
            skipped += 1
            continue
        v = model_view(r, limit, rankings) if r["n_options"] > limit else r   # the question the DM read
        shown = list(v["record"]["questions"][lh_core.QUESTION_ID]["criteria"])
        if set(p["probabilities"]) != set(shown):
            sys.exit(f"STOPPED: {r['request_id']}: the DM's codes differ from the ones rebuilt now; report it as a bug")
        rank = rank_options(shown, p["probabilities"])
        top1 = min(shown, key=rank.get)
        vals = sorted(p["probabilities"].values(), reverse=True)
        gt = dotless(r["gt_code"])
        out[r["entity_id"]] = {
            "entity_id": r["entity_id"], "note_id": links[r["entity_id"]][0] if r["entity_id"] in links else r["entity_id"],
            "gt_code": gt, "gt_chapter": chapter(gt) or "", "gt_unspecified": str(int(unspec.get(gt, False))),
            "drex_rank": str(rank.get(r["gt_code"]) or ""), "drex_top1": dotless(top1), "drex_p1": f"{vals[0]:.6f}",
            "drex_margin": f"{vals[0] - (vals[1] if len(vals) > 1 else 0.0):.6f}"}
    if not out:
        sys.exit(f"STOPPED: no {dm} results for source {source}, order {order} in {run}")
    print(f"DM run {run} | {dm} | source {source} | order {order} | entities {len(out)} | left out (no {dm} result) "
          f"{skipped} | unspecified flags from {desc_path if unspec else 'none (descriptions not found)'}", file=sys.stderr)
    return [out[e] for e in sorted(out)]


def analyse(rows):
    n = len(rows)
    gt_of = {r["entity_id"]: r["gt_code"] for r in rows}
    wrong = [r for r in rows if r["drex_top1"] != r["gt_code"]]
    print(f"entities {n}; Drex first code right {n - len(wrong)} ({(n - len(wrong)) / n:.3f}); wrong {len(wrong)}")


    def rank(r):
        return int(r["drex_rank"]) if r["drex_rank"] else None



    def show(title, counter, total, top=None):
        print(f"\n{title}")
        for k, v in (counter.most_common(top) if top else counter.items()):
            print(f"  {k:<42} {v:5}  ({v / total:.3f})")


    # 1. where the reference code sits in Drex's list
    pos = collections.Counter()
    for r in wrong:
        k = rank(r)
        pos["2" if k == 2 else "3" if k == 3 else "4-5" if k and k <= 5 else "6-20" if k and k <= 20 else
            "below 20 (in Drex's list)" if k else "not in Drex's list"] += 1
    show("1. Drex wrong: position of the reference code in Drex's list", pos, len(wrong))

    # 2. how far the wrong first code is
    rel = collections.Counter()
    for r in wrong:
        g, p = r["gt_code"], r["drex_top1"]
        rel["same category" if g[:3] == p[:3] else "same chapter, other category" if chapter(g) == chapter(p)
            else "other chapter"] += 1
    show("2. Drex wrong: its first code against the reference", rel, len(wrong))

    # 3. confidence
    bands = [(0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.97), (0.97, 1.01)]
    print("\n3. By Drex's confidence (top-1 probability)")
    print(f"  {'band':<12} {'n':>5} {'right':>6} {'wrong':>6} {'acc':>6} {'margin<0.1 among wrong':>23}")
    for lo, hi in bands:
        sel = [r for r in rows if lo <= float(r["drex_p1"]) < hi]
        w = [r for r in sel if r["drex_top1"] != r["gt_code"]]
        close = sum(float(r["drex_margin"]) < 0.1 for r in w)
        print(f"  {lo:.2f}-{min(hi, 1):.2f}   {len(sel):5} {len(sel) - len(w):6} {len(w):6} "
              f"{(len(sel) - len(w)) / len(sel) if sel else 0:6.3f} {close:23}")

    # 4. the same confusion again and again
    pairs = collections.Counter((r["gt_code"], r["drex_top1"]) for r in wrong)
    per_gt = collections.Counter(r["gt_code"] for r in rows)
    right_gt = collections.Counter(r["gt_code"] for r in rows if r["drex_top1"] == r["gt_code"])
    picked = collections.Counter(r["drex_top1"] for r in rows)
    print("\n4. Most frequent confusions (reference -> Drex's pick)")
    print(f"  {'reference':<10} {'Drex pick':<10} {'times':>5} {'reference occurs':>16} {'Drex right on it':>16} {'reverse (pick->ref)':>19}")
    for (g, p), v in pairs.most_common(20):
        print(f"  {g:<10} {p:<10} {v:5} {per_gt[g]:16} {right_gt[g]:16} {pairs.get((p, g), 0):19}")
    cum = 0
    print("\n  share of Drex's errors covered by the most frequent confusions:")
    for i, (_, v) in enumerate(pairs.most_common(), 1):
        cum += v
        if i in (5, 10, 20, 50) or i == len(pairs) < 50:
            print(f"    top {i:<3} {cum:5} ({cum / len(wrong):.3f})")
    print(f"    distinct confusions: {len(pairs)}; seen once: {sum(v == 1 for v in pairs.values())}")

    # 5. reference codes Drex nearly always misses (5+ entities)
    print("\n5. Reference codes with 5+ entities, lowest Drex accuracy")
    print(f"  {'reference':<10} {'entities':>8} {'Drex right':>10} {'most common Drex pick':>22} {'times':>6}")
    stats = []
    for g, c in per_gt.items():
        if c >= 5:
            picks = collections.Counter(r["drex_top1"] for r in rows if r["gt_code"] == g and r["drex_top1"] != g)
            top = picks.most_common(1)[0] if picks else ("-", 0)
            stats.append((right_gt[g] / c, g, c, right_gt[g], top))
    for acc, g, c, ok, (p, t) in sorted(stats)[:15]:
        print(f"  {g:<10} {c:8} {ok:10} {p:>22} {t:6}")
    print(f"  reference codes with 5+ entities: {len(stats)}; of them Drex right on none: {sum(s[3] == 0 for s in stats)}, "
          f"on half or fewer: {sum(s[0] <= 0.5 for s in stats)}")

    # 6. errors by note
    by_note = collections.Counter(r["note_id"] for r in rows)
    err_note = collections.Counter(r["note_id"] for r in wrong)
    shares = sorted((err_note[nid] / c for nid, c in by_note.items() if c >= 3), reverse=True)
    print(f"\n6. Notes: {len(by_note)}; with a Drex error: {len(err_note)}; entities per note median "
          f"{sorted(by_note.values())[len(by_note) // 2]}, max {max(by_note.values())}")
    cum, top_notes = 0, err_note.most_common()
    for i, (_, v) in enumerate(top_notes, 1):
        cum += v
        if i in (5, 10, 25):
            print(f"  the {i} notes with the most Drex errors hold {cum} of {len(wrong)} errors ({cum / len(wrong):.3f})")
    if shares:
        q = lambda f: shares[int(f * (len(shares) - 1))]   # noqa: E731
        print(f"  error share per note (notes with 3+ entities, n={len(shares)}): highest {shares[0]:.2f}, top 10% {q(0.1):.2f}, "
              f"median {q(0.5):.2f}, bottom 10% {q(0.9):.2f}")

    # 7. unspecified references
    for label, val in (("reference unspecified", "1"), ("reference specific", "0")):
        sel = [r for r in rows if r["gt_unspecified"] == val]
        ok = sum(r["drex_top1"] == r["gt_code"] for r in sel)
        print(f"\n7. {label}: {len(sel)} entities, Drex right {ok} ({ok / len(sel) if sel else 0:.3f})", end="")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", nargs="?", help="failure_analysis.py's entity_table.csv")
    ap.add_argument("--dm-run", help="a DM run folder instead of the table")
    ap.add_argument("--source", default="rrf_csv+fsn+syn", help="with --dm-run (default rrf_csv+fsn+syn)")
    ap.add_argument("--order", default="original", help="with --dm-run: the option order (default original)")
    ap.add_argument("--dm", default="DREX", help="with --dm-run: the DM (default DREX)")
    args = ap.parse_args()
    if bool(args.table) == bool(args.dm_run):
        sys.exit("STOPPED: give either an entity_table.csv or --dm-run DIR")
    analyse(rows_from_table(args.table) if args.table else rows_from_dm_run(args.dm_run, args.source, args.order, args.dm))


if __name__ == "__main__":
    main()
