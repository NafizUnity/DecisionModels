"""Drex's own errors (no LLM), from failure_analysis.py's entity_table.csv. Prints codes and counts only, never
entity or note text, so the output can leave the server.

  python3 drex_errors.py PICKER_RESULTS_DIR/<picker folder>/failure_analysis_<time>/entity_table.csv

  1 where the reference code sits in Drex's list when Drex is wrong (rank 2, 3, ..., not in the list)
  2 how far Drex's wrong first code is from the reference (same category, same chapter, other chapter)
  3 accuracy by Drex's confidence, and close calls (top-1 minus second < 0.1) among the errors
  4 the most frequent confusions (reference -> Drex's pick), how often each reference occurs, and the reverse
  5 reference codes (5+ entities) Drex gets wrong most often
  6 how the errors spread over notes
  7 accuracy on references whose description says "unspecified" and on the others
Reads only. Standard library only.
"""
import bisect
import collections
import csv
import sys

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


rows = list(csv.DictReader(open(sys.argv[1], encoding="utf8")))
for col in ("gt_code", "gt_chapter", "gt_unspecified", "note_id", "drex_rank", "drex_top1", "drex_p1", "drex_margin"):
    if col not in rows[0]:
        sys.exit(f"STOPPED: column {col} not in {sys.argv[1]} (is it a failure_analysis entity_table.csv with Drex?)")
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
