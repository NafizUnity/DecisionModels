#!/usr/bin/env python3
"""How many of a stage-1 DM run's entities the CIHI coding standards (English sheet) could speak to. Read-only.

  python3 cihi_coverage.py --dm-run RUN --english .../English.json [--model DREX] [--top 20] [--sources "A B C"]

English.json: the English sheet exported as a JSON array of row objects keyed by Excel cell ("A735", "D735", ...);
the first object holds the headers. Only ICD-10-CA rows are used. A direction applies to a code when its identifier
covers it: a code / sub-category / category identifier covers the codes that start with it (dots ignored; a trailing
'-' or '*' dropped); a range "A00-A09" covers the codes whose first characters fall in it (blocks, chapters).
  specific = code, sub-category or category level (can tell neighbouring codes apart)
  broad    = block or chapter level (the same text for every code inside), or a row without a level
For each source: stage 1's top code (as the model read the list, 'original' order), right or wrong, and whether a
specific direction covers the reference code, the picked code, or any of the top --top codes. "Could separate" = a
stage-1 error where the specific directions covering the reference and the pick differ (a direction that only one
of them has): only those errors could be helped by showing the directions. Prints codes, identifiers and counts only
(no direction text, no patient text). Standard library only.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402
from decision_eval import SOURCES, plain  # noqa: E402
from hier_build import load_run, ranked_keys, stop  # noqa: E402
from run_decision_model import model_view, parse_sources, retriever_rankings  # noqa: E402

HEAD = {"title": "Canadian Coding Standard Title", "system": "Applicable to ICD-10-CA and/or CCI",
        "id": "ICD-10-CA/CCI Code", "level": "Hierarchy Level"}
SPECIFIC = {"code level", "sub-category level", "category level"}
CELL = re.compile(r"^([A-Z]+)(\d+)$")
CODE = re.compile(r"^[A-Z][0-9][0-9A-Z]*$")


def load_directions(path):
    """ICD-10-CA rows: [(row, identifier, level, title)], and the identifiers that could not be read as codes/ranges."""
    rows = json.load(open(path, encoding="utf8"))
    if not isinstance(rows, list) or not rows:
        stop(f"{path} is not a JSON array of row objects")
    col = {}
    for k, v in rows[0].items():
        m = CELL.match(k)
        if m and isinstance(v, str):
            for name, text in HEAD.items():
                if " ".join(v.split()) == text:
                    col[name] = m.group(1)
    missing = sorted(set(HEAD) - set(col))
    if missing:
        stop(f"{path}: header columns not found: {[HEAD[m] for m in missing]} (is it the English sheet?)")
    out, unread = [], []
    for obj in rows[1:]:
        cells = {}
        for k, v in obj.items():
            m = CELL.match(k)
            if m:
                cells[m.group(1)], row = v, int(m.group(2))
        if not cells:
            continue
        if "ICD-10-CA" not in str(cells.get(col["system"], "")):
            continue
        ident = " ".join(str(cells.get(col["id"], "")).split())
        level = " ".join(str(cells.get(col["level"], "")).split()).lower()
        if covers(ident) is None:
            unread.append(ident)
            continue
        out.append((row, ident, level, str(cells.get(col["title"], "")).strip()))
    return out, unread


def covers(ident):
    """A function code -> bool for the identifier, or None if it is not a code, prefix or range."""
    s = plain(ident).replace("–", "-").replace("—", "-")
    parts = s.split("-")
    if len(parts) == 2 and all(parts) and all(CODE.match(p) for p in parts):   # a range: A00-A09, Q23.0-Q23.1
        lo, hi = parts
        return lambda c: lo <= c[:len(lo)] and c[:len(hi)] <= hi
    s = s.rstrip("-*")
    if CODE.match(s):
        return lambda c: c.startswith(s)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dm-run", required=True, help="the finished stage-1 DM run (whole lists)")
    ap.add_argument("--model", default="DREX", type=str.upper, choices=list(lh_core.MODELS_INFO))
    ap.add_argument("--english", required=True, help="the English sheet as JSON (row objects keyed by cell)")
    ap.add_argument("--top", type=int, default=20, help="stage 1's top codes checked for any coverage (default 20)")
    ap.add_argument("--sources", type=parse_sources, default=None, metavar="'A B C'")
    args = ap.parse_args()

    dirs, unread = load_directions(args.english)
    if not dirs:
        stop("no ICD-10-CA directions were read")
    levels = collections.Counter(lv or "(none)" for _, _, lv, _ in dirs)
    print(f"ICD-10-CA rows read: {len(dirs)} ({', '.join(f'{k} {v}' for k, v in levels.most_common())}); "
          f"identifiers not read as a code or range: {len(unread)} {sorted(set(unread))[:8]}")
    tests = [(row, ident, lv in SPECIFIC, covers(ident)) for row, ident, lv, _ in dirs]

    run = Path(args.dm_run).resolve()
    meta, reqs, preds, _, _ = load_run(run, args.model)
    if meta.get("made_by") == "hier_build.py":
        stop(f"{run} is a hierarchical step; give the stage-1 run")
    limit = lh_core.MODELS_INFO[args.model]["max_options"]
    rankings = retriever_rankings(reqs.values())
    cache = {}

    def specific(code):   # the English rows (specific level) covering a code
        if code not in cache:
            cache[code] = frozenset(row for row, _, sp, f in tests if sp and f(code))
        return cache[code]

    def broad(code):
        return any(not sp and f(code) for _, _, sp, f in tests)

    have = sorted({r["source"] for r in reqs.values()})
    sources = [s for s in SOURCES if s in have and (not args.sources or s in args.sources)]
    if args.sources and set(args.sources) - set(sources):
        stop(f"source(s) {sorted(set(args.sources) - set(sources))} are not in {run}")
    hits = collections.Counter()
    print(f"\nstage 1: {run.name} ({args.model}); specific = code / sub-category / category directions")
    print(f"  {'source':<16} {'n':>5} {'@1':>6} | {'errors':>6} {'ref spec':>9} {'pick spec':>10} {'either':>7} "
          f"{'could separate':>15} {'same category':>14} | {'right: pick spec':>17} | {'any spec in top':>16} {'ref broad':>10}")
    for s in sources:
        n = right = err = ref_sp = pick_sp = either = sep = same_cat = right_sp = any_top = ref_broad = 0
        for r in reqs.values():
            if r["source"] != s or r["order"] != "original" or r["request_id"] not in preds:
                continue
            view = model_view(r, limit, rankings) if r["n_options"] > limit else r
            order = ranked_keys(view, preds[r["request_id"]])
            gt, pick = r["gt_code"], order[0]
            n += 1
            any_top += any(specific(c) for c in order[:args.top])
            ref_broad += broad(gt)
            if pick == gt:
                right += 1
                right_sp += bool(specific(pick))
                continue
            err += 1
            a, b = specific(gt), specific(pick)
            ref_sp += bool(a)
            pick_sp += bool(b)
            either += bool(a or b)
            if a != b:
                sep += 1
                same_cat += gt[:3] == pick[:3]
                for row in a ^ b:
                    hits[next(i for rr, i, _, _ in tests if rr == row)] += 1
        if not n:
            continue
        pct = lambda x, d: f"{x} ({x / d:.1%})" if d else "0"  # noqa: E731
        print(f"  {s:<16} {n:>5} {right / n:>6.3f} | {err:>6} {pct(ref_sp, err):>9} {pct(pick_sp, err):>10} "
              f"{pct(either, err):>7} {pct(sep, err):>15} {same_cat:>14} | {pct(right_sp, right):>17} | "
              f"{pct(any_top, n):>16} {pct(ref_broad, n):>10}")
    print("\n  errors = stage-1 top code wrong; ref / pick spec = a specific direction covers the reference / the pick;"
          "\n  could separate = the two are covered by different specific directions (share of errors); same category ="
          "\n  of those, reference and pick share 3 characters; right: pick spec = correct picks with a specific direction"
          "\n  (where showing directions could also mislead); any spec in top = some top-K code has one (share of all)")
    if hits:
        print("\n  identifiers behind 'could separate' (all sources; count = errors):")
        for ident, m in hits.most_common(15):
            print(f"    {m:4d}  {ident}")


if __name__ == "__main__":
    main()
