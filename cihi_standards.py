#!/usr/bin/env python3
"""The CIHI coding standards (English sheet) as the LLM picker's standards file: one JSONL row per ICD-10-CA direction,
in the format llm_picker.py's load_standards / standards_block read. Read-only on its input.

  python3 cihi_standards.py --english .../English.json --out cihi_standards.jsonl

Each row: level (code, subcategory, category, block, chapter), prefix (codes starting with it) or range_lo/range_hi
(codes whose first characters fall in the range), title, direction (the whole text, nothing dropped: only Windows-1252
characters exported as C1 control characters are decoded and dashes lost between codes restored, as in cihi_rules.py),
plus identifier and sheet row for tracing. Rows are the sheet's ICD-10-CA rows (cihi_coverage.py's reading); a row
without a hierarchy level gets one from its identifier (a range: block; 3 characters: category; 4: subcategory; more:
code) and is marked level_inferred. Identifiers that are not a code, prefix or range are listed and skipped.
--out must not exist. Rule text is CIHI's (no patient data). Standard library only.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cihi_coverage import CELL, CODE, load_directions  # noqa: E402
from cihi_rules import DIRECTION, clean  # noqa: E402
from decision_eval import plain  # noqa: E402

LEVELS = {"code level": "code", "sub-category level": "subcategory", "category level": "category",
          "block level": "block", "chapter level": "chapter"}


def where(ident):
    """{"prefix": ...} or {"range_lo": ..., "range_hi": ...} in llm_picker.norm_code's form, or None."""
    s = plain(ident).replace("–", "-").replace("—", "-")
    parts = s.split("-")
    if len(parts) == 2 and all(parts) and all(CODE.match(p) for p in parts):
        return {"range_lo": parts[0], "range_hi": parts[1]}
    s = s.rstrip("-*")
    return {"prefix": s} if CODE.match(s) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--english", required=True, help="the English sheet as JSON (row objects keyed by cell)")
    ap.add_argument("--out", required=True, help="the standards JSONL to write (must not exist)")
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        sys.exit(f"STOPPED: {out} exists; choose a new file")
    directions, unread = load_directions(args.english)   # [(sheet row, identifier, level, title)], ICD-10-CA only

    sheet = json.load(open(args.english, encoding="utf8"))
    col = next(CELL.match(k).group(1) for k, v in sheet[0].items()
               if CELL.match(k) and isinstance(v, str) and " ".join(v.split()) == DIRECTION)
    text_of = {}
    for obj in sheet[1:]:
        for k, v in obj.items():
            m = CELL.match(k)
            if m and m.group(1) == col:
                text_of[int(m.group(2))] = str(v)

    rows, levels, repaired, empty = [], collections.Counter(), 0, 0
    for row, ident, level, title in directions:
        text, repairs = clean(text_of.get(row, ""))
        if not text.strip():
            empty += 1
            continue
        repaired += bool(repairs)
        loc = where(ident)
        name = LEVELS.get(level)
        inferred = name is None
        if inferred:
            name = ("block" if "range_lo" in loc else "category" if len(loc["prefix"]) == 3
                    else "subcategory" if len(loc["prefix"]) == 4 else "code")
        levels[name + (" (inferred)" if inferred else "")] += 1
        rows.append({"level": name, **loc, "title": clean(title)[0].strip(), "direction": text.strip(),
                     "identifier": ident, "sheet_row": row, **({"level_inferred": True} if inferred else {})})
    if not rows:
        sys.exit("STOPPED: no ICD-10-CA direction read; nothing was written")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    print(f"wrote {out}: {len(rows)} directions ({', '.join(f'{k} {v}' for k, v in sorted(levels.items()))}); "
          f"text repaired in {repaired}; empty direction skipped {empty}; identifiers not read (skipped): {unread}")


if __name__ == "__main__":
    main()
