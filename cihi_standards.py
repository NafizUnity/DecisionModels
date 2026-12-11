#!/usr/bin/env python3
"""The CIHI coding standards (English sheet) as the LLM picker's standards file: one JSONL row per ICD-10-CA direction,
in the format llm_picker.py's load_standards / standards_block read. Read-only on its input.

  python3 cihi_standards.py --english .../English.json --out cihi_standards.jsonl

Each row: level (code, subcategory, category, block, chapter), prefix (codes starting with it) or range_lo/range_hi
(codes whose first characters fall in the range), title, direction (the whole text, nothing dropped: only Windows-1252
characters exported as C1 control characters are decoded and dashes lost between codes restored, as in cihi_rules.py),
plus identifier and sheet row for tracing. Reporting context (the colleague's decision, GeminiOps/cihi_extraction_v5_plan.md
section 2): a "DAD", "NACRS" or "DAD/NACRS" label line (or "DAD – " prefix) starts a paragraph and holds until the next
label; with --context dad (default) the paragraphs under a NACRS-only label are left out of "direction" (inpatient data),
paragraphs before any label are kept as general; "direction_all" always holds the whole text and "nacrs_paragraphs" how
many were left out, so the filter can be undone (--context all keeps everything). The shown text also drops the label
itself (its "Effective <date>" stays) and every line starting "Refer to the coding standard(s) / the bulletin / the Canadian
Coding Standards" (pointers to other standards, bulletins or the COVID-19 addendum, which are not included; other
"Refer to" lines and references inside a sentence stay). Rows are the sheet's ICD-10-CA rows (cihi_coverage.py's reading); a row
without a hierarchy level gets one from its identifier (a range: block; 3 characters: category; 4: subcategory; more:
code) and is marked level_inferred. Identifiers that are not a code, prefix or range are listed and skipped.
--out must not exist. Rule text is CIHI's (no patient data). Standard library only.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cihi_coverage import CELL, CODE, load_directions  # noqa: E402
from cihi_rules import DIRECTION, clean  # noqa: E402
from decision_eval import plain  # noqa: E402

LABEL = re.compile(r"^\s*(DAD\s*/\s*NACRS|DAD|NACRS)\b\s*(?:[-–:]\s*)?")   # a paragraph's reporting-context label
# a line pointing to another standard, bulletin or the COVID-19 addendum (not included); the sheet's only three forms
REFER = re.compile(r"^\s*Refer to (the )?(coding standards?|bulletin|Canadian Coding Standards)\b", re.I)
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
    ap.add_argument("--context", default="dad", choices=("dad", "all"),
                    help="dad: leave NACRS-only paragraphs out of the shown text (default); all: keep every paragraph")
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
    ctx_count, nacrs_only_rows, pointer_only_rows, n_labels, n_refer = collections.Counter(), 0, 0, 0, 0
    for row, ident, level, title in directions:
        text, repairs = clean(text_of.get(row, ""))
        if not text.strip():
            empty += 1
            continue
        repaired += bool(repairs)
        shown, cur, n_nacrs, n_other = [], None, 0, 0
        for para in re.split(r"\n\s*\n", text.strip()):
            m = LABEL.match(para)
            if m:
                cur = m.group(1).replace(" ", "").upper()
            ctx_count[cur or "no label"] += 1
            if cur == "NACRS" and args.context == "dad":
                n_nacrs += 1
                continue
            n_other += 1
            body = para[m.end():] if m else para          # the label itself is not shown ("Effective ..." stays)
            n_labels += bool(m)
            lines = body.split("\n")
            keep = [ln for ln in lines if not REFER.match(ln)]
            n_refer += len(lines) - len(keep)
            body = "\n".join(keep).strip()
            if body:
                shown.append(body)
        if not shown:
            if not n_other:   # every paragraph was NACRS-only
                nacrs_only_rows += 1
            else:
                pointer_only_rows += 1
            continue
        loc = where(ident)
        name = LEVELS.get(level)
        inferred = name is None
        if inferred:
            name = ("block" if "range_lo" in loc else "category" if len(loc["prefix"]) == 3
                    else "subcategory" if len(loc["prefix"]) == 4 else "code")
        levels[name + (" (inferred)" if inferred else "")] += 1
        rows.append({"level": name, **loc, "title": clean(title)[0].strip(), "direction": "\n\n".join(shown).strip(),
                     "direction_all": text.strip(), "nacrs_paragraphs": n_nacrs, "identifier": ident, "sheet_row": row,
                     **({"level_inferred": True} if inferred else {})})
    if not rows:
        sys.exit("STOPPED: no ICD-10-CA direction read; nothing was written")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")
    print(f"wrote {out}: {len(rows)} directions ({', '.join(f'{k} {v}' for k, v in sorted(levels.items()))}); "
          f"text repaired in {repaired}; empty direction skipped {empty}; identifiers not read (skipped): {unread}")
    print(f"  paragraphs by reporting context: {dict(sorted(ctx_count.items()))}; context {args.context}: "
          f"{sum(r['nacrs_paragraphs'] for r in rows)} NACRS-only paragraphs left out of the shown text"
          f"{f', {nacrs_only_rows} directions wholly NACRS-only skipped' if nacrs_only_rows else ''}")
    print(f"  removed from the shown text: {n_labels} reporting-context labels, {n_refer} 'Refer to ...' lines"
          f"{f'; {pointer_only_rows} directions with nothing but labels and Refer-to lines skipped' if pointer_only_rows else ''}")


if __name__ == "__main__":
    main()
