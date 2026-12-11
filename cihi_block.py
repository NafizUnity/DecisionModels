#!/usr/bin/env python3
"""The CIHI standards block: which directions (cihi_standards.py's JSONL) apply to a list of codes, in what order, under
a character limit, and the text shown to the model. Shared by the LLM picker (llm_picker.py, after the candidate list)
and stage 1 (decision_eval.py build --standards, after the context), so both see the same block for the same codes.
Moved unchanged from llm_picker.py. Standard library only (runs in the decision-model envs too).
"""
import json
import re
from pathlib import Path

# Most specific first: under the max_chars budget, specific directions win.
LEVEL_ORDER = ["code", "subcategory", "category", "block", "chapter"]

# RealData: each direction also shows its level in the ICD-10-CA hierarchy (the colleague: keep the hierarchy, with the
# level visible); the uploaded header ended "Each direction lists the candidate codes it applies to:".
HEADER = ("Canadian Coding Standards (CIHI) attached to these candidates. Each direction gives its level in the "
          "ICD-10-CA hierarchy (code, sub-category, category, block or chapter) and the candidate codes it applies "
          "to:\n\n")
LEVEL_NAME = {"code": "code", "subcategory": "sub-category", "category": "category", "block": "block",
              "chapter": "chapter"}


def norm_code(code: str) -> str:
    """'E11.63' -> 'E1163' (the build script writes prefixes undotted)."""
    return re.sub(r"[^A-Z0-9]", "", (code or "").upper())


def load_standards(path: Path, levels) -> list:
    unknown = set(levels) - set(LEVEL_ORDER)
    if unknown:
        raise ValueError(f"unknown coding-standard levels {sorted(unknown)}; "
                         f"expected a subset of {LEVEL_ORDER}")
    keep = set(levels)
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r["level"] in keep]


def applies(row: dict, code: str) -> bool:
    c = norm_code(code)
    if row.get("prefix"):
        return c.startswith(row["prefix"])
    return row["range_lo"] <= c[:3] <= row["range_hi"]


def select_standards(codes, rows, max_chars: int) -> list:
    """RealData: standards_block's choice as records, in its order: one per distinct direction that applies to any of
    `codes` (title, level, the candidate codes it applies to, the sheet identifiers and rows behind it, its text, its
    rendered entry, and shown: False when it would overflow max_chars). standards_block renders the shown ones."""
    hits = {}
    for code in codes:
        for r in rows:
            if not applies(r, code):
                continue
            h = hits.setdefault(r["direction"], {"title": r["title"], "codes": [],
                                                 "rank": LEVEL_ORDER.index(r["level"]), "identifiers": [], "rows": []})
            h["rank"] = min(h["rank"], LEVEL_ORDER.index(r["level"]))
            if code not in h["codes"]:
                h["codes"].append(code)
            for key, val in (("identifiers", r.get("identifier")), ("rows", r.get("sheet_row"))):
                if val is not None and val not in h[key]:
                    h[key].append(val)

    out, used, n = [], len(HEADER), 0
    for direction, h in sorted(hits.items(), key=lambda kv: kv[1]["rank"]):
        entry = (f"[{n + 1}] {h['title']} ({LEVEL_NAME[LEVEL_ORDER[h['rank']]]} level; "
                 f"applies to: {', '.join(h['codes'])})\n"
                 f"{direction.strip()}")
        shown = used + len(entry) <= max_chars
        if shown:
            n += 1
            used += len(entry) + 2
        out.append({"title": h["title"], "level": LEVEL_ORDER[h["rank"]], "applies_to": h["codes"],
                    "identifiers": h["identifiers"], "sheet_rows": h["rows"], "direction": direction.strip(),
                    "entry": entry if shown else None, "shown": shown})
    return out


def standards_block(codes, rows, max_chars: int) -> tuple[str, int, int]:
    """Render the directions that apply to any of `codes`.

    Returns (block, n_included, n_dropped); block is "" when nothing applies.
    Directions are ordered most-specific level first, then by the rank of the
    first candidate they apply to; any that would overflow max_chars are dropped.
    RealData: the choice is select_standards'.
    """
    sel = select_standards(codes, rows, max_chars)
    entries = [d["entry"] for d in sel if d["shown"]]
    dropped = len(sel) - len(entries)
    if not entries:
        return "", 0, dropped
    return HEADER + "\n\n".join(entries), len(entries), dropped
