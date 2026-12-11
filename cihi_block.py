#!/usr/bin/env python3
"""The CIHI standards block: which directions (cihi_standards.py's JSONL) apply to a list of codes, which of them fit a
character limit, and the text shown to the model. Shared by the LLM picker (llm_picker.py) and the decision-model builds
(decision_eval.py build --standards), so every model sees the same block for the same codes. Standard library only
(runs in the decision-model envs too).

Block (BLOCK_VERSION 3; 2 was the colleague's review of 2026-12-11, 3 adds the whole-visit caution to the opening so
every model reads it): an opening line, then one section per level of the
ICD-10-CA hierarchy, most specific first, each headed "Standards applicable at the <level> level:" and holding only
the directions shown at that level, each "[n] <title> (applies to: <the listed codes it covers>)" then its text,
numbered in the order shown. Which directions fit under max_chars: the one covering the best-ranked listed code first,
then the most specific level, then the order first met; a direction that would push the whole block past max_chars is
left out and the next one is tried. (Version 1 filled the limit level first, so code-level directions of low-ranked
codes could crowd out the directions of the first codes.) Codes are matched on their characters only (norm_code), and
the limit is measured with every code dotted (E11.9, the longer form), so a dotted list (the LLM's) and an undotted one
(Drex's) get the same directions; "applies to" shows the codes as they were given (never longer than measured).
"""
import json
import re
from pathlib import Path

BLOCK_VERSION = 3

# The hierarchy's levels, most specific first.
LEVEL_ORDER = ["code", "subcategory", "category", "block", "chapter"]
LEVEL_NAME = {"code": "code", "subcategory": "sub-category", "category": "category", "block": "block",
              "chapter": "chapter"}

# The colleague's opening line (2026-12-11), then the whole-visit caution (version 3: moved here from the LLM's rule 5
# so Drex reads it too).
INTRO = ("The following are Canadian Coding Standards (CIHI) for the candidate codes. You can rely on them to guide "
         "your coding decision when their conditions are met. They were written for coding a whole hospital visit: "
         "what they say about the main diagnosis (MRDx), diagnosis types, sequencing, and additional or optional codes "
         "does not decide this code.")


def level_header(level: str) -> str:
    return f"Standards applicable at the {LEVEL_NAME[level]} level:"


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


def dotted(code: str) -> str:
    """'E119' -> 'E11.9' (llm_picker.to_dotted's rule); a dotted or 3-character code is kept."""
    code = (code or "").strip()
    if not code or "." in code:
        return code
    return code if len(code) <= 3 else code[:3] + "." + code[3:]


def _entry(n, d, key="applies_to"):
    return f"[{n}] {d['title']} (applies to: {', '.join(d[key])})\n{d['direction']}"


def _assemble(entries_by_level):
    """INTRO, then one headed section per level that has entries (most specific level first)."""
    sections = [level_header(lv) + "\n" + "\n\n".join(entries_by_level[lv])
                for lv in LEVEL_ORDER if entries_by_level.get(lv)]
    return INTRO + "\n\n" + "\n\n".join(sections)


def _render(shown, key="applies_to"):
    """The block for the shown directions (any order): by level, most specific first; within a level in fill order;
    codes from d[key]. Returns (text, [(direction record, its number)])."""
    by_level, numbered, n = {}, [], 0
    for level in LEVEL_ORDER:
        for d in sorted((x for x in shown if x["level"] == level), key=lambda x: x["priority"]):
            n += 1
            by_level.setdefault(level, []).append(_entry(n, d, key))
            numbered.append((d, n))
    return _assemble(by_level), numbered


def select_standards(codes, rows, max_chars: int) -> list:
    """One record per distinct direction that applies to any of `codes` (a ranked list, best first): title, level
    (its most specific level when the same text is filed at several), applies_to (the listed codes it covers, in list
    order), best_rank (1-based rank of the first of them), identifiers and sheet_rows (the English sheet's), direction
    (its text), shown (False: left out over max_chars), n (its number in the block; None if left out) and entry (its
    text in the block; None if left out). Shown records come first, in the order of the block, then the left-out ones
    in fill order. standards_block renders the shown ones."""
    hits = {}
    for i, code in enumerate(codes):
        for r in rows:
            if not applies(r, code):
                continue
            h = hits.setdefault(r["direction"], {"title": r["title"], "codes": [], "best_rank": i + 1,
                                                 "level_i": LEVEL_ORDER.index(r["level"]), "identifiers": [],
                                                 "rows": [], "first": len(hits)})
            h["level_i"] = min(h["level_i"], LEVEL_ORDER.index(r["level"]))
            if code not in h["codes"]:
                h["codes"].append(code)
            for key, val in (("identifiers", r.get("identifier")), ("rows", r.get("sheet_row"))):
                if val is not None and val not in h[key]:
                    h[key].append(val)
    recs = [{"title": h["title"], "level": LEVEL_ORDER[h["level_i"]], "applies_to": h["codes"],
             "best_rank": h["best_rank"], "identifiers": h["identifiers"], "sheet_rows": h["rows"],
             "direction": direction.strip(), "priority": (h["best_rank"], h["level_i"], h["first"]),
             "measured": [dotted(c) for c in h["codes"]]}
            for direction, h in hits.items()]
    recs.sort(key=lambda d: d["priority"])
    shown = []
    for d in recs:   # fill order: best-ranked code first, then the most specific level
        if len(_render(shown + [d], "measured")[0]) <= max_chars:
            shown.append(d)
    numbered = _render(shown)[1] if shown else []
    out = []
    for d, n in numbered:
        out.append({**{k: v for k, v in d.items() if k not in ("priority", "measured")}, "shown": True, "n": n,
                    "entry": _entry(n, d)})
    kept = {id(d) for d in shown}
    out += [{**{k: v for k, v in d.items() if k not in ("priority", "measured")}, "shown": False, "n": None,
             "entry": None}
            for d in recs if id(d) not in kept]
    return out


def standards_block(codes, rows, max_chars: int) -> tuple:
    """(block, number of directions shown, number left out over max_chars); block is "" when none is shown."""
    sel = select_standards(codes, rows, max_chars)
    by_level = {}
    for d in sel:
        if d["shown"]:   # in the block's order
            by_level.setdefault(d["level"], []).append(d["entry"])
    n_shown = sum(d["shown"] for d in sel)
    return (_assemble(by_level) if n_shown else ""), n_shown, len(sel) - n_shown
