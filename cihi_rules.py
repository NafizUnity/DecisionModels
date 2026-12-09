#!/usr/bin/env python3
"""Code-choice rules from the CIHI coding standards (English sheet), per ICD-10-CA code, for review. Read-only on inputs.

  python3 cihi_rules.py --english .../English.json --index $INDEX --out-dir DIR [--all-dropped]

Rows: ICD-10-CA rows at code, sub-category or category level, and rows without a level (block and chapter rows are
skipped: the same text for every code inside cannot tell codes apart). Text repairs come first: Windows-1252
characters exported as C1 control characters (en dash, quotes, bullets) are decoded, dashes lost between codes are
restored ("E10E14" -> "E10–E14"); all are listed in the review. Each paragraph of a direction is one rule candidate;
its labels (DAD, NACRS, Note, Exception, "Refer to the coding standard ...") are removed, and its sentences (a lead-in
with its bullet lines counts as one) are dropped when about
  an additional code ("assign an additional code", "also assign"), significance ("regardless of significance"),
  sequencing, the main diagnosis (MRDx), diagnosis typing, CCI/interventions, optional codes, or asking the physician.
What remains is kept as one rule when it chooses a code (assign/select/classify/use with a named code, "the code
for/indicating/from ...", "only when", "cannot be assumed", "do not assign/use"); otherwise it is dropped as "does
not choose a code". "Effective <date>:" prefixes are removed and kept as the rule's 'effective' field (newer rules may
not match how older references were coded). A rule that names codes is attached to those index codes (a category
named attaches to its codes); one that names none, to the codes its row's identifier covers. The same rule from
several rows is kept once per code.
Writes DIR/cihi_rules.jsonl (one line per code: code, description, rules with their source rows) and
DIR/cihi_rules_review.md (kept rules with the codes they attach to; dropped units by reason). DIR must not already
hold these files. Rule text is CIHI's (no patient data). Standard library only.
"""
import argparse
import collections
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cihi_coverage import CELL, HEAD, SPECIFIC, covers  # noqa: E402
from decision_eval import load_descriptions, plain, sha  # noqa: E402
from hier_build import stop  # noqa: E402

DIRECTION = "Canadian Coding Standard Direction"
LABELS = {"dad", "nacrs", "dad/nacrs", "dad / nacrs", "note", "exception"}
BULLET = re.compile(r'^\s*["“”•●▪◦·\-–−]\s+')
GLUED = re.compile(r"(?<![A-Z0-9.])([A-Z]\d{2}(?:\.\d+)?\*?)([A-Z]\d{2}(?:\.\d+)?)(?![0-9])")
CHAPTER_GAP = re.compile(r"(Chapter [IVXL]+)\s{2,}")
NAMED = re.compile(r"(?<![A-Z0-9])([A-Z]\d{2}(?:\.\d{1,3})?)(?:\*|†)?(?:\s*[–-]\s*([A-Z]\d{2}(?:\.\d{1,3})?))?")
VERB = re.compile(r"\b(assign|select|classify|use)\b", re.I)
CHOICE = re.compile(r"\bthe code (for|indicating|from)\b|\bonly when\b|\bcannot be assumed\b|\bdo not (assign|use)\b", re.I)
LEAD = re.compile(r"^(?:(?:DAD|NACRS|DAD/NACRS)\s*[-–]\s*)?(?:Effective ([A-Z][a-z]+ \d{1,2}, \d{4})\s*:\s*)?")
NOISE = [  # (reason, pattern), checked in this order
    ("additional code", re.compile(r"\badditional code\b|\balso assign\b|use additional code", re.I)),
    ("reporting requirement", re.compile(r"regardless of significance", re.I)),
    ("sequencing", re.compile(r"\bsequenc", re.I)),
    ("main diagnosis (MRDx)", re.compile(r"\bMRDx\b|most responsible|main problem|major reason for (hospitali[sz]ation|admission)", re.I)),
    ("diagnosis typing", re.compile(r"diagnosis typ|significant diagnosis|\bother problem\b|\bcomorbid|\btype \(\d\)", re.I)),
    ("CCI / interventions", re.compile(r"\bCCI\b|\bintervention|\d\.\^\^", re.I)),
    ("optional code", re.compile(r"\boptional\b|data needs", re.I)),
    ("ask the physician", re.compile(r"seek (further )?(information|clarification)|query the physician|consult the physician", re.I)),
]


def clean(text):
    """Repaired text and the repairs made."""
    repairs = []

    def c1(m):   # a Windows-1252 character (en dash, quotes, bullet) exported as a C1 control character
        ch = bytes([ord(m.group(0))]).decode("cp1252", errors="replace")
        repairs.append(f"U+{ord(m.group(0)):04X} -> {ch!r}")
        return ch
    text = re.sub(r"[\u0080-\u009f]", c1, text)

    def glue(m):
        repairs.append(f"{m.group(0)} -> {m.group(1)}–{m.group(2)}")
        return f"{m.group(1)}–{m.group(2)}"

    def gap(m):
        repairs.append(f"'{m.group(0)}' -> '{m.group(1)} – '")
        return f"{m.group(1)} – "
    text = GLUED.sub(glue, text)
    text = CHAPTER_GAP.sub(gap, text)
    return text, repairs


def paragraphs_of(text):
    """The direction's paragraphs, each cut into parts (sentences; bullet lines join the part they complete)."""
    return [p for p in (parts_of(para) for para in re.split(r"\n\s*\n", text)) if p]


def parts_of(para):
    """A paragraph cut into parts; label lines and "Refer to the coding standard" lines removed."""
    units = []
    lines = [ln.rstrip() for ln in para.split("\n") if ln.strip()]
    heading = None
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.lower().rstrip(":") in LABELS:
            continue
        if s.lower().startswith("refer to the coding standard"):
            continue
        if BULLET.match(ln):
            item = "- " + BULLET.sub("", ln).strip()
            prev = units[-1] if units else ""
            if units and (prev.endswith((":", ";", ",")) or re.search(r"\b(and|or|assign|of)$", prev)
                          or not re.search(r"[.!?)]$", prev)):
                units[-1] = f"{prev} {item}"
            else:
                units.append(item)
            continue
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if (len(s) < 60 and not re.search(r"[.:;,]$", s) and nxt and not VERB.search(s)
                and not BULLET.match(lines[i + 1])):   # a sub-heading (a short line before bullets is a lead-in)
            heading = s
            continue
        for k, sent in enumerate(re.split(r"(?<=[.])\s+(?=[A-Z])", s)):
            if k > 0 and re.match(r"(It|This|These|They|Such)\b", sent):   # continues the sentence before
                units[-1] = f"{units[-1]} {sent}"
            else:
                units.append(f"{heading}: {sent}" if heading and k == 0 else sent)
        heading = None
    return [" ".join(u.split()) for u in units if u.strip()]


def named_codes(unit):
    """Single codes named in the unit (ranges are not used for narrowing), as plain codes."""
    return {plain(m.group(1)) for m in NAMED.finditer(unit) if not m.group(2)}


def noise(part):
    for reason, pat in NOISE:
        if pat.search(part):
            return reason
    return None


def chooses(text):
    return bool(CHOICE.search(text) or (VERB.search(text) and named_codes(text)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--english", required=True, help="the English sheet as JSON (row objects keyed by cell)")
    ap.add_argument("--index", required=True, help="icd_snomed_index.jsonl (the codes rules can attach to)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--all-dropped", action="store_true", help="list every dropped unit (default: 8 per reason)")
    args = ap.parse_args()
    out = Path(args.out_dir).resolve()
    for f in ("cihi_rules.jsonl", "cihi_rules_review.md"):
        if (out / f).exists():
            stop(f"{out / f} exists; choose another --out-dir")

    rows = json.load(open(args.english, encoding="utf8"))
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        stop(f"{args.english} is not a JSON array of row objects")
    want = {**HEAD, "direction": DIRECTION}
    col = {}
    for k, v in rows[0].items():
        m = CELL.match(k)
        for name, text in want.items():
            if m and isinstance(v, str) and " ".join(v.split()) == text:
                col[name] = m.group(1)
    if set(want) - set(col):
        stop(f"{args.english}: header columns not found: {[want[k] for k in set(want) - set(col)]}")

    desc = load_descriptions(args.index)
    by_plain = collections.defaultdict(list)
    for c in desc:
        by_plain[plain(c)].append(c)
    all_plain = sorted(by_plain)

    seen_levels = collections.Counter()
    kept = {}             # unit text -> {"rows", "titles", "identifiers", "levels", "codes", "how"}
    dropped = collections.defaultdict(dict)   # reason -> unit -> rows
    repairs, empty_scope, unread = [], [], []
    n_rows = 0
    for obj in rows[1:]:
        cells, row = {}, None
        for k, v in obj.items():
            m = CELL.match(k)
            if m:
                cells[m.group(1)], row = v, int(m.group(2))
        if not cells or "ICD-10-CA" not in str(cells.get(col["system"], "")):
            continue
        ident = " ".join(str(cells.get(col["id"], "")).split())
        level = " ".join(str(cells.get(col["level"], "")).split()).lower()
        seen_levels[level or "(none)"] += 1
        if level and level not in SPECIFIC:
            continue
        test = covers(ident)
        if test is None:
            unread.append(f"row {row}: {ident!r}")
            continue
        n_rows += 1
        scope = [p for p in all_plain if test(p)]
        if not scope:
            empty_scope.append(f"row {row}: {ident}")
        title = " ".join(str(cells.get(col["title"], "")).split())
        text, rep = clean(str(cells.get(col["direction"], "")))
        repairs += [f"row {row}: {r}" for r in rep]
        for parts in paragraphs_of(text):
            effective, keep = None, []
            for part in parts:
                m = LEAD.match(part)
                effective = effective or m.group(1)
                part = part[m.end():].strip()
                if not part:
                    continue
                # a lead-in with bullets: check the lead-in and each bullet on its own; a noisy bullet goes, the rest stays
                segs = re.split(r" (?=- )", part)
                lead_reason = noise(segs[0])
                if lead_reason or len(segs) == 1:
                    if lead_reason:
                        dropped[lead_reason].setdefault(re.sub(r"^- ", "", part), []).append(row)
                    else:
                        keep.append(part)
                    continue
                good = [segs[0]]
                for s in segs[1:]:
                    r = noise(s)
                    if r:
                        dropped[r].setdefault(re.sub(r"^- ", "", s), []).append(row)
                    else:
                        good.append(s)
                if len(good) > 1:
                    keep.append(" ".join(good))
            u = re.sub(r"^- ", "", " ".join(keep))
            u = re.sub(r"\s*[;,]\s*(and/or|and|or)?\s*$", "", u)   # a dangling "; and" after a dropped bullet
            if not u:
                continue
            if not chooses(u):
                dropped["does not choose a code"].setdefault(u, []).append(row)
                continue
            names = named_codes(u)
            named = sorted({p for n in names for p in all_plain if p.startswith(n)})
            # a rule that names codes goes to those codes; one that names none, to its row's whole scope
            codes, how = (named, "named") if named else (scope, "scope")
            k = kept.setdefault(u, {"rows": [], "titles": [], "identifiers": [], "levels": [], "codes": set(), "how": set(),
                                    "effective": effective})
            for key, val in (("rows", row), ("titles", title), ("identifiers", ident), ("levels", level or "(none)")):
                if val not in k[key]:
                    k[key].append(val)
            k["codes"].update(codes)
            k["how"].add(how)

    per_code = collections.defaultdict(list)
    for u, k in kept.items():
        for p in k["codes"]:
            for c in by_plain[p]:
                per_code[c].append({"text": u, "rows": k["rows"], "titles": k["titles"], "identifiers": k["identifiers"],
                                    "levels": k["levels"], "attached_by": "/".join(sorted(k["how"])),
                                    "effective": k["effective"]})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "cihi_rules.jsonl", "w", encoding="utf8") as fh:
        for c in sorted(per_code):
            fh.write(json.dumps({"code": c, "description": desc[c], "rules": per_code[c]}, ensure_ascii=False) + "\n")

    n_drop = sum(len(v) for v in dropped.values())
    md = [f"# CIHI code-choice rules: review\n",
          f"Made {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} from `{args.english}` "
          f"(sha256 {sha(Path(args.english))[:12]}) and index `{args.index}` (sha256 {sha(Path(args.index))[:12]}).\n",
          "| | count |\n|---|---|",
          f"| ICD-10-CA rows by level | {', '.join(f'{k} {v}' for k, v in seen_levels.most_common())} |",
          f"| rows used (code / sub-category / category / no level) | {n_rows} |",
          f"| distinct units kept | {len(kept)} |",
          f"| distinct units dropped | {n_drop} ({'; '.join(f'{r} {len(v)}' for r, v in sorted(dropped.items(), key=lambda x: -len(x[1])))}) |",
          f"| codes with at least one rule | {len(per_code)} |",
          f"| rules with an effective date | {sum(1 for k in kept.values() if k['effective'])} |",
          f"| identifiers covering no index code | {len(empty_scope)} |",
          f"| text repairs | {len(repairs)} |", ""]
    md.append("## Kept rules (each with the codes it attaches to)\n")
    for i, (u, k) in enumerate(sorted(kept.items(), key=lambda x: (x[1]["identifiers"][0], x[0])), 1):
        codes = sorted(k["codes"])
        shown = ", ".join(codes[:15]) + (f", ... ({len(codes)} codes)" if len(codes) > 15 else "")
        eff = f" **[effective {k['effective']}]**" if k["effective"] else ""
        md.append(f"**{i}.**{eff} {u}  \n*rows {', '.join(map(str, k['rows']))}; {'; '.join(k['titles'])}; identifier "
                  f"{', '.join(k['identifiers'])} ({', '.join(k['levels'])}); attached by {'/'.join(sorted(k['how']))} "
                  f"to {shown or 'no index code'}*\n")
    md.append("## Dropped units, by reason\n")
    for reason, units in sorted(dropped.items(), key=lambda x: -len(x[1])):
        md.append(f"### {reason} ({len(units)})\n")
        for u, rws in list(units.items())[: None if args.all_dropped else 8]:
            md.append(f"- {u[:300]}{' ...' if len(u) > 300 else ''} *(rows {', '.join(map(str, rws[:6]))})*")
        if not args.all_dropped and len(units) > 8:
            md.append(f"- ... {len(units) - 8} more (use --all-dropped)")
        md.append("")
    for head, items in (("Identifiers covering no index code", empty_scope), ("Identifiers not read", unread),
                        ("Text repairs", repairs)):
        md.append(f"## {head} ({len(items)})\n")
        md += [f"- {x}" for x in items] + [""]
    (out / "cihi_rules_review.md").write_text("\n".join(md), encoding="utf8")

    print(f"rows used: {n_rows}; units kept: {len(kept)}; dropped: {n_drop} "
          f"({', '.join(f'{r} {len(v)}' for r, v in sorted(dropped.items(), key=lambda x: -len(x[1])))})")
    print(f"codes with at least one rule: {len(per_code)}; identifiers covering no index code: {len(empty_scope)}; "
          f"text repairs: {len(repairs)}")
    print(f"wrote {out / 'cihi_rules.jsonl'}\nwrote {out / 'cihi_rules_review.md'}")


if __name__ == "__main__":
    main()
