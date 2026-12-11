"""No-notes evaluation on retrieval-ranking files (keys: entity_id, entity_text, query_text, ground_truth_codes, rankings{source: [codes]}).

  python decision_eval.py build --src FILE.json --run-dir results/NAME       # requests.jsonl (contains entity text; keep it with the data)
      [--descriptions icd_snomed_index.jsonl]                                 # options carry each code's long description
      [--top K]                                                               # only the retriever's first K codes per list
      [--notes notes.jsonl [--max-note-chars 3000]]                           # context: the note's start, then the entity
      [--notes notes.jsonl --note-window 500]                                 # context: the note around the entity
  python run_decision_model.py run ELEPHANT --gpu 1 --run-dir results/NAME   # one model at a time, resumable
  python decision_eval.py report --run-dir results/NAME [--smoke]            # tables in results/NAME

Each request gives the model EVERY code in one source's ranking (at most 255, the limit of all three models). Top-k is
then taken from the model's own probabilities: hit@k = the reference code is among the model's k most likely codes. The
retriever's hit@k on the same lists is the baseline. Each option's key is the code itself with no description, so the
models see e.g. "A. E11.9" (Elephant), "A: E11.9" (Drex), {"option_id": "E11.9"} (Clef, which sorts options by key, so
its input does not depend on the order). Original order is the pipeline as ranked; shuf1 removes position as a cue.
With --descriptions, each option's value is the code's long_description (short_description when long is empty), so the
models see "A. E119: Type 2 diabetes ..." / "A: E119: ..." / {"description": "...", "option_id": "E119"}; every model
adds the code itself. check_descriptions.py checks an index before such a build.
With --top K, each request holds only the first K codes of the source's ranking (shorter lists are kept whole); a
reference code ranked below K is then not an option and counts as a miss, so the ceiling is the retriever's hit@K.
Without --top, requests and option orders are exactly those of the whole-list runs.
With --notes, the context is "Clinical note:\n<the note's first --max-note-chars characters>\n\nDiagnosis: <entity text>"
and the question QUESTION_NOTE; options and orders are the same as without it. Each request also keeps the entity text
alone (entity_state) for the LLM picker. Without --notes the context is the entity text only.
With --descriptions and --synonyms N, each option also lists up to N SNOMED terms from the same index:
"<description> (also: t1; t2; t3)". Terms come from maps whose rule for the code is always_true and whose mapping_mode
is automatic or error (see load_synonyms); --synonym-pick fixed gives every entity the same terms (most general first),
match the terms sharing the most words with the entity text. The build prints the request sizes and warns when a list
may exceed a 16,000-token limit.
With --notes and --note-window B (instead of --max-note-chars), the excerpt is the note from B characters before the
mention (note[start:end]) to B characters after it, clipped where the note begins or ends. A cut inside the note moves
outward to the nearest whitespace (at most 20 characters) and is shown as "..."; the header, question and options are
the same as with --max-note-chars.
With --rules cihi_rules.jsonl (cihi_rules.py), each request's context ends with "\n\nCoding rules for codes in this
list:\n- [D62] <rule>\n- [J189, J159] <rule>": the rules of the codes among the retriever's first --rules-top (default
20) codes of that source's list, each rule once with the listed codes it covers, in the order of their first code in the
ranking (so the block does not depend on the option order). A list with no such code gets no block: its request is
exactly the one built without --rules. Options are unchanged. Rules with an effective date are left out unless
--rules-keep-dated.
With --standards cihi_standards.jsonl (cihi_standards.py; not with --rules), each request's context ends with "\n\n" and
the LLM picker's CIHI standards block (cihi_block.py, the same code and text): the directions that apply to the
retriever's first --standards-top (default 20) codes of that source's list, most specific level first, under
--standards-max-chars (default 6000) characters, levels from --standards-levels (default all five). A list with no
direction gets no block (its request is exactly the one built without --standards). Options are unchanged.
With --notes and --note-full (instead of --max-note-chars / --note-window), the excerpt is the whole note; with
--note-cap C, a note longer than C characters is cut to the window of C // 2 characters each side of the mention
(note_full, the same function as picker_build.py --note full).
With --prompt stage2 (needs --notes; not with --rules), the context is the LLM picker's stage-2 sections
(stage2_prompt.py): "<note>...</note>", "<coding_standards>...</coding_standards>" (with --standards, when the list
has a direction) and "<entity>...</entity>", and the question stage2_prompt.QUESTION (QUESTION_STANDARDS when the
request shows a block). Options are unchanged.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cihi_block  # noqa: E402
import lh_core  # noqa: E402
import stage2_prompt  # noqa: E402
from run_decision_model import cell_metrics, load_requests, n_tied_top, model_view, order_for, parse_sources, rank_options, retriever_rankings, select_requests  # noqa: E402

LADDER = (1, 3, 5, 10, 20, 50, 100, 200)   # hit@k cutoffs, taken from the ranking over ALL options of a request
MAX_OPTIONS = 255            # Elephant (schema MAX_CHOICE_OPTIONS) and Drex (255 answer labels); Clef has no fixed limit
ORDERS = ("original", "shuf1")
SOURCES = ("csv_dense", "snomed_fsn", "snomed_syn", "rrf_csv+fsn", "rrf_csv+syn", "rrf_fsn+syn", "rrf_csv+fsn+syn")
NAMES = {m: info["label"] for m, info in lh_core.MODELS_INFO.items()}
QUESTION = "Which ICD-10-CA code best matches the diagnosis described above?"
# With --notes: the context is the note's first --max-note-chars characters, then the entity text under "Diagnosis:".
QUESTION_NOTE = "Based on the clinical note as context, which ICD-10-CA code best matches the diagnosis?"
# Optional per-entity link to the clinical note (fused ranking files): copied into every request and prediction row so
# the LLM picker can find the note. The models never see it (it is outside "record").
NOTE_KEYS = ("note_id", "start", "end")


def cutoffs(top, longest):
    """hit@k cutoffs: the ladder up to K for a --top K build (K itself included: --top 10 -> 1,3,5,10; --top 20 ->
    1,3,5,10,20; --top 15 -> 1,3,5,10,15); for whole lists, the ladder up to the longest list."""
    k_max = top if top else longest
    ks = [k for k in LADDER if k <= k_max]
    return ks + [top] if top and top not in ks else ks


def parse_ks(text):
    """--ks '1,3,5,10' or '1 3 5 10' -> sorted unique whole numbers of 1 or more."""
    try:
        ks = sorted({int(x) for x in text.replace(",", " ").replace("[", " ").replace("]", " ").split()})
    except ValueError:
        raise argparse.ArgumentTypeError(f"--ks takes whole numbers, e.g. '1,3,5,10' (got {text!r})")
    if not ks or ks[0] < 1:
        raise argparse.ArgumentTypeError("--ks needs at least one number, all 1 or more")
    return ks


def load_notes(path):
    """note_id -> note_text. Stops on a bad line, a line without note_id/note_text, or a note_id given twice with
    different text."""
    notes = {}
    with open(path, encoding="utf8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                sys.exit(f"STOPPED: {path} line {n} is not JSON")
            nid, text = (rec.get("note_id"), rec.get("note_text")) if isinstance(rec, dict) else (None, None)
            if nid in (None, "") or not isinstance(text, str):
                sys.exit(f"STOPPED: {path} line {n} has no note_id or no note_text")
            if notes.setdefault(str(nid), text) != text:
                sys.exit(f"STOPPED: {path} has note_id {nid} twice with different text")
    return notes


def squash(text):
    return " ".join((text or "").lower().split())


def note_context(note_text, max_chars, entity_state):
    """The DM's context with a clinical note: the note's first max_chars characters, then the entity text."""
    return f"Clinical note:\n{note_text[:max_chars]}\n\nDiagnosis: {entity_state}"


WORD_SLACK = 20   # a window's cut moves outward at most this many characters to reach whitespace


def note_window(note_text, start, end, b):
    """The note from b characters before the mention (start) to b characters after it (end), clipped to the note.
    Each cut inside the note moves outward to the nearest whitespace (at most WORD_SLACK characters; a longer word is
    cut where it is) and is shown as "...". Returns (excerpt, clipped at the note's start, clipped at its end)."""
    n = len(note_text)
    lo, hi = max(0, start - b), min(n, end + b)
    if 0 < lo and not note_text[lo - 1].isspace():
        j = lo
        while j > max(0, lo - WORD_SLACK) and not note_text[j - 1].isspace():
            j -= 1
        if j == 0 or note_text[j - 1].isspace():
            lo = j
    if hi < n and not note_text[hi].isspace():
        j = hi
        while j < min(n, hi + WORD_SLACK) and not note_text[j].isspace():
            j += 1
        if j == n or note_text[j].isspace():
            hi = j
    text = note_text[lo:hi].strip()
    return ("..." if lo > 0 else "") + text + ("..." if hi < n else ""), start - b < 0, end + b > n


def window_context(note_text, start, end, b, entity_state):
    """The DM's context with a note window: the note around the mention (note_window), then the entity text."""
    return f"Clinical note:\n{note_window(note_text, start, end, b)[0]}\n\nDiagnosis: {entity_state}"


def merged_context(entity, query):
    entity, query = entity.strip(), query.strip()
    return entity if entity.lower() == query.lower() else f"{entity} (expanded: {query})"


def cap_rankings(data):
    """Keep the first MAX_OPTIONS codes of every ranking (the most the models take; a retriever may return more, e.g.
    500). Done right after loading, so validation, descriptions, retriever ranks and requests all see the same codes:
    a reference code ranked below MAX_OPTIONS is not an option and counts as a miss. Returns (lists cut, longest list)."""
    cut, longest = 0, 0
    for d in data:
        if not isinstance(d, dict) or not isinstance(d.get("rankings"), dict):
            continue   # validate() reports it
        for s, r in d["rankings"].items():
            if isinstance(r, list):
                longest = max(longest, len(r))
                if len(r) > MAX_OPTIONS:
                    d["rankings"][s] = r[:MAX_OPTIONS]
                    cut += 1
    return cut, longest


def validate(data):
    """Every problem in the file (entity ids and code values only; no entity or query text). Empty list = usable."""
    if not isinstance(data, list) or not data:
        return ["the file must hold a non-empty JSON list of entities"]
    problems, seen = [], set()
    for n, d in enumerate(data):
        eid = d.get("entity_id") if isinstance(d, dict) else None
        where = f"entity #{n} (entity_id {eid!r})"
        if not isinstance(d, dict):
            problems.append(f"entity #{n} is not an object"); continue
        missing = [k for k in ("entity_id", "entity_text", "ground_truth_codes", "rankings") if k not in d]
        if missing:
            problems.append(f"{where}: missing keys {missing}"); continue
        if not isinstance(eid, (str, int)) or str(eid) == "" or "|" in str(eid):
            problems.append(f"{where}: entity_id must be a non-empty string or number without '|'")
        elif str(eid) in seen:
            problems.append(f"{where}: duplicate entity_id")
        seen.add(str(eid))
        if not isinstance(d["entity_text"], str) or not d["entity_text"].strip():
            problems.append(f"{where}: empty entity_text")
        if d.get("query_text") is not None and not isinstance(d["query_text"], str):
            problems.append(f"{where}: query_text is not a string")
        # optional note link (kept in requests.jsonl for the LLM picker with notes): all of note_id/start/end or none
        has = [k for k in NOTE_KEYS if k in d]
        if has and len(has) < len(NOTE_KEYS):
            problems.append(f"{where}: has {has} but not {[k for k in NOTE_KEYS if k not in d]}")
        elif has:
            if not isinstance(d["note_id"], (str, int)) or str(d["note_id"]) == "":
                problems.append(f"{where}: note_id must be a non-empty string or number")
            if not all(isinstance(d[k], int) and not isinstance(d[k], bool) for k in ("start", "end")) \
                    or not 0 <= d["start"] <= d["end"]:
                problems.append(f"{where}: start/end must be whole numbers with 0 <= start <= end")
        gts = d["ground_truth_codes"]
        if not isinstance(gts, list) or len(set(map(str, gts))) != 1 or not all(isinstance(c, str) and c.strip() == c and c for c in gts):
            problems.append(f"{where}: needs exactly one ground-truth code (a non-empty string without spaces), found {gts!r}")
        if not isinstance(d["rankings"], dict):
            problems.append(f"{where}: rankings is not an object"); continue
        for source in SOURCES:
            ranking = d["rankings"].get(source)
            if ranking is None:
                problems.append(f"{where}: no ranking '{source}' (found: {sorted(d['rankings'])})"); continue
            if not isinstance(ranking, list) or not ranking:
                problems.append(f"{where}: {source} is not a non-empty list of codes"); continue
            if not all(isinstance(c, str) and c and c.strip() == c and " " not in c for c in ranking):
                problems.append(f"{where}: {source} has codes that are not non-empty strings without spaces")
            elif len(set(ranking)) < len(ranking):
                problems.append(f"{where}: {source} lists {len(ranking) - len(set(ranking))} code(s) more than once")
            elif len(ranking) < 2:
                problems.append(f"{where}: {source} has {len(ranking)} code; a choice needs at least 2")
            elif len(ranking) > MAX_OPTIONS:   # cap_rankings() runs first; this guards a caller that skips it
                problems.append(f"{where}: {source} has {len(ranking)} codes; the models take at most {MAX_OPTIONS}")
    with_note = sum(isinstance(d, dict) and "note_id" in d for d in data)
    if 0 < with_note < len(data):
        problems.append(f"note_id/start/end are on {with_note} of {len(data)} entities: give them on all or none")
    return problems


def load_descriptions(path):
    """code -> long_description (short_description when long is empty), whitespace collapsed. Stops on a bad line,
    a record without a code or description, or a code listed twice with different text."""
    desc = {}
    with open(path, encoding="utf8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                sys.exit(f"STOPPED: {path} line {n} is not JSON; nothing was written")
            code = rec.get("code") if isinstance(rec, dict) else None
            text = next((" ".join(t.split()) for t in (rec.get("long_description"), rec.get("short_description"))
                         if isinstance(t, str) and t.strip()), None) if code else None
            if not isinstance(code, str) or not text:
                sys.exit(f"STOPPED: {path} line {n} has no code or no description; nothing was written")
            if desc.get(code, text) != text:
                sys.exit(f"STOPPED: {path} lists {code} twice with different descriptions; nothing was written")
            desc[code] = text
    return desc


SYN_PICKS = ("fixed", "match")
OVERLONG_WARN_TOKENS = 14000   # build warning: a request above this (characters / 4) may exceed a 16,000-token limit
# SNOMED maps kept for synonyms: the rule pointing at the code is unconditional (always_true), and the map's
# mapping_mode is automatic or error. mapping_mode is undocumented in the index; our reading of the counts: "error"
# and "needs_review" together match the maps whose advice carries modifiers (e.g. "additional code may be needed"), so
# their terms still describe the coded condition; needs_context / needs_review maps depend on age, sex or review, and
# are left out. Automatic maps, then single-code maps (groups_count 1), come first.
SYN_MODE_RANK = {"automatic": 0, "error": 1}
LATERALITY = {"left", "right", "bilateral", "both", "unilateral"}
STOPWORDS = {"of", "the", "and", "or", "in", "on", "with", "without", "to", "for", "by", "a", "an", "as", "at", "due",
             "not", "other", "unspecified", "nos", "nec", "specified", "type"}


def plain(code):
    """A code without dots or spaces, upper-case (E11.9 -> E119), to compare map targets with index codes."""
    return (code or "").replace(".", "").replace(" ", "").upper()


def syn_key(text):
    """A term without case, spacing or laterality words (left/right/both...): 'Contusion of right toe' and
    'Contusion of left toe' are one term."""
    return " ".join(w for w in squash(text).replace(",", " ").split() if w not in LATERALITY)


def content_words(text):
    """Lower-case words of 3+ letters, minus STOPWORDS and LATERALITY, with crude endings removed (-ing, -ed, -es, -s,
    then a final -e): bruised / bruise / bruises -> bruis, toes -> toe."""
    out = set()
    for w in "".join(ch if ch.isalnum() else " " for ch in (text or "").lower()).split():
        if len(w) < 3 or w in STOPWORDS or w in LATERALITY:
            continue
        if w.endswith("ing") and len(w) > 5:
            w = w[:-3]
        elif w.endswith("ed") and len(w) > 4:
            w = w[:-2]
        elif w.endswith("es") and len(w) > 4:
            w = w[:-2]
        elif w.endswith("s") and len(w) > 3:
            w = w[:-1]
        if w.endswith("e") and len(w) > 4:
            w = w[:-1]
        out.add(w)
    return out


def load_synonyms(path, desc):
    """code -> its SNOMED terms in the fixed order: [(term, words)]. Kept: maps whose rule for the code is always_true
    and whose mapping_mode is automatic or error; one term per laterality-free wording; not a copy of the code's own
    descriptions. Fixed order: automatic before error, single-code maps first, preferred before accepted terms, then
    the fewest words beyond the code's description (the most general), then shorter, then alphabetical. The shown term
    has its laterality words removed (its first letter upper-case)."""
    out, kept_maps, all_maps = {}, 0, 0
    with open(path, encoding="utf8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            code = rec.get("code")
            if code not in desc:
                continue
            own = {syn_key(rec.get("long_description")), syn_key(rec.get("short_description"))}
            base = content_words(desc[code])
            cand = {}
            for m in rec.get("snomed_maps") or []:
                all_maps += 1
                sn = (m or {}).get("snomed") or {}
                mode = SYN_MODE_RANK.get(sn.get("mapping_mode"))
                rules = [((r.get("mapRule") or {}).get("type")) for g in sn.get("groups_full") or []
                         for r in g.get("rules") or [] if plain(r.get("mapTarget")) == plain(code)]
                if mode is None or not rules or any(t != "always_true" for t in rules):
                    continue
                kept_maps += 1
                multi = int((sn.get("groups_count") or 1) > 1)
                for s in (sn.get("ca_terms") or {}).get("synonyms") or []:
                    k = syn_key(s.get("term"))
                    if not k or k in own:
                        continue
                    shown = k[0].upper() + k[1:]
                    words = content_words(k)
                    sort = (mode, multi, 0 if s.get("acceptability_type") == "preferred" else 1, len(words - base),
                            len(k), k)
                    if k not in cand or sort < cand[k][0]:
                        cand[k] = (sort, shown, words)
            out[code] = [(shown, words) for _, shown, words in sorted(cand.values())]
    return out, kept_maps, all_maps


def pick_synonyms(terms, n, pick, entity_words):
    """The n terms to show: the first n in the fixed order, or (match) those sharing the most words with the
    entity text, ties and the rest in the fixed order."""
    if pick == "match":
        order = sorted(range(len(terms)), key=lambda i: (-len(terms[i][1] & entity_words), i))
        return [terms[i][0] for i in order[:n]]
    return [t for t, _ in terms[:n]]


def option_with_synonyms(description, synonyms):
    return description + (f" (also: {'; '.join(synonyms)})" if synonyms else "")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


RULES_HEADER = "Coding rules for codes in this list:"


def load_rules(path, keep_dated=False):
    """cihi_rules.py's jsonl -> (plain code -> tuple of rule ids, rule id -> text, dated rules left out). A rule with an
    'effective' date (it takes effect after the reference codes were assigned) is left out unless keep_dated."""
    rules_of, text_id, dated = {}, {}, set()
    with open(path, encoding="utf8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            if "code" not in d or not isinstance(d.get("rules"), list):
                sys.exit(f"STOPPED: {path} line {n}: not a cihi_rules.py line (needs 'code' and 'rules')")
            ids = []
            for r in d["rules"]:
                if r.get("effective") and not keep_dated:
                    dated.add(r["text"])
                    continue
                i = text_id.setdefault(" ".join(r["text"].split()), len(text_id))
                if i not in ids:
                    ids.append(i)
            code = plain(d["code"])
            if code in rules_of:
                sys.exit(f"STOPPED: {path}: code {code} appears twice")
            if ids:
                rules_of[code] = tuple(ids)
    return rules_of, {i: t for t, i in text_id.items()}, len(dated)


def rules_block(codes, rules_of, text):
    """The rules covering `codes` (a ranking's first codes), each rule once with the listed codes it covers, rules in
    the order of their first code in the ranking: ("" if none, number of rules)."""
    by_rule = {}
    for c in codes:
        for i in rules_of.get(plain(c), ()):
            by_rule.setdefault(i, []).append(c)
    if not by_rule:
        return "", 0
    lines = [f"- [{', '.join(cs)}] {text[i]}" for i, cs in by_rule.items()]
    return f"\n\n{RULES_HEADER}\n" + "\n".join(lines), len(by_rule)


def note_full(note_text, start, end, cap=None):
    """The whole note; when cap is set and the note is longer than cap characters, the window of cap // 2 characters
    each side of the mention instead (note_window: cuts moved to whitespace, shown as "..."). Returns (excerpt, cut).
    The same function for the DM's and the LLM picker's full-note builds, so both see the same text."""
    if cap is None or len(note_text) <= cap:
        return note_text, False
    return note_window(note_text, start, end, cap // 2)[0], True


def cmd_build(args):
    data = json.load(open(args.src, encoding="utf8"))
    out = Path(args.run_dir).resolve()
    if (out / "requests.jsonl").exists() or list(out.glob("predictions_*.jsonl")):
        sys.exit(f"{out} already has requests or predictions; use a new --run-dir")
    if args.top is not None and args.top > MAX_OPTIONS:
        sys.exit(f"STOPPED: --top {args.top} is above {MAX_OPTIONS}, the most options the models take; nothing was written")
    n_cut, longest = cap_rankings(data)
    origin_path = Path(args.src).with_name(Path(args.src).name + ".meta.json")
    origin = json.loads(origin_path.read_text()) if origin_path.is_file() else {}
    origin = origin if origin.get("made_by") == "stage2_rankings.py" else {}
    if origin and sha(args.src) != origin.get("out_sha256"):
        sys.exit(f"STOPPED: {args.src} differs from the file stage2_rankings.py wrote (sha256 in {origin_path.name}); "
                 "nothing was written")
    problems = validate(data)
    if problems:
        for line in problems[:30]:
            print("  " + line)
        sys.exit(f"STOPPED: {len(problems)} problem(s) in {args.src} (first {min(30, len(problems))} above); nothing was written")
    if args.top is not None and args.top < 2:
        sys.exit(f"STOPPED: --top must be at least 2 (a choice needs two options), got {args.top}; nothing was written")
    top = args.top
    notes = None
    if args.note_window is not None and args.max_note_chars is not None:
        sys.exit("STOPPED: give --max-note-chars (the note's start) or --note-window (around the entity), not both; "
                 "nothing was written")
    if (args.note_window is not None or args.max_note_chars is not None) and not args.notes:
        sys.exit("STOPPED: --max-note-chars and --note-window need --notes; nothing was written")
    window, full = args.note_window, args.note_full
    if full and (window is not None or args.max_note_chars is not None):
        sys.exit("STOPPED: give one of --max-note-chars, --note-window or --note-full; nothing was written")
    if full and not args.notes:
        sys.exit("STOPPED: --note-full needs --notes; nothing was written")
    if args.note_cap is not None and (not full or args.note_cap < 2):
        sys.exit("STOPPED: --note-cap needs --note-full and 2 or more characters; nothing was written")
    if args.prompt == "stage2" and (not args.notes or args.rules):
        sys.exit("STOPPED: --prompt stage2 needs --notes and is not used with --rules; nothing was written")
    if window is None and args.max_note_chars is None and not full:
        args.max_note_chars = 3000   # the default cut: the note's first 3000 characters
    if args.notes:   # the clinical note in the DM's context
        if window is not None and window < 1:
            sys.exit("STOPPED: --note-window must be 1 or more; nothing was written")
        if window is None and not full and args.max_note_chars < 1:
            sys.exit("STOPPED: --max-note-chars must be 1 or more; nothing was written")
        if "note_id" not in data[0]:
            sys.exit(f"STOPPED: --notes needs note_id/start/end on every entity of {args.src}; nothing was written")
        notes = load_notes(args.notes)
        missing = sorted({str(d["note_id"]) for d in data} - set(notes))
        if missing:
            sys.exit(f"STOPPED: {len(missing)} note_id(s) are not in {args.notes} (first: {missing[:5]}); nothing was written")
    if notes is not None:   # a wrong notes file shows as mentions that are not at start:end of their note
        off = [str(d["entity_id"]) for d in data
               if not squash(d["entity_text"]).startswith(squash(notes[str(d["note_id"])][d["start"]:d["end"]]) or "\0")]
        if len(off) > 0.05 * len(data):
            sys.exit(f"STOPPED: {len(off)} of {len(data)} mentions are not at start:end of their note in {args.notes} "
                     f"(first: {off[:5]}); is it the notes file of {args.src}? Nothing was written")
    desc = load_descriptions(args.descriptions) if args.descriptions else None
    option_text = "long_description" if desc else "code"
    if desc:
        missing = sorted({c for d in data for s in SOURCES for c in d["rankings"][s][:top] if c not in desc})
        if missing:
            sys.exit(f"STOPPED: {len(missing)} list code(s) have no description in {args.descriptions} "
                     f"(first: {missing[:20]}); run check_descriptions.py. Nothing was written")
    syn = None
    if args.synonyms is not None:   # SNOMED terms appended to each option's description
        if not desc:
            sys.exit("STOPPED: --synonyms needs --descriptions (the same index holds the synonyms); nothing was written")
        if args.synonyms < 1:
            sys.exit("STOPPED: --synonyms must be 1 or more; nothing was written")
        listed = {c for d in data for s_ in SOURCES for c in d["rankings"][s_][:top]}
        syn, kept_maps, all_maps = load_synonyms(args.descriptions, {c: desc[c] for c in listed})
        option_text = f"long_description+{args.synonyms}_synonyms_{args.synonym_pick}"
    elif args.synonym_pick != "fixed":
        sys.exit("STOPPED: --synonym-pick needs --synonyms N; nothing was written")
    rules = None
    if args.rules:   # a block of CIHI coding rules for the codes among the retriever's first --rules-top, after the context
        if args.rules_top < 1:
            sys.exit("STOPPED: --rules-top must be 1 or more; nothing was written")
        rules_of, rule_text, n_dated = load_rules(args.rules, args.rules_keep_dated)
        if not rules_of:
            sys.exit(f"STOPPED: no rules read from {args.rules}; nothing was written")
        rules = {"of": rules_of, "text": rule_text}
        block_n, block_chars = {s: 0 for s in SOURCES}, []
    elif args.rules_top != 20 or args.rules_keep_dated:
        sys.exit("STOPPED: --rules-top / --rules-keep-dated need --rules; nothing was written")
    std = None
    std_levels = [x for x in args.standards_levels.replace(" ", ",").split(",") if x]
    if args.standards:   # the LLM picker's CIHI standards block for the retriever's first --standards-top, after the context
        if args.rules:
            sys.exit("STOPPED: give --rules or --standards, not both; nothing was written")
        if not Path(args.standards).is_file():
            sys.exit(f"STOPPED: --standards {args.standards} not found; nothing was written")
        if args.standards_top < 1 or args.standards_max_chars < 1:
            sys.exit("STOPPED: --standards-top and --standards-max-chars must be 1 or more; nothing was written")
        if not std_levels or set(std_levels) - set(cihi_block.LEVEL_ORDER):
            sys.exit(f"STOPPED: --standards-levels {args.standards_levels!r}: choose from "
                     f"{' '.join(cihi_block.LEVEL_ORDER)}; nothing was written")
        std = cihi_block.load_standards(args.standards, std_levels)
        if not std:
            sys.exit(f"STOPPED: no direction read from {args.standards} at levels {std_levels}; nothing was written")
        block_n, block_chars, std_shown, std_left = {s: 0 for s in SOURCES}, [], [], 0
    elif (args.standards_top != 20 or args.standards_max_chars != 6000
          or std_levels != list(cihi_block.LEVEL_ORDER)):
        sys.exit("STOPPED: --standards-top / --standards-max-chars / --standards-levels need --standards; "
                 "nothing was written")
    req_chars, shown_syn = [], []   # characters of each request (context + every option), synonyms shown per option
    rows = []
    lengths = {source: [] for source in SOURCES}
    retr_rank = {source: [] for source in SOURCES}
    past_cut = span_mismatch = 0
    win_chars, clip_start, clip_end = [], 0, 0   # --note-window: excerpt lengths and windows the note's edge cut short
    full_chars, full_cut = [], 0   # --note-full: excerpt lengths, notes cut to a window by --note-cap
    for d in data:
        gt = d["ground_truth_codes"][0]
        eid = str(d["entity_id"])
        state = merged_context(d["entity_text"], d.get("query_text") or "")
        link = {"note_id": str(d["note_id"]), "start": d["start"], "end": d["end"]} if "note_id" in d else {}
        extra = {}
        if notes is not None:   # entity_state: the entity text alone, for the LLM picker (the context now holds the note)
            note = notes[str(d["note_id"])]
            span_mismatch += not squash(d["entity_text"]).startswith(squash(note[d["start"]:d["end"]]) or "\0")
            extra = {"entity_state": state}
            if full:
                excerpt, was_cut = note_full(note, d["start"], d["end"], args.note_cap)
                full_chars.append(len(excerpt))
                full_cut += was_cut
                state = f"Clinical note:\n{excerpt}\n\nDiagnosis: {state}"
            elif window is None:
                past_cut += d["end"] > args.max_note_chars
                excerpt = note[:args.max_note_chars]
                state = note_context(note, args.max_note_chars, state)
            else:
                excerpt, at_start, at_end = note_window(note, d["start"], d["end"], window)
                win_chars.append(len(excerpt))
                clip_start += at_start
                clip_end += at_end
                state = window_context(note, d["start"], d["end"], window, state)
        option_of, n_syn = {}, {}   # code -> its option text for this entity (synonyms may depend on the entity text)
        if desc:
            words = content_words(f"{d['entity_text']} {d.get('query_text') or ''}") if syn is not None else set()
            for c in {c for s_ in SOURCES for c in d["rankings"][s_][:top]}:
                if syn is None:
                    option_of[c] = desc[c]
                else:
                    chosen = pick_synonyms(syn.get(c, []), args.synonyms, args.synonym_pick, words)
                    option_of[c], n_syn[c] = option_with_synonyms(desc[c], chosen), len(chosen)
        for source in SOURCES:
            ranking = list(d["rankings"][source])[:top]                  # top=None keeps the whole ranking
            rank = ranking.index(gt) + 1 if gt in ranking else None      # the retriever's rank of the reference code
            lengths[source].append(len(ranking))
            retr_rank[source].append(rank)
            s_state, std_blk = state, ""
            if rules is not None:   # this source's block: rules for its first --rules-top codes (as the retriever ranked)
                blk, k = rules_block(ranking[:args.rules_top], rules["of"], rules["text"])
                if k:
                    s_state = state + blk
                    block_n[source] += 1
                    block_chars.append(len(blk))
            if std is not None:     # this source's block: the picker's standards block for its first --standards-top codes
                blk, k, left = cihi_block.standards_block(ranking[:args.standards_top], std, args.standards_max_chars)
                if k:
                    s_state, std_blk = state + "\n\n" + blk, blk
                    block_n[source] += 1
                    block_chars.append(len(blk))
                    std_shown.append(k)
                    std_left += left > 0
            q_text = QUESTION if notes is None else QUESTION_NOTE
            if args.prompt == "stage2":   # the picker's tagged sections, the block (if any) before the entity
                s_state = stage2_prompt.context(excerpt, std_blk, extra["entity_state"])
                q_text = stage2_prompt.question(bool(std_blk))
            if desc:
                req_chars.append(len(s_state) + sum(len(c) + len(option_of[c]) + 6 for c in ranking))
                if syn is not None:
                    shown_syn.extend(n_syn[c] for c in ranking)
            for order in ORDERS:
                # the shuffle seed keeps "all" for whole lists, so those runs reproduce the earlier option orders
                codes = order_for(ranking, order, f"{eid}|{source}", "all" if top is None else f"top{top}")
                rows.append({"request_id": f"{eid}|{source}|{order}", "entity_id": eid, **link, **extra, "source": source,
                             "order": order, "n_options": len(codes), "gt_code": gt,
                             "ground_truth_codes": list(d["ground_truth_codes"]), "answerable": rank is not None,
                             "gt_letter": gt if rank is not None else None,     # the option key of the reference code
                             "gt_position": codes.index(gt) + 1 if rank is not None else None,
                             "retriever_rank": rank, "rank1_correct": rank == 1, "codes": codes, "option_text": option_text,
                             "top": top,
                             "record": {"state": s_state, "questions": {lh_core.QUESTION_ID: {
                                 "type": "choice", "instructions": q_text,
                                 "criteria": {c: option_of[c] if desc else None for c in codes}}}}})
    held = "a source's whole ranking" if top is None else f"the first {top} codes of a source's ranking"
    if n_cut:
        held += (f" ({n_cut} lists held more than {MAX_OPTIONS} codes, up to {longest}: only their first {MAX_OPTIONS} "
                 "are read, the most the models take; a reference code ranked lower counts as a miss)")
    KS = cutoffs(top, max(max(L) for L in lengths.values()))
    print(f"{len(data)} entities. Every request holds {held}. Retriever: share of entities with the reference code "
          f"within its top k" + (f" (k above {top} cannot exceed @{top}):" if top else ":"))
    print(f"  {'source':<16} {'requests':>8} {'codes min/median/max':>20}  " + "  ".join(f"@{k:<4}" for k in KS)
          + "  in list (n)")
    for source in SOURCES:
        L, R = lengths[source], retr_rank[source]
        n_in = sum(r is not None for r in R)
        print(f"  {source:<16} {len(R) * len(ORDERS):>8} {min(L):>6}/{statistics.median(L):>5g}/{max(L):<6}  "
              + "  ".join(f"{sum(r is not None and r <= k for r in R) / len(R):.3f}" for k in KS)
              + f"  {n_in / len(R):.3f} ({n_in} of {len(R)} entities)")
    if not any(r is not None for R in retr_rank.values() for r in R):
        sys.exit("STOPPED: no reference code appears in any ranking. The code formats probably differ "
                 "(dots, case or spaces); run inspect_rankings.py and fix the file. Nothing was written.")
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "requests.jsonl.tmp"
    with open(tmp, "w", encoding="utf8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out / "requests.jsonl")
    lh_core.write_json_atomic(out / "build_meta.json", {
        "ranking_origin": ({k: origin.get(k) for k in ("made_by", "stage1_run", "stage1_model", "stage1_order",
                                                        "sources_reordered", "sources_kept_retriever_order")}
                           if origin else None),
        "src": str(Path(args.src).resolve()), "src_sha256": sha(args.src), "option_text": option_text,
        "descriptions": str(Path(args.descriptions).resolve()) if desc else None,
        "descriptions_sha256": sha(args.descriptions) if desc else None, "top": top, "requests": len(rows),
        "synonyms": args.synonyms if syn is not None else None,
        "synonym_pick": args.synonym_pick if syn is not None else None,
        **({"synonym_maps_kept": kept_maps, "synonym_maps_seen": all_maps,
            "synonyms_shown_per_option_mean": round(sum(shown_syn) / max(1, len(shown_syn)), 3)} if syn is not None else {}),
        **({"request_chars_median_p90_max": [statistics.median(req_chars), sorted(req_chars)[int(0.9 * (len(req_chars) - 1))],
                                             max(req_chars)]} if req_chars else {}),
        "max_options_read": MAX_OPTIONS, "lists_cut_to_max": n_cut, "longest_list_in_src": longest,
        "note_link": "note_id" in data[0],
        "question": (QUESTION if notes is None else QUESTION_NOTE) if args.prompt != "stage2" else stage2_prompt.QUESTION,
        **({"prompt": "stage2", "question_with_standards": stage2_prompt.QUESTION_STANDARDS}
           if args.prompt == "stage2" else {}),
        "notes": str(Path(args.notes).resolve()) if notes is not None else None,
        "notes_sha256": sha(args.notes) if notes is not None else None,
        "note_mode": (None if notes is None else "full" if full else "first" if window is None else "window"),
        "max_note_chars": args.max_note_chars if notes is not None and window is None and not full else None,
        **({"note_cap": args.note_cap, "notes_cut_to_window": full_cut,
            "note_chars_min_median_max": [min(full_chars), statistics.median(full_chars), max(full_chars)]}
           if full else {}),
        "note_window": window if notes is not None else None,
        **({"span_mismatch": span_mismatch} if notes is not None else {}),
        **({"mention_past_cut": past_cut} if notes is not None and window is None and not full else {}),
        **({"window_chars_min_median_max": [min(win_chars), statistics.median(win_chars), max(win_chars)],
            "windows_clipped_at_note_start": clip_start, "windows_clipped_at_note_end": clip_end}
           if notes is not None and window is not None else {}),
        **({"rules": str(Path(args.rules).resolve()), "rules_sha256": sha(args.rules), "rules_top": args.rules_top,
            "rules_keep_dated": args.rules_keep_dated, "rules_distinct": len(rules["text"]),
            "rules_codes": len(rules["of"]), "rules_dated_left_out": n_dated,
            "rules_block_entities_per_source": block_n,
            "rules_block_chars_min_median_max": ([min(block_chars), statistics.median(block_chars), max(block_chars)]
                                                 if block_chars else None)} if rules is not None else {}),
        **({"standards": str(Path(args.standards).resolve()), "standards_sha256": sha(args.standards),
            "standards_levels": std_levels, "standards_max_chars": args.standards_max_chars,
            "standards_top": args.standards_top, "standards_directions": len(std),
            "standards_block_version": cihi_block.BLOCK_VERSION,
            "standards_block_entities_per_source": block_n,
            "standards_block_chars_min_median_max": ([min(block_chars), statistics.median(block_chars),
                                                      max(block_chars)] if block_chars else None)}
           if std is not None else {})})
    print(f"options: {'code + ' + option_text if desc else 'bare codes'}; {'whole lists' if top is None else f'top {top} per list'}")
    if origin:
        print(f"  lists: stage-1 {origin['stage1_model']} order from {origin['stage1_run']} for "
              f"{' '.join(origin['sources_reordered'])} (the 'retriever' numbers above are stage 1's); retriever order "
              f"for {' '.join(origin['sources_kept_retriever_order']) or 'none'}")
    if syn is not None:
        print(f"  synonyms: up to {args.synonyms} per option ({args.synonym_pick}); SNOMED maps kept {kept_maps} of "
              f"{all_maps} for the listed codes; shown per option: mean {sum(shown_syn) / max(1, len(shown_syn)):.2f}, "
              f"none for {sum(x == 0 for x in shown_syn)} of {len(shown_syn)} options")
    if req_chars:
        rc = sorted(req_chars)
        big = sum(x / 4 > OVERLONG_WARN_TOKENS for x in rc)
        print(f"  request size (context + all options), characters: median {statistics.median(rc):g}, p90 "
              f"{rc[int(0.9 * (len(rc) - 1))]}, max {rc[-1]}; about {rc[-1] // 4} tokens at most (characters / 4)")
        if big:
            print(f"WARNING: {big} of {len(rc)} lists are above about {OVERLONG_WARN_TOKENS} tokens (characters / 4); "
                  f"a model with a 16,000-token limit (Drex, Clef) may mark them 'overlong', and a run stops when more "
                  f"than 20% are. MedDecider reads only 10 options and is not affected.")
    if notes is not None:
        n_notes = len({str(d['note_id']) for d in data})
        tail = (f"then 'Diagnosis: <entity text>'; question: {QUESTION_NOTE!r}" if args.prompt != "stage2"
                else "in the stage-2 '<note>' section")
        if args.prompt == "stage2":
            print(f"prompt stage2: context '<note>', '<coding_standards>' (when shown), '<entity>' (stage2_prompt.py); "
                  f"question {stage2_prompt.QUESTION!r} (with a block: {stage2_prompt.QUESTION_STANDARDS!r})")
        if full:
            fc = sorted(full_chars)
            print("context: the whole clinical note" + (f", cut to {args.note_cap // 2} characters each side of the "
                  f"mention when longer than {args.note_cap}" if args.note_cap else "")
                  + f"; {n_notes} notes; excerpt characters min/median/max {fc[0]}/{statistics.median(fc):g}/{fc[-1]}; "
                  f"cut to a window: {full_cut} of {len(data)} entities; note text at start:end differs from "
                  f"entity_text: {span_mismatch}")
        elif window is None:
            print(f"context: the clinical note's first {args.max_note_chars} characters, {tail}")
            print(f"  {n_notes} notes; mention past the cut (not in the excerpt): {past_cut} of "
                  f"{len(data)} entities; note text at start:end differs from entity_text: {span_mismatch}")
        else:
            print(f"context: the clinical note from {window} characters before the entity to {window} after it (cuts "
                  f"moved to whitespace, shown as '...'), {tail}")
            print(f"  {n_notes} notes; excerpt characters min/median/max {min(win_chars)}/{statistics.median(win_chars):g}/"
                  f"{max(win_chars)}; fewer than {window} characters before the entity (note starts first): {clip_start}, "
                  f"after it (note ends first): {clip_end} of {len(data)} entities; note text at start:end differs "
                  f"from entity_text: {span_mismatch}")
        if span_mismatch:
            print(f"WARNING: {span_mismatch} mentions do not match their note at start:end (5% or more stops the build)")
    if rules is not None:
        bc = sorted(block_chars)
        print(f"rules: {len(rules['text'])} distinct over {len(rules['of'])} codes from {args.rules}"
              + (f"; {n_dated} dated rule(s) left out" if n_dated else "") + f". After the context, '{RULES_HEADER}' "
              f"with the rules of the retriever's first {args.rules_top} codes of each list (each rule once):")
        print("  entities with a block: " + ", ".join(f"{s} {block_n[s]}/{len(data)}" for s in SOURCES))
        if bc:
            print(f"  block characters: median {statistics.median(bc):g}, p90 {bc[int(0.9 * (len(bc) - 1))]}, max {bc[-1]}")
    if std is not None:
        bc = sorted(block_chars)
        where = "In the context before '<entity>'" if args.prompt == "stage2" else "After the context"
        print(f"standards: {len(std)} directions ({','.join(std_levels)}) from {args.standards}. {where}, the "
              f"LLM picker's CIHI block for the retriever's first {args.standards_top} codes of each list, at most "
              f"{args.standards_max_chars} characters:")
        print("  entities with a block: " + ", ".join(f"{s} {block_n[s]}/{len(data)}" for s in SOURCES))
        if bc:
            print(f"  block characters: median {statistics.median(bc):g}, p90 {bc[int(0.9 * (len(bc) - 1))]}, max "
                  f"{bc[-1]}; directions shown per list: median {statistics.median(std_shown):g}, max {max(std_shown)}; "
                  f"lists with directions left out over the limit: {std_left} of {len(bc)} (all sources)")
    print(f"wrote {len(rows)} requests for {len(data)} entities ({sum(r['n_options'] for r in rows)} options in all) -> {out/'requests.jsonl'}")


def model_rank(r, p):
    """1-based rank of the reference code in the model's ordering of all options (None if it is not an option).
    Ties go to the earlier position, the same rule that picks the prediction."""
    if not r["answerable"]:
        return None
    return rank_options(list(r["record"]["questions"][lh_core.QUESTION_ID]["criteria"]), p["probabilities"])[r["gt_letter"]]


def f3(x):
    """3 decimals, or N/A for a value that does not exist (nan: e.g. hit@k above the options a model can read)."""
    return "N/A" if isinstance(x, float) and math.isnan(x) else f"{float(x):.3f}"


def f4(x, sign=False):
    """4 decimals for ranking_comparison.csv (signed for the differences), N/A for nan."""
    return "N/A" if math.isnan(x) else (f"{x:+.4f}" if sign else f"{x:.4f}")


def num(text):
    """A number read back from ranking_results.csv ('N/A' / 'nan' / '' -> nan)."""
    return float("nan") if text in ("N/A", "nan", "") else float(text)


def hit_metrics(items, KS, limit=None):
    """hit@k for the model and for the retriever on the same requests (a request without the reference code is a miss), MRR.
    limit: the most options the model read (it was cut to that); its hit@k above the limit is N/A (nan)."""
    n = len(items)
    nan = float("nan")
    ranks = [model_rank(r, p) for r, p in items]
    out = {"n": n}
    for k in KS:
        out[f"model_hit@{k}"] = nan if (limit and k > limit) else sum(x is not None and x <= k for x in ranks) / n if n else nan
        out[f"retriever_hit@{k}"] = sum(r["retriever_rank"] is not None and r["retriever_rank"] <= k for r, _ in items) / n if n else nan
    out["model_mrr"] = sum(1 / x for x in ranks if x) / n if n else nan
    out["retriever_mrr"] = sum(1 / r["retriever_rank"] for r, _ in items if r["retriever_rank"]) / n if n else nan
    out["in_list"] = sum(r["answerable"] for r, _ in items) / n if n else nan
    out["tied_top"] = sum(n_tied_top(p["probabilities"]) > 1 for _, p in items)
    return out


def separator(header):
    """The |---| row for a markdown header row (escaped pipes inside a cell do not count as columns)."""
    return "|---" * (header.replace("\\|", "").count("|") - 1) + "|"


def clef_order_check(reqs, done):
    """Clef sorts options by key, so its original and shuf1 inputs are identical and their probabilities should match.
    Returns (pairs compared, pairs whose probabilities differ by more than 1e-6 for some code)."""
    pairs = differ = 0
    for i, p in done.items():
        twin = done.get(i.rsplit("|", 1)[0] + "|shuf1") if reqs[i]["order"] == "original" else None
        if twin is None:
            continue
        pairs += 1
        differ += any(abs(v - twin["probabilities"][k]) > 1e-6 for k, v in p["probabilities"].items())
    return pairs, differ


def cmd_report(args):
    out = Path(args.run_dir).resolve()
    reqs = {r["request_id"]: r for r in map(json.loads, open(out / "requests.jsonl", encoding="utf8"))}
    if not reqs:
        sys.exit(f"STOPPED: {out / 'requests.jsonl'} is empty; build it again into a new --run-dir")
    if any("n_options" not in r for r in reqs.values()):
        sys.exit(f"STOPPED: {out} was built by the earlier top-k version (5/10/20 options per request); this report reads "
                 "runs where every request holds the whole ranking. Its exports in option_probs/ are still valid.")
    requests_sha = hashlib.sha256((out / "requests.jsonl").read_bytes()).hexdigest()
    preds, selected = {}, {}
    suffix = "_smoke" if args.smoke else ""
    chosen = args.sources                                    # None = all sources
    used = [s for s in SOURCES if not chosen or s in chosen]
    orders = [o for o in ORDERS if not args.orders or o in args.orders]   # --orders: None = both
    bad_orders = sorted(set(args.orders or ()) - set(ORDERS))
    if bad_orders:
        sys.exit(f"STOPPED: unknown order(s) {bad_orders}; choose from {' '.join(ORDERS)}")
    if chosen:
        bad = sorted(set(chosen) - set(SOURCES))
        if bad:
            sys.exit(f"STOPPED: unknown source(s) {bad}; choose from {' '.join(SOURCES)}")
    for model in NAMES:
        path = out / f"predictions_{model}{suffix}.jsonl"
        if path.exists():
            meta = path.with_name(path.name + ".meta.json")
            recorded = json.loads(meta.read_text()).get("requests_sha256") if meta.exists() else None
            if recorded != requests_sha:
                print(f"WARNING: skipping {path.name}: it was not made from this requests.jsonl"
                      + ("" if meta.exists() else f" ({meta.name} is missing)"))
                continue
            preds[model] = {p["request_id"]: p for p in lh_core.read_jsonl_readonly(path)[0] if p.get("status") == "ok"}
            # a smoke run covers only the requests its --stride selected; score each model against its own selection
            selected[model] = {r["request_id"] for r in select_requests(list(reqs.values()), json.loads(meta.read_text()).get("stride", 1), chosen, args.orders)}
    if not preds:
        sys.exit(f"no {'smoke-test ' if args.smoke else ''}predictions found in {out}"
                 + ("" if args.smoke else " (for the smoke test, add --smoke)"))
    # each model reads at most its own number of options (lh_core max_options): a longer list is cut to the retriever's
    # first `limit` codes, the question the worker gave it (rebuilt here and checked against the worker's record)
    longest_all = max(r["n_options"] for r in reqs.values())
    limits = {m: lh_core.MODELS_INFO[m]["max_options"] for m in preds}
    capped = {m: limits[m] for m in preds if limits[m] < longest_all}
    rankings = retriever_rankings(reqs.values()) if capped else {}
    views = {m: {i: model_view(reqs[i], capped[m], rankings) for i in selected[m]} for m in capped}
    for m in capped:
        for i, p in preds[m].items():
            if i in views[m] and p.get("shown_codes", views[m][i]["codes"]) != views[m][i]["codes"]:
                sys.exit(f"STOPPED: {i}: the options {m} was given differ from the ones rebuilt now; report it as a bug")
    R = lambda m, i: views[m][i] if m in views else reqs[i]   # noqa: E731  the request as model m read it
    tops = {r.get("top") for r in reqs.values()}
    KS = cutoffs(max(tops) if None not in tops else None, max(r["n_options"] for r in reqs.values()))
    if args.ks:   # --ks: the user's own cutoffs, up to the longest list (a larger k would repeat the last column)
        longest = max(r["n_options"] for r in reqs.values())
        dropped = [k for k in args.ks if k > longest]
        if dropped:
            print(f"WARNING: --ks {dropped} dropped: the lists hold at most {longest} options, so hit@k there equals hit@{longest}")
        KS = [k for k in args.ks if k <= longest]
        if not KS:
            sys.exit(f"STOPPED: every --ks value is above {longest}, the longest list")
    hit_cols = [f"model_hit@{k}" for k in KS] + ["model_mrr"] + [f"retriever_hit@{k}" for k in KS] + ["retriever_mrr"]
    rows = []
    for source in used:
        for order in orders:
            for model, done in preds.items():
                mine = [i for i, r in reqs.items() if r["source"] == source and r["order"] == order and i in selected[model]]
                items = [(R(model, i), done[i]) for i in mine if i in done]
                h, c = hit_metrics(items, KS, capped.get(model)), cell_metrics(items)
                rows.append({"source": source, "order": order, "model": NAMES[model], "n": h["n"], "n_expected": len(mine),
                             "model_max_options": limits[model],
                             "median_options": statistics.median(R(model, i)["n_options"] for i in mine) if mine else float("nan"),
                             "in_list": h["in_list"], **{k: h[k] for k in hit_cols},
                             "acc_when_in_list": c["acc"], "brier_when_in_list": c["brier"], "ece_when_in_list": c["ece"],
                             "tied_top": h["tied_top"]})
    summary = []   # pooled over sources: a smoke run has only a few requests per source
    for model, done in preds.items():
        for order in orders:
            items = [(R(model, i), done[i]) for i in sorted(selected[model]) if i in done and reqs[i]["order"] == order]
            summary.append((NAMES[model], order, hit_metrics(items, KS, capped.get(model)), sum(reqs[i]["order"] == order for i in selected[model])))
    head = f"{'model':<17} {'order':<9} {'n ok':>11} " + " ".join(f"{'hit@' + str(k):>6}" for k in KS) + f" {'MRR':>6}  | retriever " \
           + " ".join(f"{'@' + str(k):>5}" for k in KS) + f" {'MRR':>6} | tied"
    clef_on = "CLEF" in preds and set(orders) >= {"original", "shuf1"}   # needs both orders (not with --orders original)
    if clef_on:
        pairs, differ = clef_order_check(reqs, {i: p for i, p in preds["CLEF"].items() if i in selected["CLEF"]})
        clef_line = (f"Clef order check: {pairs} original/shuf1 pairs compared, {differ} with different probabilities"
                     + (" (expected 0: Clef sorts options by code; investigate)" if differ else " (as expected)")
                     + ("" if pairs else (" (no pairs: the smoke sample held no matching requests)" if args.smoke
                                          else " (no pairs: Clef has no result yet for both orders of an entity)")))
        print(clef_line)
    counts = []
    for source in SOURCES:
        mine = [r for r in reqs.values() if r["source"] == source]
        ents = {r["entity_id"] for r in mine}
        ents_in = {r["entity_id"] for r in mine if r["answerable"]}
        counts.append({"source": source, "entities": len(ents), "requests": len(mine),
                       "per_order": {o: sum(r["order"] == o for r in mine) for o in ORDERS},
                       "options_median": statistics.median(r["n_options"] for r in mine) if mine else 0,
                       "in_list": len(ents_in), "not_in_list": len(ents) - len(ents_in),
                       "results": {m: (sum(i in done for i in selected[m] if reqs[i]["source"] == source),
                                       sum(reqs[i]["source"] == source for i in selected[m])) if source in used else None
                                   for m, done in preds.items()}})
    cell = lambda x: "-" if x is None else f"{x[0]}/{x[1]}"   # noqa: E731  '-' = source left out by --sources
    if args.orders:
        print(f"Option orders in this report (--orders): {' '.join(orders)}")
    if chosen:
        print(f"Sources in this report (--sources): {' '.join(used)}; the counts table lists all of them, '-' = left out")
    print("Requests per retrieval source (one request = one entity x one option order):")
    print(f"  {'source':<16} {'entities':>8} {'requests':>8} {'options':>7} {'ref in list':>11} {'not in list':>11}  "
          + "  ".join(f"{NAMES[m]}" for m in preds))
    for c in counts:
        print(f"  {c['source']:<16} {c['entities']:>8} {c['requests']:>8} {c['options_median']:>7g} {c['in_list']:>11} "
              f"{c['not_in_list']:>11}  " + "  ".join(cell(c['results'][m]) for m in preds))
    print(f"  {'total':<16} {len({r['entity_id'] for r in reqs.values()}):>8} {len(reqs):>8}")
    print(head)
    for name, order, h, n_exp in summary:
        print(f"{name:<17} {order:<9} {h['n']:>5}/{n_exp:<5} " + " ".join(f"{f3(h[f'model_hit@{k}']):>6}" for k in KS)
              + f" {f3(h['model_mrr']):>6}  |           " + " ".join(f"{f3(h[f'retriever_hit@{k}']):>5}" for k in KS)
              + f" {f3(h['retriever_mrr']):>6} | {h['tied_top']}")
    with open(out / f"ranking_results{suffix}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: ("N/A" if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()} for row in rows])
    if capped:
        print("Read fewer options (cut to the retriever's first N codes; hit@k above N is N/A): "
              + ", ".join(f"{NAMES[m]} {n}" for m, n in capped.items()))
    cut = json.loads((out / "build_meta.json").read_text()) if (out / "build_meta.json").exists() else {}
    text = "codes with descriptions" if any(r.get("option_text", "code") != "code" for r in reqs.values()) else "bare codes"
    origin = cut.get("ranking_origin") or {}
    if cut.get("synonyms"):
        text += f" + up to {cut['synonyms']} SNOMED synonyms ({cut.get('synonym_pick')})"
    hier = cut if cut.get("made_by") == "hier_build.py" else {}
    if hier:   # a hierarchical step: options are chapters, categories or codes chosen from a stage-1 run
        lists = f"a hierarchical {hier['level']}-level step"
        text = f"{hier['level']} options" + (f" + up to {cut['synonyms']} SNOMED synonyms ({cut.get('synonym_pick')})"
                                             if cut.get("synonyms") else "")
    else:
        lists = ("whole retrieval lists" if tops == {None}
                 else f"the retriever's top {'/'.join(map(str, sorted(t or 0 for t in tops)))}")
    if not cut.get("notes_sha256"):
        note_desc = "no notes"
    elif cut.get("note_mode") == "window":
        note_desc = f"note: {cut['note_window']} characters each side of the entity"
    elif cut.get("note_mode") == "full":
        note_desc = "note: the whole note" + (f" (cut to {cut['note_cap'] // 2} characters each side of the entity "
                                              f"when longer than {cut['note_cap']})" if cut.get("note_cap") else "")
    else:
        note_desc = f"note: its first {cut.get('max_note_chars')} characters"
    if hier:
        prev = hier.get("previous_step")
        prev = (prev["run"] + f" ({prev['level']}-level DM run)") if isinstance(prev, dict) else {
            None: "none (the first step)", "sum": "stage 1's summed probabilities", "none": "none (no chapter filter)"}[prev]
        intro = (f"**Hierarchical {hier['level']}-level step** (hier_build.py) on stage 1 `{hier['stage1_run']}` "
                 f"({hier['stage1_model']}). Options: " + {
                     "chapter": "the chapters of the codes in stage 1's list",
                     "category": "the categories (first 3 characters) of stage 1's listed codes within the chosen chapter(s)",
                     "code": ("the listed codes" if hier.get("expand") == "list" else "every index code")
                     + " of the chosen categor(ies)"}[hier["level"]]
                 + (f" (stage 1's list = its {hier['stage1_top']} most likely codes)" if hier.get("stage1_top") else "")
                 + f". Previous step: {prev}" + (f"; beam {hier['beam']}" if hier.get("beam") else "")
                 + f"; context: {hier.get('context')}. hit@k is at the {hier['level']} level over all entities: an entity "
                 "whose reference is not an option (an earlier step chose wrongly, or it was never listed) is a miss. "
                 "*Retriever* columns: stage 1's summed-probability order of the same options (the baseline). MRR: mean "
                 "of 1/rank (0 if absent). Acc, Brier and ECE use only requests whose options hold the reference.")
    generic = (("Each request gives the model every code in one source's ranking. " if tops == {None} else
                f"Each request gives the model the first {'/'.join(map(str, sorted(t or 0 for t in tops)))} codes of one "
                "source's ranking (a reference code ranked lower is not an option and counts as a miss). ")
               + "hit@k: the reference code is among the model's k most likely codes (ties go to the earlier position); "
               "requests whose list lacks the reference code count as misses. Retriever columns: the same measure for the "
               "source's own ranking on the same requests. MRR: mean of 1/rank (0 if absent). Acc, Brier and ECE use only "
               "requests whose list holds the reference code. Clef sorts options by code, so its input is the same in both "
               "orders.")
    title = (f"# Decision models: {lists} ({note_desc}, {text})" if hier
             else f"# Decision models re-ranking {lists} ({note_desc}, {text})")
    md = [title + (" - SMOKE TEST (a small sample; not results)" if args.smoke else ""), "",
          intro if hier else generic, "",
          *([clef_line, ""] if clef_on else []),
          *([f"**Stage 2:** the lists are stage-1 {NAMES.get(origin['stage1_model'], origin['stage1_model'])}'s order "
             f"(from `{origin['stage1_run']}`) for {', '.join(origin['sources_reordered'])}, so the *Retriever* columns "
             f"of these sources are stage 1's hit@k, the baseline to beat. Other sources keep the retriever's order.", ""]
            if origin else []),
          *([f"**Lists cut to {cut['max_options_read']} codes:** {cut['lists_cut_to_max']} {'requests' if hier else 'source lists'} held more (up to "
             f"{cut['longest_list_in_src']}); only their first {cut['max_options_read']} codes are options, so a reference "
             "code ranked lower is a miss for the models and the retriever alike.", ""] if cut.get("lists_cut_to_max") else []),
          *([f"**{NAMES[m]} reads at most {n} options.** From each longer list it gets the retriever's first {n} codes "
             f"(the same question a --top {n} build gives), so a reference code ranked below {n} is a miss for it, its hit@k "
             f"above {n} is N/A, and its MRR and Acc are over those {n} codes." for m, n in capped.items()]),
          *([""] if capped else []),
          *([f"**Option order: only {', '.join(orders)}** (chosen with --orders): the results tables hold only this order; the requests-per-source table still counts the "
             "requests of every order the folder was built with.", ""]
            if args.orders else []),
          *([f"**Sources: only {', '.join(used)}** (chosen with --sources). The summary pools these sources only; the "
             "counts table lists every source, with '-' for those left out.", ""] if chosen else []),
          "## Requests per retrieval source", "",
          "One request = one entity x one option order. 'Ref in list': entities whose reference code is among the options "
          "(the others are misses for every model). Model columns: requests with a result / requests selected.", "",
          "| Source | Entities | Requests | Per order | Options (median) | Ref in list | Not in list | "
          + " | ".join(NAMES[m] for m in preds) + " |",
          "|---|---|---|---|---|---|---|" + "---|" * len(preds),
          *[f"| {c['source']} | {c['entities']} | {c['requests']} | " + " / ".join(f"{o} {c['per_order'][o]}" for o in ORDERS)
            + f" | {c['options_median']:g} | {c['in_list']} | {c['not_in_list']} | "
            + " | ".join(cell(c['results'][m]) for m in preds) + " |" for c in counts],
          f"| **total** | {len({r['entity_id'] for r in reqs.values()})} | {len(reqs)} | | | | | " + " | ".join("" for _ in preds) + " |", "",
          "## Summary (" + ("all sources pooled" if not chosen else "the chosen sources pooled") + ")", "",
          "| Model | Order | n ok | " + " | ".join(f"hit@{k}" for k in KS) + " | MRR | " + " | ".join(f"retriever @{k}" for k in KS) + " | retriever MRR | Tied top |"]
    md.append(separator(md[-1]))
    md += [f"| {name} | {order} | {h['n']}/{n_exp} | " + " | ".join(f3(h[f'model_hit@{k}']) for k in KS) + f" | {f3(h['model_mrr'])} | "
           + " | ".join(f3(h[f'retriever_hit@{k}']) for k in KS) + f" | {f3(h['retriever_mrr'])} | {h['tied_top']} |"
           for name, order, h, n_exp in summary] + [""]
    for order in orders:
        md += [f"## Option order: {order}", "",
               "| Source | Model | n | Options (median) | In list | " + " | ".join(f"hit@{k}" for k in KS) + " | MRR | "
               + " | ".join(f"retr @{k}" for k in KS) + " | retr MRR | Acc \\| in list | Brier | ECE |"]
        md.append(separator(md[-1]))
        for r in (x for x in rows if x["order"] == order):
            flag = "" if r["n"] == r["n_expected"] else f" INCOMPLETE {r['n']}/{r['n_expected']}"
            md.append(f"| {r['source']} | {r['model']}{flag} | {r['n']} | {r['median_options']:g} | {f3(r['in_list'])} | "
                      + " | ".join(f3(r[f'model_hit@{k}']) for k in KS) + f" | {f3(r['model_mrr'])} | "
                      + " | ".join(f3(r[f'retriever_hit@{k}']) for k in KS) + f" | {f3(r['retriever_mrr'])} | "
                      f"{f3(r['acc_when_in_list'])} | {f3(r['brier_when_in_list'])} | {f3(r['ece_when_in_list'])} |")
        md.append("")
    (out / f"ranking_tables{suffix}.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print(f"wrote {out/f'ranking_results{suffix}.csv'} and {out/f'ranking_tables{suffix}.md'}")
    write_comparison(out, suffix)


def write_comparison(out, suffix=""):
    """One table per run: for every source, the retriever's own ranking (baseline) and each model x order, with hit@1/5/10/20
    and MRR and the difference from the baseline. Read from ranking_results.csv, so it needs no predictions."""
    with open(out / f"ranking_results{suffix}.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit(f"STOPPED: {out / f'ranking_results{suffix}.csv'} is empty")
    KS = sorted(int(c.split("@")[1]) for c in rows[0] if c.startswith("model_hit@"))   # the cutoffs the report used
    metrics = [f"hit@{k}" for k in KS] + ["mrr"]
    sources = [s for s in SOURCES if any(r["source"] == s for r in rows)]
    shown = [f"hit@{k}" for k in KS]
    md = ["# Model picks vs the retriever's own ranking (baseline)" + (" - SMOKE TEST (not results)" if suffix else ""), "",
          "top-k: share of entities whose reference code is among the picker's k highest-ranked codes. shuf1 = options "
          "shuffled (the model cannot use the retriever's order); original = retriever's order. MRR and the differences "
          "from the baseline are in ranking_comparison.csv.", "",
          "| Source | Picker | " + " | ".join(f"top-{k}" for k in KS) + " |"]
    md.append(separator(md[-1]))
    flat = []
    for source in sources:
        mine = [r for r in rows if r["source"] == source]
        base = mine[0]   # every model x order of a source covers the same entities, so the retriever values agree
        ref = {m: num(base[f"retriever_{m}"]) for m in metrics}
        md.append(f"| {source} | Retriever (baseline) | " + " | ".join(f3(ref[m]) for m in shown) + " |")
        flat.append({"source": source, "ranker": "Retriever (baseline)", "order": "-", "n": base["n_expected"],
                     **{m: f4(ref[m]) for m in metrics}, **{f"delta_{m}": "0" for m in metrics}})
        for order in ORDERS:
            for r in (x for x in mine if x["order"] == order):
                flag = "" if r["n"] == r["n_expected"] else f" (INCOMPLETE {r['n']}/{r['n_expected']})"
                md.append(f"| {source} | {r['model']} ({order}){flag} | "
                          + " | ".join(f3(num(r[f'model_{m}'])) for m in shown) + " |")
                flat.append({"source": source, "ranker": r["model"], "order": order, "n": r["n"],
                             **{m: f4(num(r[f'model_{m}'])) for m in metrics},
                             **{f"delta_{m}": f4(num(r[f'model_{m}']) - ref[m], sign=True) for m in metrics}})
    (out / f"ranking_comparison{suffix}.md").write_text("\n".join(md) + "\n", encoding="utf8")
    with open(out / f"ranking_comparison{suffix}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    print(f"wrote {out/f'ranking_comparison{suffix}.md'} and {out/f'ranking_comparison{suffix}.csv'}")


def cmd_compare(args):
    write_comparison(Path(args.run_dir).resolve(), "_smoke" if args.smoke else "")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--src", required=True); b.add_argument("--run-dir", required=True)
    b.add_argument("--descriptions", help="icd_snomed_index.jsonl: give every option its code's long description")
    b.add_argument("--top", type=int, metavar="K", help="give the model only the retriever's first K codes of each list "
                   "(default: the whole list)")
    b.add_argument("--notes", help="notes.jsonl (note_id, note_text): the context is the entity's clinical note (its first "
                   "--max-note-chars characters), then the entity text; default: the entity text only")
    b.add_argument("--synonyms", type=int, default=None, metavar="N",
                   help="with --descriptions: add up to N SNOMED terms from the same index to each option, as "
                        "'<description> (also: t1; t2)'")
    b.add_argument("--synonym-pick", default="fixed", choices=SYN_PICKS,
                   help="fixed: the same N terms for every entity (most general first); match: the N terms sharing the "
                        "most words with the entity text (default fixed)")
    b.add_argument("--max-note-chars", type=int, default=None,
                   help="with --notes: the note's first N characters (default 3000)")
    b.add_argument("--note-window", type=int, default=None, metavar="B",
                   help="with --notes: instead of the note's start, the note from B characters before the entity to B "
                        "after it (clipped where the note ends; not with --max-note-chars)")
    b.add_argument("--rules", help="cihi_rules.jsonl (cihi_rules.py): after the context, a block of the coding rules for "
                   "the codes among the retriever's first --rules-top of each list, each rule once with its codes")
    b.add_argument("--rules-top", type=int, default=20, metavar="K",
                   help="with --rules: the rules of the retriever's first K codes (default 20); the options are unchanged")
    b.add_argument("--rules-keep-dated", action="store_true",
                   help="with --rules: also show rules with an effective date (left out by default)")
    b.add_argument("--note-full", action="store_true",
                   help="with --notes: the whole note (not with --max-note-chars / --note-window)")
    b.add_argument("--note-cap", type=int, default=None, metavar="C",
                   help="with --note-full: a note longer than C characters is cut to C // 2 characters each side of "
                        "the mention (default: no cut)")
    b.add_argument("--prompt", default="default", choices=("default", "stage2"),
                   help="stage2: the LLM picker's stage-2 sections in the context and its short question "
                        "(stage2_prompt.py; needs --notes)")
    b.add_argument("--standards", help="cihi_standards.jsonl (cihi_standards.py): after the context, the LLM picker's "
                   "CIHI standards block for the retriever's first --standards-top codes of each list (not with --rules)")
    b.add_argument("--standards-top", type=int, default=20, metavar="K",
                   help="with --standards: the directions of the retriever's first K codes (default 20)")
    b.add_argument("--standards-max-chars", type=int, default=6000,
                   help="with --standards: the block's character limit (default 6000, as the LLM picker)")
    b.add_argument("--standards-levels", default=",".join(cihi_block.LEVEL_ORDER),
                   help="with --standards: hierarchy levels kept (default all: code,subcategory,category,block,chapter)")
    r = sub.add_parser("report"); r.add_argument("--run-dir", required=True)
    r.add_argument("--smoke", action="store_true", help="report the smoke-test predictions (written as *_smoke.csv/.md)")
    r.add_argument("--sources", type=parse_sources, default=None, metavar="'A B'",
                   help="report only these retrieval sources (space- or comma-separated; default: all)")
    r.add_argument("--orders", type=parse_sources, default=None, metavar="'original'",
                   help="report only these option orders (original, shuf1; default: both)")
    r.add_argument("--ks", type=parse_ks, default=None, metavar="'1,3,5,10'",
                   help="hit@k cutoffs to report (comma- or space-separated; default: 1,3,5,10,20,50,... up to the list length)")
    c = sub.add_parser("compare", help="detailed model-vs-retriever table from an existing ranking_results.csv (no rerun)")
    c.add_argument("--run-dir", required=True); c.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    {"build": cmd_build, "report": cmd_report, "compare": cmd_compare}[args.cmd](args)
