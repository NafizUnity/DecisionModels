#!/usr/bin/env python3
"""Build the LLM picker's inputs from a finished decision-model (DM) run: the DM's reranking of each list, cut to K.

  python picker_build.py --dm-run RESULTS_DIR/real_whole_list_desc --out PICKER_RESULTS_DIR/my_picker \
      --llm-model /path/to/gemma-4-31b-it --dms "DREX MEDDECIDER31" --sources "rrf_csv+fsn rrf_fsn+syn" --ks "3,5,10,20"

For every source x DM it reads the DM's probabilities for the codes that DM read (its first max_options codes of the
retriever's list), sorts them high to low (ties: the earlier code in the shown order, as in the DM report), and writes:
  --format native (default): the picker's own input, as the RAG pipeline gives it
        native/<source>__<DM>.input.json     consolidated JSON: code_descriptions + one empty note per entity, whose
                                             rag_outputs hold the codes the DM read, in retriever order
        native/<source>__<DM>.reranked.json  entity_id -> the same codes in DM order (the picker shows the first K)
  --format requests: requests/<source>__<DM>.jsonl, one line per entity with its candidates already in DM order
  configs/<source>__<DM>__k<K>.yaml   one llm_picker.py config per K (paths in it are relative to the config file)
  truth.jsonl                         ids, codes and ranks only (no entity text), for picker_report.py
  build_meta.json                     the inputs (with sha256) and the settings

--candidates retriever: no DM; the LLM sees the retriever's own top K (the fused ranking file's list, as kept in the DM
run's requests.jsonl), in retriever order, as the original RAG picker does (no reranked JSON). Its rows are named
RETRIEVER, and the report's dm_* columns then describe the retriever. Use it to reproduce the RAG picker's result.

A K above what a DM read (MedDecider-31B reads 10: K=20) is not built and reads N/A in the report. An entity the DM
has no result for is left out of that DM's inputs and counted. A list shorter than K goes to the LLM whole and is
counted. The entity text is the DM's own input (entity_text, with "(expanded: query_text)" when they differ); with
--entity-text mention it is entity_text alone, read from the DM's input file (the fused ranking file, sha256-checked),
as the RAG pipeline's picker gives it.

Clinical note (--note first --notes notes.jsonl): the LLM also sees the first --max-note-chars characters of the
entity's note, as the original picker does (the original prompt with its note section). Each entity's note_id, start
and end come from requests.jsonl (DM runs built with them), else from the DM's input file (the fused ranking file in
the DM build_meta.json, checked by sha256). notes.jsonl lines hold note_id and note_text. It stops if an entity has no
note_id or its note is missing. It counts mentions that lie past the cut (the LLM does not see them in the note) and
mentions whose note text at start:end does not match the entity text.

Note window (--note window --note-window B --notes notes.jsonl): the LLM sees the note from B characters before the
mention to B characters after it, cut by the same function as the DM's --note-window build (decision_eval.note_window:
cuts moved to whitespace, shown as "..."), in the original prompt's note section. Each entity carries its own excerpt
(note_excerpt) and keeps its real note_id; the configs' max_note_chars is set to the longest excerpt, so the picker's
note cut never shortens one. When the DM run was built with the same --note-window and notes file, every excerpt is
checked against the DM's own context (it stops on any difference); otherwise the build says that no check was possible.
Full note (--note full --notes notes.jsonl [--note-cap C]): each entity's excerpt is its whole note; with --note-cap,
a note longer than C characters is cut to C // 2 characters each side of the mention (decision_eval.note_full, the
same function as the DM's --note-full build). Carried like a window's excerpt (note_excerpt; never cut again).
--prompt stage2 (needs the note and DM candidates): stage2_prompt.py's prompt, shared with Drex's stage-2 build.
Descriptions come from the index file named in the DM build_meta.json. When that file has changed since the DM build
(sha256 differs), the build goes on only if every code the DM showed has the same description in it now (checked against
the option texts in requests.jsonl; DM runs with descriptions alone, not synonyms); it records both sha256 values.
Output folders hold entity text and notes: keep them on the server, like the DM run folders. Standard library only.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402
from cihi_block import BLOCK_VERSION  # noqa: E402
from decision_eval import (ORDERS, SOURCES, load_descriptions, load_notes, note_full, note_window, parse_ks,  # noqa: E402
                           squash, window_context)
from run_decision_model import model_view, parse_sources, rank_options, retriever_rankings  # noqa: E402

DM_NAMES = tuple(lh_core.MODELS_INFO)
RETRIEVER = "RETRIEVER"   # --candidates retriever: the row name in place of a DM
# none: no clinical note; first: the note's first --max-note-chars characters; window: --note-window characters each
# side of the mention (as the DM's --note-window build)
NOTE_MODES = ("none", "first", "window", "full")
DEFAULT_NOTE_CHARS = 4000


def window_parity(reqs, keep, links, notes, b, state):
    """Requests of the kept entities whose context is not the DM's note-window context rebuilt now (a rules block after
    it is allowed). Returns (requests checked, ids that differ)."""
    checked, bad = 0, []
    for r in reqs:
        e = r["entity_id"]
        if e not in keep:
            continue
        nid, start, end = links[e]
        want = window_context(notes[nid], start, end, b, state[e])
        got = r["record"]["state"]
        checked += 1
        if got != want and not got.startswith(want + "\n\n"):
            bad.append(r["request_id"])
    return checked, bad


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dm_input(build, why):
    """The DM's input file (the fused ranking JSON in the DM build_meta.json), sha256-checked against the DM build."""
    src = Path(build.get("src") or "")
    if not src.is_file():
        sys.exit(f"STOPPED: {why}: the DM's input file {src} is not found")
    if sha256(src) != build.get("src_sha256"):
        sys.exit(f"STOPPED: the DM's input file {src} has changed since the DM build (sha256 differs)")
    return src, json.load(open(src, encoding="utf8"))


def mention_texts(build):
    """entity_id -> entity_text as written in the DM's input file (the mention, without the query_text expansion)."""
    src, data = dm_input(build, "--entity-text mention reads the mentions")
    lacking = [str(d.get("entity_id")) for d in data if not isinstance(d.get("entity_text"), str)]
    if lacking:
        sys.exit(f"STOPPED: {len(lacking)} entities in {src} have no entity_text (first: {lacking[:5]})")
    return {str(d["entity_id"]): d["entity_text"] for d in data}


def note_links(reqs, build):
    """entity_id -> (note_id, start, end), and where it came from: requests.jsonl when the DM build kept the note link,
    else the DM's input file (sha256-checked against the DM build)."""
    if all("note_id" in r for r in reqs):
        return {r["entity_id"]: (r["note_id"], r["start"], r["end"]) for r in reqs}, "requests.jsonl"
    src, data = dm_input(build, "requests.jsonl has no note_id")
    lacking = [str(d.get("entity_id")) for d in data if not all(k in d for k in ("note_id", "start", "end"))]
    if lacking:
        sys.exit(f"STOPPED: {len(lacking)} entities in {src} have no note_id/start/end (first: {lacking[:5]})")
    return {str(d["entity_id"]): (str(d["note_id"]), d["start"], d["end"]) for d in data}, f"DM input file {src}"


def stem(source, dm):
    return f"{source}__{dm}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dm-run", required=True, help="the DM run folder (requests.jsonl, predictions_<DM>.jsonl)")
    ap.add_argument("--out", required=True, help="the picker folder to create (or reuse, when built with the same settings)")
    ap.add_argument("--llm-model", required=True, help="the LLM's folder (written into the configs)")
    ap.add_argument("--dms", type=parse_sources, default=None, metavar="'DREX MEDDECIDER31'",
                    help="the DMs whose reranking the LLM sees (needed with --candidates dm)")
    ap.add_argument("--candidates", default="dm", choices=("dm", "retriever"),
                    help="dm: each DM's top K in DM order (default); retriever: the retriever's top K in its own order")
    ap.add_argument("--sources", type=parse_sources, default=None, help="default: all sources")
    ap.add_argument("--ks", type=parse_ks, default=parse_ks("3,5,10,20"), metavar="'3,5,10,20'",
                    help="how many of the DM's top codes the LLM sees (default 3,5,10,20)")
    ap.add_argument("--order", default="original", choices=ORDERS,
                    help="which DM request to take the probabilities from (default original)")
    ap.add_argument("--format", default="native", choices=("native", "requests"))
    ap.add_argument("--note", default="none", choices=NOTE_MODES,
                    help="none: no clinical note (default); first: the note's first --max-note-chars characters; "
                         "window: --note-window characters each side of the mention; full: the whole note "
                         "(--note-cap: a longer note is cut around the mention)")
    ap.add_argument("--note-cap", type=int, default=None, metavar="C",
                    help="with --note full: a note longer than C characters is cut to C // 2 characters each side "
                         "of the mention (default: no cut)")
    ap.add_argument("--notes", default=None, help="notes.jsonl (note_id, note_text); needed with --note first/window")
    ap.add_argument("--note-window", type=int, default=None,
                    help="with --note window: characters before and after the mention (e.g. 500, as the DM's build)")
    ap.add_argument("--stop-tokens", default="generation_config", choices=("generation_config", "tokenizer_eos"),
                    help="generation_config: stop at the model's end tokens; tokenizer_eos: the original script's behaviour")
    ap.add_argument("--entity-text", default="expanded", choices=("expanded", "mention"),
                    help="expanded: the DM's input, entity_text (expanded: query_text) (default); mention: entity_text "
                         "only, as written in the fused ranking file")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--standards", default=None,
                    help="CIHI standards JSONL (cihi_standards.py): the directions covering the shown codes follow the "
                         "candidate list (llm_picker.py's standards block and rule 6)")
    ap.add_argument("--standards-levels", default="code,subcategory,category,block,chapter",
                    help="direction levels shown (default all five: a code inherits its category's, block's and "
                         "chapter's directions; most specific first under --standards-max-chars)")
    ap.add_argument("--standards-max-chars", type=int, default=6000,
                    help="the standards block's character budget (default 6000; most specific directions first)")
    ap.add_argument("--prompt", default="original", choices=("original", "v2", "cihi", "stage2"),
                    help="original: the colleague's prompt (default); v2: llm_picker.py's SYSTEM_PROMPT_V2 (needs --note "
                         "first/window and DM candidates); cihi: the original prompt with rules 2-3 opened for the CIHI "
                         "directions, for entities shown one (needs --standards and --note first/window); stage2: "
                         "stage2_prompt.py, shared with Drex's stage-2 build (needs the note and DM candidates)")
    ap.add_argument("--max-note-chars", type=int, default=None,
                    help=f"with --note first: the note's first N characters (default {DEFAULT_NOTE_CHARS}); not with --note window")
    ap.add_argument("--limit", type=int, default=None, help="only the first N entities (a smoke test)")
    args = ap.parse_args()

    dm_run, out = Path(args.dm_run).resolve(), Path(args.out).resolve()
    if args.candidates == "retriever":
        if args.dms:
            sys.exit("STOPPED: --candidates retriever uses no DM; leave out --dms")
        dms = [RETRIEVER]
    else:
        if not args.dms:
            sys.exit("STOPPED: --dms is needed (or --candidates retriever)")
        dms = [d.upper() for d in args.dms]
        bad = [d for d in dms if d not in DM_NAMES]
        if bad:
            sys.exit(f"STOPPED: unknown DM(s) {bad}; choose from {' '.join(DM_NAMES)}")
    sources = list(args.sources) if args.sources else list(SOURCES)
    bad = [s for s in sources if s not in SOURCES]
    if bad:
        sys.exit(f"STOPPED: unknown source(s) {bad}; choose from {' '.join(SOURCES)}")
    if args.limit is not None and args.limit < 1:
        sys.exit("STOPPED: --limit must be 1 or more")
    if not Path(args.llm_model).is_dir():
        sys.exit(f"STOPPED: --llm-model {args.llm_model} is not a folder")
    if (args.note != "none") != bool(args.notes):
        sys.exit("STOPPED: --note first/window needs --notes notes.jsonl, and --notes is only used with --note first/window")
    if args.notes and not Path(args.notes).is_file():
        sys.exit(f"STOPPED: --notes {args.notes} not found")
    if args.note == "window":
        if args.note_window is None or args.note_window < 1:
            sys.exit("STOPPED: --note window needs --note-window B (1 or more characters each side of the mention)")
        if args.max_note_chars is not None:
            sys.exit("STOPPED: --max-note-chars cuts the note's start (--note first); --note window does not cut, leave it out")
    elif args.note_window is not None:
        sys.exit("STOPPED: --note-window is only used with --note window")
    if args.note == "full" and args.max_note_chars is not None:
        sys.exit("STOPPED: --max-note-chars cuts the note's start (--note first); --note full does not, leave it out")
    if args.note_cap is not None and (args.note != "full" or args.note_cap < 2):
        sys.exit("STOPPED: --note-cap needs --note full and 2 or more characters")
    if args.note not in ("window", "full") and args.max_note_chars is None:
        args.max_note_chars = DEFAULT_NOTE_CHARS   # as before, so folders built before this keep matching
    if args.max_note_chars is not None and args.max_note_chars < 1:
        sys.exit("STOPPED: --max-note-chars must be 1 or more")
    if args.max_new_tokens < 1:
        sys.exit("STOPPED: --max-new-tokens must be 1 or more")
    std_levels = [x for x in args.standards_levels.replace(" ", ",").split(",") if x]
    if args.standards:
        if not Path(args.standards).is_file():
            sys.exit(f"STOPPED: --standards {args.standards} not found")
        bad = sorted(set(std_levels) - {"code", "subcategory", "category", "block", "chapter"})
        if bad or not std_levels:
            sys.exit(f"STOPPED: --standards-levels {args.standards_levels!r}: choose from code subcategory category block chapter")
        if args.standards_max_chars < 1:
            sys.exit("STOPPED: --standards-max-chars must be 1 or more")
    if args.prompt == "cihi" and (args.note == "none" or not args.standards):
        sys.exit("STOPPED: --prompt cihi needs --standards and the note (--note first/window)")
    if args.prompt == "stage2" and (args.note == "none" or args.candidates != "dm"):
        sys.exit("STOPPED: --prompt stage2 needs the note (--note first/window/full) and DM candidates")
    if args.prompt == "v2" and (args.note == "none" or args.candidates != "dm"):
        sys.exit("STOPPED: --prompt v2 needs the note (--note first/window) and DM candidates (it tells the LLM the "
                 "list is ranked by a coding model)")

    # ---- the DM run: requests, descriptions, predictions (each checked against its record) ----
    req_path = dm_run / "requests.jsonl"
    if not req_path.is_file():
        sys.exit(f"STOPPED: {req_path} not found (is --dm-run a DM run folder?)")
    build = json.loads((dm_run / "build_meta.json").read_text())
    if not build.get("descriptions"):
        sys.exit("STOPPED: that DM run was built without descriptions (bare codes); the picker needs code descriptions. "
                 "Use a DM run built with realdata_run.sh --desc")
    desc_path = Path(build["descriptions"])
    if not desc_path.is_file():
        sys.exit(f"STOPPED: {desc_path} (the descriptions of the DM build) is missing")
    desc = load_descriptions(desc_path)
    reqs = [json.loads(line) for line in open(req_path, encoding="utf8")]
    requests_sha = sha256(req_path)
    desc_sha_now, desc_check = sha256(desc_path), None
    if desc_sha_now != build["descriptions_sha256"]:
        # the index file was rewritten since the DM build: go on only if every option the DM showed has the same
        # description in it now (then the LLM sees exactly what the DM saw)
        if build.get("option_text") != "long_description":
            sys.exit(f"STOPPED: {desc_path} has changed since the DM build (sha256 differs), and the DM's options were "
                     f"'{build.get('option_text')}', not the descriptions alone, so they cannot be compared with it")
        shown_text = {}
        for r in reqs:
            for c, t in r["record"]["questions"][lh_core.QUESTION_ID]["criteria"].items():
                if shown_text.setdefault(c, t) != t:
                    sys.exit(f"STOPPED: code {c} has two different option texts in {req_path}; report it as a bug")
        changed = sorted(c for c, t in shown_text.items() if desc.get(c) != t)
        if changed:
            sys.exit(f"STOPPED: {desc_path} has changed since the DM build (sha256 differs) and {len(changed)} of "
                     f"{len(shown_text)} codes the DM showed have another description now or none (first: {changed[:10]}). "
                     "Restore the file the DM run was built with, or rebuild the DM run")
        desc_check = (f"{desc_path.name} changed since the DM build (sha256 {build['descriptions_sha256'][:12]} -> "
                      f"{desc_sha_now[:12]}); all {len(shown_text)} descriptions the DM showed are identical in it")
    preds, pred_sha = {}, {}
    for dm in (d for d in dms if d != RETRIEVER):
        path = dm_run / f"predictions_{dm}.jsonl"
        meta = path.with_name(path.name + ".meta.json")
        if not path.is_file() or not meta.is_file():
            sys.exit(f"STOPPED: {path.name} (or its .meta.json) not found in {dm_run}: run that DM first")
        info = json.loads(meta.read_text())
        if info.get("requests_sha256") != requests_sha:
            sys.exit(f"STOPPED: {path.name} was not made from this requests.jsonl")
        if info.get("stride", 1) != 1:
            sys.exit(f"STOPPED: {path.name} is a smoke-test sample (stride {info['stride']})")
        preds[dm] = {p["request_id"]: p for p in lh_core.read_jsonl_readonly(path)[0] if p.get("status") == "ok"}
        pred_sha[dm] = sha256(path)

    entity_order = list(dict.fromkeys(r["entity_id"] for r in reqs))
    if args.limit:
        entity_order = entity_order[:args.limit]
    keep = set(entity_order)
    longest = max(r["n_options"] for r in reqs)
    rankings = retriever_rankings(reqs)

    # ---- the clinical notes (--note first): entity -> note_id/start/end -> note text ----
    links, notes, link_from = {}, {}, None
    if args.note != "none":
        links, link_from = note_links(reqs, build)
        notes = load_notes(args.notes)
        unlinked = sorted(e for e in keep if e not in links)
        if unlinked:
            sys.exit(f"STOPPED: {len(unlinked)} entities have no note link (first: {unlinked[:5]})")
        missing = sorted({links[e][0] for e in keep} - set(notes))
        if missing:
            sys.exit(f"STOPPED: {len(missing)} note_id(s) of these entities are not in {args.notes} (first: {missing[:5]})")

    # ---- the entity text the LLM sees: the DM's input (default) or the mention alone ----
    # a DM run built with --notes has the note in its context; its entity text alone is entity_state
    state = {r["entity_id"]: r.get("entity_state", r["record"]["state"]) for r in reqs if r["entity_id"] in keep}
    if args.entity_text == "mention":
        mentions = mention_texts(build)
        absent = sorted(e for e in keep if e not in mentions)
        if absent:
            sys.exit(f"STOPPED: {len(absent)} entities are not in the DM's input file (first: {absent[:5]})")
        # the DM's input starts with the mention; anything else means the file does not belong to this DM run
        odd = sorted(e for e in keep if not squash(state[e]).startswith(squash(mentions[e]) or "\0"))
        if odd:
            sys.exit(f"STOPPED: {len(odd)} mentions in the DM's input file do not start the DM's entity text "
                     f"(first: {odd[:5]}); report it as a bug")
        shown_text = {e: mentions[e] for e in keep}
    else:
        shown_text = state
    n_expanded = sum(shown_text[e] != state[e] for e in keep) if args.entity_text == "mention" else 0

    # ---- --note window: each entity's own excerpt, and a check against the DM's context when it saw the same window ----
    excerpts, parity = {}, None
    if args.note in ("window", "full"):
        for e in keep:
            nid, start, end = links[e]
            note = notes[nid]
            if not (isinstance(start, int) and isinstance(end, int) and 0 <= start <= end <= len(note)):
                sys.exit(f"STOPPED: {e}: start/end ({start}, {end}) do not lie inside its note ({len(note)} characters)")
            if args.note == "window":
                excerpts[e] = note_window(note, start, end, args.note_window)
            else:   # (excerpt, cut to a window, cut to a window): the same shape as note_window's
                text, cut = note_full(note, start, end, args.note_cap)
                excerpts[e] = (text, cut, cut)
        if not all(x[0].strip(". ") for x in excerpts.values()):
            sys.exit("STOPPED: an entity's note excerpt is empty; check the notes file and the note links")
        # the window is centred on start:end, so a wrong notes file centres it on other text (the DM build's rule)
        off = sorted(e for e in keep if not squash(state[e]).startswith(
            squash(notes[links[e][0]][links[e][1]:links[e][2]]) or "\0"))
        if len(off) > 0.05 * len(keep):
            sys.exit(f"STOPPED: {len(off)} of {len(keep)} mentions are not at start:end of their note in {args.notes} "
                     f"(first: {off[:5]}); is it the notes file of this DM run?")
        same_notes = build.get("notes_sha256") == sha256(args.notes)
        if args.note == "full":
            parity = ("not checked: --note full (compare with a DM stage-2 build made with --note-full: "
                      "stage2_check.py)")
        elif build.get("note_mode") == "window" and build.get("note_window") == args.note_window and same_notes:
            checked, bad = window_parity(reqs, keep, links, notes, args.note_window, state)
            if bad:
                sys.exit(f"STOPPED: {len(bad)} of {checked} DM requests hold another note window than the one rebuilt "
                         f"now (first: {bad[:5]}); report it as a bug")
            parity = f"checked: all {checked} DM requests of these entities hold this excerpt"
        elif build.get("note_mode") == "window":
            parity = (f"not checked: the DM run used a {build.get('note_window')}-character window"
                      + ("" if same_notes else " and another notes file"))
        else:
            parity = f"not checked: the DM run had note mode {build.get('note_mode') or 'none'} (no window to compare)"

    settings = {"dm_run": str(dm_run), "requests_sha256": requests_sha, "predictions_sha256": pred_sha,
                "descriptions": str(desc_path), "descriptions_sha256": build["descriptions_sha256"],
                "dms": dms, "sources": sources, "ks": args.ks, "order": args.order, "format": args.format,
                "note": args.note, "llm_model": str(Path(args.llm_model).resolve()), "stop_tokens": args.stop_tokens,
                "max_new_tokens": args.max_new_tokens, "max_note_chars": args.max_note_chars, "limit": args.limit}
    if args.candidates != "dm":   # added only when set, so folders built before this keep matching
        settings["candidates"] = args.candidates
    if args.entity_text != "expanded":   # likewise
        settings["entity_text"] = args.entity_text
    if args.prompt != "original":   # likewise
        settings["prompt"] = args.prompt
    if args.standards:   # likewise
        settings.update(standards=str(Path(args.standards).resolve()), standards_sha256=sha256(args.standards),
                        standards_levels=std_levels, standards_max_chars=args.standards_max_chars)
    if args.note != "none":   # added only with notes, so no-note folders built before this keep matching
        settings.update(notes=str(Path(args.notes).resolve()), notes_sha256=sha256(args.notes), note_link_from=link_from)
    if args.note == "window":   # likewise
        settings["note_window"] = args.note_window
    if args.note_cap is not None:   # likewise
        settings["note_cap"] = args.note_cap
    if args.standards:   # likewise: the block's format (cihi_block.py), which changes what the LLM is shown
        settings["standards_block_version"] = BLOCK_VERSION
    if desc_check:   # likewise: only when the index file changed after the DM build (its descriptions checked above)
        settings["descriptions_sha256_now"] = desc_sha_now
    meta_path = out / "build_meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("settings") == settings:
            print(f"build unchanged: {out} (reused)")
            return
        diff = sorted(k for k in settings if old.get("settings", {}).get(k) != settings[k])
        sys.exit(f"STOPPED: {out} was built with other settings ({', '.join(diff)}); use a new folder (--name)")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"STOPPED: {out} is not empty and has no build_meta.json; use a new folder")

    # ---- per source x DM: the DM's order of the codes it read ----
    counts, truth, files = [], [], {}
    for source in sources:
        for dm in dms:
            limit = lh_core.MODELS_INFO[dm]["max_options"] if dm != RETRIEVER else longest
            ks = [k for k in args.ks if k <= limit]
            na = [k for k in args.ks if k > limit]
            entities, skipped, short = [], 0, {k: 0 for k in ks}
            for r in reqs:
                if r["source"] != source or r["order"] != args.order or r["entity_id"] not in keep:
                    continue
                if dm == RETRIEVER:   # the retriever's whole list in its own order; the LLM sees its first K
                    retr_order = dm_order = list(rankings[(r["entity_id"], source)])
                    rank = {c: i for i, c in enumerate(dm_order, 1)}
                else:
                    p = preds[dm].get(r["request_id"])
                    if p is None:
                        skipped += 1
                        continue
                    v = model_view(r, limit, rankings) if r["n_options"] > limit else r   # the question the DM read
                    shown = list(v["record"]["questions"][lh_core.QUESTION_ID]["criteria"])
                    if p.get("shown_codes", v["codes"]) != v["codes"] or set(p["probabilities"]) != set(shown):
                        sys.exit(f"STOPPED: {r['request_id']}: the DM's codes differ from the ones rebuilt now; report it as a bug")
                    rank = rank_options(shown, p["probabilities"])
                    dm_order = sorted(shown, key=rank.get)
                    read = set(shown)
                    retr_order = [c for c in rankings[(r["entity_id"], source)] if c in read]   # retriever order of the same codes
                for k in ks:
                    short[k] += len(dm_order) < k
                gt = r["gt_code"]
                entities.append({"r": r, "dm_order": dm_order, "retr_order": retr_order})
                truth.append({"source": source, "dm": dm, "entity_id": r["entity_id"], "gt_code": gt,
                              "n_read": len(dm_order), "retriever_rank": r.get("retriever_rank"),
                              "dm_rank": rank.get(gt), "dm_top1": dm_order[0]})
            # the note of each entity: without --note an empty note of its own (note_id = entity_id), as before
            for e in entities:
                eid = e["r"]["entity_id"]
                nid, start, end = links[eid] if links else (eid, 0, 0)
                e.update(note_id=nid, start=start, end=end, note_text=notes.get(nid, ""), text=shown_text[eid],
                         excerpt=excerpts[eid][0] if excerpts else None)
            cnt = {"source": source, "dm": dm, "entities": len(entities), "skipped_no_dm_result": skipped,
                   "ks": ks, "ks_na": na, "short_lists": short}
            if args.entity_text == "mention":   # entities whose shown text lost an expansion
                cnt["expansion_dropped"] = sum(e["text"] != state[e["r"]["entity_id"]] for e in entities)
            if notes:
                cnt["notes"] = len({e["note_id"] for e in entities})
                if args.note == "first":   # the mention ends past the cut: the LLM does not see it in the note it is shown
                    cnt["mention_past_cut"] = sum(e["end"] > args.max_note_chars for e in entities)
                # note_text[start:end] is not the entity text (the DM's input starts with the entity text)
                cnt["span_mismatch"] = sum(not squash(e["text"]).startswith(
                    squash(e["note_text"][e["start"]:e["end"]]) or "\0") for e in entities)
            if args.note == "full" and entities:
                lens = sorted(len(e["excerpt"]) for e in entities)
                cnt["note_chars_min_median_max"] = [lens[0], lens[len(lens) // 2], lens[-1]]
                cnt["notes_cut_to_window"] = sum(excerpts[e["r"]["entity_id"]][1] for e in entities)
            if args.note == "window" and entities:
                lens = sorted(len(e["excerpt"]) for e in entities)
                cnt["window_chars_min_median_max"] = [lens[0], lens[len(lens) // 2], lens[-1]]
                cnt["windows_clipped_at_note_start"] = sum(excerpts[e["r"]["entity_id"]][1] for e in entities)
                cnt["windows_clipped_at_note_end"] = sum(excerpts[e["r"]["entity_id"]][2] for e in entities)
            for e in entities:   # window/full mode: the picker reads the excerpt alone, never the note again
                if e["excerpt"] is not None:
                    e["note_text"] = ""
            if args.standards and entities:   # what the LLM will be shown, per K (llm_picker's own block builder)
                from llm_picker import load_standards, standards_block   # noqa: E402 (yaml, tqdm: the LLM env)
                std_rows = load_standards(Path(args.standards), std_levels)
                cnt["standards"] = {}
                for k in ks:
                    blocks = [standards_block(e["dm_order"][:k], std_rows, args.standards_max_chars) for e in entities]
                    shown_n = sorted(b[1] for b in blocks)
                    cnt["standards"][str(k)] = {
                        "with_block": sum(n > 0 for n in shown_n), "directions_median": shown_n[len(shown_n) // 2],
                        "directions_max": shown_n[-1], "with_dropped": sum(b[2] > 0 for b in blocks),
                        "dropped_total": sum(b[2] for b in blocks),
                        "block_chars_median": sorted(len(b[0]) for b in blocks)[len(blocks) // 2]}
            counts.append(cnt)
            if not entities:
                continue
            pool = max(len(e["dm_order"]) for e in entities)
            name = stem(source, dm)
            if args.format == "native":
                by_note = {}
                for e in entities:   # one note per note_id holding its entities, as the picker's own input
                    by_note.setdefault(e["note_id"], {"note_id": e["note_id"], "note_text": e["note_text"],
                                                      "entities": []})["entities"].append({
                        "entity_id": e["r"]["entity_id"], "entity_text": e["text"],
                        "start": e["start"], "end": e["end"], "ground_truth_code": e["r"]["gt_code"],
                        "rag_outputs": {f"top_{pool}": {"candidate_codes": e["retr_order"]}},
                        **({"note_excerpt": e["excerpt"]} if e["excerpt"] is not None else {})})
                doc = {"code_descriptions": {c: desc[c] for e in entities for c in e["dm_order"]},
                       "patient_notes": list(by_note.values())}
                files[f"native/{name}.input.json"] = json.dumps(doc, ensure_ascii=False, indent=1)
                picker_paths = {"input": f"../native/{name}.input.json"}
                if dm != RETRIEVER:   # the retriever run is the original pipeline: no reranked JSON
                    files[f"native/{name}.reranked.json"] = json.dumps(
                        {e["r"]["entity_id"]: e["dm_order"] for e in entities}, ensure_ascii=False, indent=1)
                    picker_paths["reranked"] = f"../native/{name}.reranked.json"
            else:
                files[f"requests/{name}.jsonl"] = "".join(json.dumps({
                    "entity_id": e["r"]["entity_id"], "source": source, "dm": dm, "note_id": e["note_id"],
                    "start": e["start"], "end": e["end"], "entity_text": e["text"],
                    "note_text": e["note_text"], "ground_truth_code": e["r"]["gt_code"],
                    **({"note_excerpt": e["excerpt"]} if e["excerpt"] is not None else {}),
                    "candidates": [{"code": c, "description": desc[c]} for c in e["dm_order"]]},
                    ensure_ascii=False) + "\n" for e in entities)
                picker_paths = {"input": f"../requests/{name}.jsonl"}
            # window/full mode: the picker's note cut (max_note_chars) is the longest excerpt: it never shortens one
            note_cut = (args.max_note_chars if args.note not in ("window", "full")
                        else max(len(e["excerpt"]) for e in entities))
            for k in ks:
                cfg = {"picker": {"format": args.format, **picker_paths,
                                  **({"standards": settings["standards"]} if args.standards else {}),
                                  "output": f"../predictions/{name}__k{k}.jsonl",
                                  "run": f"k{k}", "model_key": "llm", "candidate_pool": pool},
                       "rag": {"runs": {f"k{k}": {"k": k, "max_note_chars": note_cut,
                                                   "use_note": args.note != "none",
                                                   **({"prompt": args.prompt} if args.prompt != "original" else {}),
                                                   **({"coding_standards": {"levels": std_levels,
                                                                            "max_chars": args.standards_max_chars}}
                                                      if args.standards else {}),
                                                   **({"note_window": args.note_window} if args.note == "window" else {})}},
                               "models": {"llm": {"backend": "transformers", "model_name": settings["llm_model"],
                                                  "device": "auto", "max_new_tokens": args.max_new_tokens,
                                                  "stop_tokens": args.stop_tokens}}}}
                files[f"configs/{name}__k{k}.yaml"] = json.dumps(cfg, indent=1)   # JSON is valid YAML

    if not truth:
        sys.exit("STOPPED: no entity has a DM result for these sources and DMs; nothing was written")
    out.mkdir(parents=True, exist_ok=True)
    for rel, text in files.items():
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        (out / rel).write_text(text + ("" if text.endswith("\n") else "\n"), encoding="utf8")
    (out / "predictions").mkdir(exist_ok=True)
    (out / "truth.jsonl").write_text("".join(json.dumps(t) + "\n" for t in truth), encoding="utf8")
    lh_core.write_json_atomic(meta_path, {"settings": settings, "counts": counts, "longest_dm_list": longest,
                                          **({"dm_window_parity": parity} if parity else {}),
                                          **({"descriptions_check": desc_check} if desc_check else {}),
                                          "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})

    print(f"built {out} ({args.format} format, note: {args.note}, " + (
        "candidates: the retriever's own top K, retriever order)" if args.candidates == "retriever"
        else f"DM order from the {args.order} requests)"))
    print("  entity text: " + ("the DM's input, entity_text (expanded: query_text) when they differ" if
          args.entity_text == "expanded" else f"the mention alone (entity_text); {n_expanded} of {len(keep)} entities "
          "lose an expansion") + f"; max_new_tokens {args.max_new_tokens}; prompt {args.prompt}"
          + (f"; CIHI standards {args.standards} ({','.join(std_levels)}; {args.standards_max_chars} chars)" if args.standards else ""))
    if desc_check:
        print(f"  NOTE: {desc_check}")
    print(f"  {'source':<16} {'DM':<13} {'entities':>8} {'no DM result':>12}  K built (N/A)       short lists (< K)")
    for c in counts:
        print(f"  {c['source']:<16} {c['dm']:<13} {c['entities']:>8} {c['skipped_no_dm_result']:>12}  "
              f"{','.join(map(str, c['ks'])) or '-':<10} {('(' + ','.join(map(str, c['ks_na'])) + ')') if c['ks_na'] else '':<8} "
              + " ".join(f"k{k}:{n}" for k, n in c["short_lists"].items()))
    if args.standards:
        print(f"  CIHI standards shown (levels {','.join(std_levels)}, up to {args.standards_max_chars} characters):")
        for c in counts:
            for k, v in c.get("standards", {}).items():
                print(f"  {c['source']:<16} {c['dm']:<13} k{k}: entities with a block {v['with_block']}/{c['entities']}; "
                      f"directions per entity median {v['directions_median']}, max {v['directions_max']}; block chars "
                      f"median {v['block_chars_median']}; entities with directions left out (over the limit) "
                      f"{v['with_dropped']} ({v['dropped_total']} directions)")
    if args.note == "first":
        print(f"  notes from {args.notes} (note link from {link_from}); the LLM sees each note's first "
              f"{args.max_note_chars} characters")
        for c in counts:
            print(f"  {c['source']:<16} {c['dm']:<13} {c.get('notes', 0):>5} notes  mention past the cut: "
                  f"{c.get('mention_past_cut', 0)}/{c['entities']}  span does not match the entity text: "
                  f"{c.get('span_mismatch', 0)}")
    elif args.note == "window":
        print(f"  notes from {args.notes} (note link from {link_from}); the LLM sees {args.note_window} characters "
              f"each side of the mention. DM window check: {parity}")
        for c in counts:
            if c["entities"]:
                print(f"  {c['source']:<16} {c['dm']:<13} {c.get('notes', 0):>5} notes  excerpt characters "
                      f"min/median/max {'/'.join(map(str, c['window_chars_min_median_max']))}  clipped at the note's "
                      f"start/end: {c['windows_clipped_at_note_start']}/{c['windows_clipped_at_note_end']}  span does "
                      f"not match the entity text: {c.get('span_mismatch', 0)}")
    elif args.note == "full":
        print(f"  notes from {args.notes} (note link from {link_from}); the LLM sees the whole note"
              + (f", cut to {args.note_cap // 2} characters each side of the mention when longer than {args.note_cap}"
                 if args.note_cap else "") + f". {parity}")
        for c in counts:
            if c["entities"]:
                print(f"  {c['source']:<16} {c['dm']:<13} {c.get('notes', 0):>5} notes  note characters "
                      f"min/median/max {'/'.join(map(str, c['note_chars_min_median_max']))}  cut to a window: "
                      f"{c['notes_cut_to_window']}  span does not match the entity text: {c.get('span_mismatch', 0)}")
    print(f"  {sum(1 for f in files if f.startswith('configs/'))} picker configs in {out / 'configs'}")


if __name__ == "__main__":
    main()
