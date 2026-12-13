#!/usr/bin/env bash
# realdata_run.sh: build the requests, smoke-test, run the decision models and write the report, in one command.
#
#   bash realdata_run.sh                       # whole lists, bare codes        -> RESULTS_DIR/real_whole_list
#   bash realdata_run.sh --desc                # whole lists + descriptions     -> RESULTS_DIR/real_whole_list_desc
#   bash realdata_run.sh --desc --top 20       # retriever's top 20 + desc.     -> RESULTS_DIR/real_top20_desc
#   bash realdata_run.sh --desc --top 20 --smoke-only --smoke-n 2 --name check   # quick check: about 2 requests per model
#   bash realdata_run.sh --desc --top 10 --sources "rrf_csv+fsn rrf_csv+fsn+syn"   # only these retrieval sources
#   bash realdata_run.sh --desc --note --name drex_desc_note3000   # context: the clinical note's first 3000 characters
#   --note: the context is the entity's clinical note (NOTES in realdata.conf; its first --max-note-chars characters,
#   default 3000), then "Diagnosis: <entity text>"; the question asks for the code "based on the clinical note as context".
#   bash realdata_run.sh --desc --note-window 500 --name drex_desc_notewin500   # context: the note around the entity
#   --note-window B (implies --note; not with --max-note-chars): the note from B characters before the entity to B after
#   it, clipped where the note begins or ends; cuts move to whitespace and show as "...". Default name ..._notewinB.
#   bash realdata_run.sh --desc --synonyms 3 --name drex_desc_syn3   # each option: description + up to 3 SNOMED terms
#   --synonyms N (needs --desc): "<description> (also: t1; t2; t3)" from the same INDEX; --synonym-pick fixed (default:
#   the same terms for every entity, most general first) or match (the terms sharing most words with the entity text).
#   Default name ..._synN (..._synNmatch). The build warns when lists may exceed a 16,000-token limit.
#   --data FILE (needs --name): use this ranking file instead of DATA in the config, e.g. a stage-2 file from
#   stage2_rankings.py (each list in a stage-1 DM run's order); then the report's Retriever columns are stage 1's.
#   --prebuilt (needs --name): the folder already holds requests made by hier_build.py (a chapter, category or code
#   step); no build, the rest (smoke test, runs, report) as usual. Not with --desc/--top/--note*/--synonyms/--data.
#   Each model reads at most its own number of options (MedDecider 10, BioDecision 24, the others 255): from a longer
#   list it gets the retriever's first N codes, and the report shows its hit@k above N as N/A.
#   --sources: the build still holds all 7 sources; only the chosen ones are run and reported. Rerun later without it
#   (same folder) to fill in the rest; finished requests are kept.
#   --ks "1,3,5,10,20,30,40": the report's hit@k cutoffs (default: 1,3,5,10,20,50,... up to K); --report-only reapplies them.
#   --orders original: only the retriever's order (default: original and shuf1); a later run without it adds shuf1.
#   options: --models "DREX CLEF"  --sources "A B"  --orders original  --ks "1,3,5"  --gpu 1  --name my_run (under RESULTS_DIR, or a full path)  --conf FILE  --no-smoke
#            --note  --max-note-chars N  --note-window B  --synonyms N  --synonym-pick fixed|match
#            --data FILE  --prebuilt  --rules FILE  --rules-top K  --standards FILE  --note-full  --note-cap C
#            --prompt default|stage2
#   --rules FILE (cihi_rules.py's jsonl): after the context, the coding rules of the codes among the retriever's first
#   --rules-top (default 20) codes of each list, each rule once; lists with no such code are built as without it.
#   --standards FILE (cihi_standards.py's jsonl; not with --rules): after the context, the LLM picker's CIHI standards
#   block (cihi_block.py: all five levels, most specific first, at most 6000 characters) for the retriever's first 20
#   codes of each list; lists with no direction are built as without it.
#   --note-full (implies --note; not with --max-note-chars / --note-window): the whole note; --note-cap C: a note longer
#   than C characters is cut to C/2 each side of the entity. Default name ..._notefull[capC].
#   --prompt stage2 (needs a note option): the LLM picker's stage-2 sections in the context (<note>, <coding_standards>
#   with --standards, <entity>) and its short question (stage2_prompt.py), for a stage-2 run with --data.
#            --foreground  --report-only  --smoke-only (stop after the smoke test)  --smoke-n N (smoke sample of at least N)
#
# Paths (data, index, models, RESULTS_DIR) come from realdata.conf (run realdata_setup.sh first). The build runs in this terminal; the model runs then
# continue in the background (nohup) and the script prints the `tail -f` command for its log. Rerunning the same
# command resumes: the build is reused when its inputs are unchanged, finished requests are skipped, and a model whose
# full run is complete is not smoke-tested again. It ends with "DONE: <run folder>" or "STOPPED: <reason>".
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGS=("$@")
CONF="$HERE/realdata.conf"; DESC=0; TOP=""; NAME=""; GPU_ARG=""; MODELS_ARG=""; SMOKE=1; FOREGROUND=0; REPORT_ONLY=0
SMOKE_ONLY=0; SMOKE_N=""; SOURCES_ARG=""; KS_ARG=""; ORDERS_ARG=""; NOTE=0; NOTE_CHARS=3000; NOTE_CHARS_SET=0; NOTE_WIN=""; SYN=""; SYN_PICK="fixed"; DATA_ARG=""; PREBUILT=0; RULES=""; RULES_TOP=""; STANDARDS=""; NOTE_FULL=0; NOTE_CAP=""; PROMPT="default"
while [ $# -gt 0 ]; do
    case "$1" in
        --desc) DESC=1; shift ;;
        --note) NOTE=1; shift ;;
        --max-note-chars) NOTE_CHARS="${2:?--max-note-chars needs a number}"; NOTE_CHARS_SET=1; shift 2 ;;
        --note-window) NOTE_WIN="${2:?--note-window needs a number of characters}"; NOTE=1; shift 2 ;;
        --prebuilt) PREBUILT=1; shift ;;
        --rules) RULES="${2:?--rules needs a cihi_rules.jsonl}"; shift 2 ;;
        --rules-top) RULES_TOP="${2:?--rules-top needs K}"; shift 2 ;;
        --standards) STANDARDS="${2:?--standards needs a cihi_standards.jsonl}"; shift 2 ;;
        --note-full) NOTE_FULL=1; NOTE=1; shift ;;
        --note-cap) NOTE_CAP="${2:?--note-cap needs a number of characters}"; shift 2 ;;
        --prompt) PROMPT="${2:?--prompt needs default or stage2}"; shift 2 ;;
        --data) DATA_ARG="${2:?--data needs a ranking file}"; shift 2 ;;
        --synonyms) SYN="${2:?--synonyms needs a number}"; shift 2 ;;
        --synonym-pick) SYN_PICK="${2:?--synonym-pick needs fixed or match}"; shift 2 ;;
        --top) TOP="${2:?--top needs K}"; shift 2 ;;
        --models) MODELS_ARG="${2:?--models needs a list}"; shift 2 ;;
        --sources) SOURCES_ARG="${2:?--sources needs a list}"; shift 2 ;;
        --orders) ORDERS_ARG="${2:?--orders needs original and/or shuf1}"; shift 2 ;;
        --ks) KS_ARG="${2:?--ks needs a list such as 1,3,5,10}"; shift 2 ;;
        --gpu) GPU_ARG="${2:?--gpu needs an index}"; shift 2 ;;
        --name) NAME="${2:?--name needs a folder}"; shift 2 ;;
        --conf) CONF="${2:?--conf needs a file}"; shift 2 ;;
        --no-smoke) SMOKE=0; shift ;;
        --foreground) FOREGROUND=1; shift ;;
        --report-only) REPORT_ONLY=1; shift ;;
        --smoke-only) SMOKE_ONLY=1; FOREGROUND=1; shift ;;
        --smoke-n) SMOKE_N="${2:?--smoke-n needs a number}"; shift 2 ;;
        -h|--help) sed -n '2,47p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (see --help)"; exit 2 ;;
    esac
done
stop() { echo "[$(date +%H:%M:%S)] STOPPED: $*"; exit 1; }
say()  { echo "[$(date +%H:%M:%S)] $*"; }
placeholder() { [[ -z "$1" || "$1" == /path/to/* ]]; }

[ -f "$CONF" ] || stop "$CONF not found: run bash realdata_setup.sh first (it creates it from realdata.conf.example)"
# shellcheck disable=SC1090
source "$CONF"
: "${BASE:?BASE is not set in $CONF}"; MODELS="${MODELS:-$BASE/models}"
GPU="${GPU_ARG:-${GPU:-0}}"; RUN_MODELS="${MODELS_ARG:-${RUN_MODELS:-ELEPHANT DREX CLEF BIODECISION MEDDECIDER27 MEDDECIDER31}}"; RUN_MODELS="${RUN_MODELS^^}"
SMOKE_STRIDE="${SMOKE_STRIDE:-100}"; DATA="${DATA:-}"; [ -n "$DATA_ARG" ] && DATA="$(cd "$(dirname "$DATA_ARG")" 2>/dev/null && pwd)/$(basename "$DATA_ARG")"; INDEX="${INDEX:-}"; NOTES="${NOTES:-}"
if [ -n "$TOP" ] && ! [[ "$TOP" =~ ^[0-9]+$ && "$TOP" -ge 2 ]]; then stop "--top must be a whole number of 2 or more"; fi
[[ "$NOTE_CHARS" =~ ^[0-9]+$ && "$NOTE_CHARS" -ge 1 ]] || stop "--max-note-chars must be a whole number of 1 or more"
if [ "$PREBUILT" = 1 ]; then
    [ -n "$NAME" ] || stop "--prebuilt needs --name (the folder hier_build.py wrote)"
    [ "$DESC$NOTE$TOP$SYN$DATA_ARG$NOTE_CHARS_SET" = "000" ] \
        || stop "--prebuilt takes no build options (--desc, --top, --note, --note-window, --max-note-chars, --synonyms, --data)"
fi
[ -z "$DATA_ARG" ] || [ -n "$NAME" ] || stop "--data needs --name (a folder of its own for runs on that file)"
if [ -n "$RULES" ]; then
    [ -f "$RULES" ] || stop "--rules: $RULES not found"
    RULES="$(cd "$(dirname "$RULES")" && pwd)/$(basename "$RULES")"
    [ "$PREBUILT" = 0 ] || stop "--prebuilt takes no build options (--rules)"
    [ -n "$NAME" ] || stop "--rules needs --name (a folder of its own)"
fi
if [ -n "$STANDARDS" ]; then
    [ -z "$RULES" ] || stop "give --rules or --standards, not both"
    [ -f "$STANDARDS" ] || stop "--standards: $STANDARDS not found"
    STANDARDS="$(cd "$(dirname "$STANDARDS")" && pwd)/$(basename "$STANDARDS")"
    [ "$PREBUILT" = 0 ] || stop "--prebuilt takes no build options (--standards)"
    [ -n "$NAME" ] || stop "--standards needs --name (a folder of its own)"
fi
if [ -n "$RULES_TOP" ]; then
    [ -n "$RULES" ] || stop "--rules-top needs --rules"
    [[ "$RULES_TOP" =~ ^[0-9]+$ && "$RULES_TOP" -ge 1 ]] || stop "--rules-top must be a whole number of 1 or more"
fi
if [ -n "$SYN" ]; then
    [[ "$SYN" =~ ^[0-9]+$ && "$SYN" -ge 1 ]] || stop "--synonyms must be a whole number of 1 or more"
    [ "$DESC" = 1 ] || stop "--synonyms needs --desc (the synonyms are added to the descriptions)"
fi
[[ "$SYN_PICK" =~ ^(fixed|match)$ ]] || stop "--synonym-pick must be fixed or match"
[ -n "$SYN" ] || [ "$SYN_PICK" = fixed ] || stop "--synonym-pick needs --synonyms N"
if [ -n "$NOTE_WIN" ]; then
    [[ "$NOTE_WIN" =~ ^[0-9]+$ && "$NOTE_WIN" -ge 1 ]] || stop "--note-window must be a whole number of 1 or more"
    [ "$NOTE_CHARS_SET" = 0 ] || stop "give --max-note-chars (the note's start) or --note-window (around the entity), not both"
fi
if [ "$NOTE_FULL" = 1 ]; then
    [ -z "$NOTE_WIN" ] && [ "$NOTE_CHARS_SET" = 0 ] || stop "give one of --max-note-chars, --note-window or --note-full"
fi
if [ -n "$NOTE_CAP" ]; then
    [ "$NOTE_FULL" = 1 ] || stop "--note-cap needs --note-full"
    [[ "$NOTE_CAP" =~ ^[0-9]+$ && "$NOTE_CAP" -ge 2 ]] || stop "--note-cap must be a whole number of 2 or more"
fi
[[ "$PROMPT" =~ ^(default|stage2)$ ]] || stop "--prompt must be default or stage2"
if [ "$PROMPT" = stage2 ]; then
    [ "$NOTE" = 1 ] || stop "--prompt stage2 needs a note option (--note-window B or --note-full)"
    [ -z "$RULES" ] || stop "--prompt stage2 is not used with --rules"
    [ "$PREBUILT" = 0 ] || stop "--prebuilt takes no build options (--prompt)"
fi
if [ -n "$SMOKE_N" ] && ! [[ "$SMOKE_N" =~ ^[0-9]+$ && "$SMOKE_N" -ge 1 ]]; then stop "--smoke-n must be a whole number of 1 or more"; fi
if [ "$SMOKE_ONLY" = 1 ] && { [ "$SMOKE" = 0 ] || [ "$REPORT_ONLY" = 1 ]; }; then stop "--smoke-only cannot be combined with --no-smoke or --report-only"; fi
for m in $RUN_MODELS; do
    [[ "$m" =~ ^(ELEPHANT|CLEF|DREX|BIODECISION|MEDDECIDER27|MEDDECIDER31|OSLER)$ ]] \
        || stop "unknown model $m (ELEPHANT, CLEF, DREX, BIODECISION, MEDDECIDER27, MEDDECIDER31, OSLER)"
done

# ---- the same clean shell as realdata_setup.sh, offline ---------------------------------------------------------------
if declare -F module >/dev/null 2>&1; then module purge >/dev/null 2>&1 || true; fi
unset PYTHONHOME PYTHONPATH
keep=""; IFS=: read -r -a _parts <<<"${LD_LIBRARY_PATH:-}"
for p in "${_parts[@]}"; do if [[ "$p" == *nvidia* || "$p" == *cuda* ]]; then keep="${keep:+$keep:}$p"; fi; done
export LD_LIBRARY_PATH="$keep" PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="$BASE/cache/triton" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;9.0}"
for c in "$BASE/miniforge3/bin/conda" "${CONDA_EXE:-}" "$(command -v conda 2>/dev/null || true)" "$HOME/miniforge3/bin/conda"; do
    if [ -n "$c" ] && [ -x "$c" ]; then export PATH="$(dirname "$c"):$PATH"; break; fi
done
command -v conda >/dev/null || stop "conda not found: run bash realdata_setup.sh"
PY="$(dirname "$(command -v conda)")/python"; [ -x "$PY" ] || PY=python3

# ---- run folder -------------------------------------------------------------------------------------------------------
RESULTS_DIR="${RESULTS_DIR:-$HERE/results}"
if [ -z "$NAME" ]; then
    NAME="real_$([ -n "$TOP" ] && echo "top$TOP" || echo whole_list)$([ "$DESC" = 1 ] && echo _desc || true)$([ -n "$SYN" ] && echo "_syn$SYN$([ "$SYN_PICK" = match ] && echo match || true)" || true)$([ "$NOTE" = 1 ] && { [ "$NOTE_FULL" = 1 ] && echo "_notefull${NOTE_CAP:+cap$NOTE_CAP}" || { [ -n "$NOTE_WIN" ] && echo "_notewin$NOTE_WIN" || echo "_note$NOTE_CHARS"; }; } || true)$([ "$PROMPT" = stage2 ] && echo _stage2 || true)$([ -n "$STANDARDS" ] && echo _cihi || true)"
fi
case "$NAME" in /*) RUN="$NAME" ;; *) RUN="$RESULTS_DIR/$NAME" ;; esac   # --name: a full path, or a name under RESULTS_DIR
cd "$HERE"

# ---- --sources: check the names, pass them on as one space-separated list -----------------------------------------------
SELECT_OPT=()
if [ -n "$SOURCES_ARG" ]; then
    SOURCES_ARG="$("$PY" - "$SOURCES_ARG" <<'PY'
import sys
sys.path.insert(0, ".")
from decision_eval import SOURCES
from run_decision_model import parse_sources
names = parse_sources(sys.argv[1]) or ()
bad = [n for n in names if n not in SOURCES]
if bad or not names:
    sys.exit(f"unknown source(s) {bad or sys.argv[1]!r}; choose from: {' '.join(SOURCES)}")
print(" ".join(names))
PY
    )" || stop "--sources: see the message above"
    SELECT_OPT=(--sources "$SOURCES_ARG")
fi
if [ -n "$ORDERS_ARG" ]; then   # --orders: added to the same option list, so every step gets it
    ORDERS_ARG="$("$PY" - "$ORDERS_ARG" <<'PY'
import sys
sys.path.insert(0, ".")
from decision_eval import ORDERS
from run_decision_model import parse_sources
names = parse_sources(sys.argv[1]) or ()
bad = [n for n in names if n not in ORDERS]
if bad or not names:
    sys.exit(f"unknown order(s) {bad or sys.argv[1]!r}; choose from: {' '.join(ORDERS)}")
print(" ".join(names))
PY
    )" || stop "--orders: see the message above"
    SELECT_OPT+=(--orders "$ORDERS_ARG")
fi
# ---- --ks: the report's hit@k cutoffs (only the report reads them; changing them needs no model run) ------------------
KS_OPT=()
if [ -n "$KS_ARG" ]; then
    KS_ARG="$("$PY" - "$KS_ARG" <<'PY'
import sys
sys.path.insert(0, ".")
from decision_eval import parse_ks
try:
    print(",".join(map(str, parse_ks(sys.argv[1]))))
except Exception as exc:
    sys.exit(str(exc))
PY
    )" || stop "--ks: see the message above"
    KS_OPT=(--ks "$KS_ARG")
fi

# ======================================================================================================================
# Stage 1 (this terminal): checks and build. Stage 2 (background): smoke test, full runs, report.
if [ "${REALDATA_STAGE:-1}" = 1 ]; then
    if [ "$PREBUILT" = 1 ] && [ "$REPORT_ONLY" = 0 ]; then say "Run folder $RUN | prebuilt requests (hier_build.py) | models $RUN_MODELS | sources ${SOURCES_ARG:-all} | orders ${ORDERS_ARG:-all} | GPU $GPU"
    else [ "$REPORT_ONLY" = 1 ] && say "Report only: $RUN | models $RUN_MODELS" || say "Run folder $RUN | options: $([ "$DESC" = 1 ] && echo "code + description" || echo "bare codes")$([ -n "$SYN" ] && echo " + up to $SYN synonyms ($SYN_PICK)" || true); $([ -n "$TOP" ] && echo "top $TOP" || echo "whole lists"); context: $([ "$NOTE" = 1 ] && { [ "$NOTE_FULL" = 1 ] && echo "whole note${NOTE_CAP:+ (cap $NOTE_CAP)} + entity" || { [ -n "$NOTE_WIN" ] && echo "note ($NOTE_WIN chars each side of the entity) + entity" || echo "note (first $NOTE_CHARS chars) + entity"; }; } || echo "entity text")$([ "$PROMPT" = stage2 ] && echo " (stage-2 prompt)" || true)$([ -n "$RULES" ] && echo " + coding rules (first ${RULES_TOP:-20} codes)" || true)$([ -n "$STANDARDS" ] && echo " + CIHI standards block (first 20 codes)" || true) | models $RUN_MODELS | sources ${SOURCES_ARG:-all} | orders ${ORDERS_ARG:-all} | GPU $GPU"; fi
    [ -d "$MODELS" ] || stop "models folder $MODELS not found: run bash realdata_setup.sh"
    if [ "$REPORT_ONLY" = 0 ] && [ "$PREBUILT" = 1 ]; then
        [ -f "$RUN/requests.jsonl" ] || stop "--prebuilt: $RUN has no requests.jsonl (make it with hier_build.py --out $RUN)"
        "$PY" -c "import json,sys; m=json.load(open(sys.argv[1])); sys.exit(0 if m.get('made_by')=='hier_build.py' else 1)" \
            "$RUN/build_meta.json" 2>/dev/null || stop "--prebuilt: $RUN/build_meta.json is not from hier_build.py"
        # a step can hold single-option requests; only Drex and Osler are known to take one option (MedDecider needs 2 or more)
        single="$("$PY" -c "import json,sys; print(sum(json.loads(l)['n_options'] < 2 for l in open(sys.argv[1])))" "$RUN/requests.jsonl")"
        if [ "$single" -gt 0 ]; then
            for m in $RUN_MODELS; do
                [[ "$m" =~ ^(DREX|OSLER)$ ]] || stop "--prebuilt: $single requests in $RUN have a single option, which $m may not take; use --models DREX or OSLER"
            done
        fi
        say "Build: using the prebuilt requests in $RUN (hier_build.py)"
    elif [ "$REPORT_ONLY" = 0 ]; then
        placeholder "$DATA" && stop "DATA is not set in $CONF"
        [ -f "$DATA" ] || stop "DATA $DATA not found"
        if [ "$DESC" = 1 ]; then placeholder "$INDEX" && stop "--desc needs INDEX in $CONF"; [ -f "$INDEX" ] || stop "INDEX $INDEX not found"; fi
        if [ "$NOTE" = 1 ]; then placeholder "$NOTES" && stop "--note needs NOTES in $CONF (notes.jsonl with note_id and note_text)"; [ -f "$NOTES" ] || stop "NOTES $NOTES not found"; fi
        if [ -f "$RUN/requests.jsonl" ]; then
            # reuse the build only if it was made from the same data, index, K and notes
            if ! verdict="$(DATA="$DATA" INDEX="$([ "$DESC" = 1 ] && echo "$INDEX" || true)" TOP="$TOP" \
                    NOTES_FILE="$([ "$NOTE" = 1 ] && echo "$NOTES" || true)" NOTE_CHARS="$NOTE_CHARS" NOTE_WIN="$NOTE_WIN" NOTE_FULL="$NOTE_FULL" NOTE_CAP="$NOTE_CAP" PROMPT="$PROMPT" SYN="$SYN" SYN_PICK="$SYN_PICK" RULES="$RULES" RULES_TOP="${RULES_TOP:-20}" STANDARDS="$STANDARDS" HERE="$HERE" "$PY" - "$RUN/build_meta.json" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
meta_path = Path(sys.argv[1])
if not meta_path.exists():
    print("no build_meta.json (built before it existed); reusing requests.jsonl as is"); sys.exit(0)
meta = json.loads(meta_path.read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
index, top = os.environ["INDEX"] or None, int(os.environ["TOP"]) if os.environ["TOP"] else None
problems = []
if meta.get("src_sha256") != sha(os.environ["DATA"]): problems.append("DATA differs from the file it was built from")
if (meta.get("descriptions_sha256") is None) != (index is None): problems.append("built " + ("without" if index else "with") + " descriptions")
elif index and meta.get("descriptions_sha256") != sha(index): problems.append("INDEX differs from the one it was built with")
if meta.get("top") != top: problems.append(f"built with top {meta.get('top')}, asked for top {top}")
notes = os.environ["NOTES_FILE"] or None
if (meta.get("notes_sha256") is None) != (notes is None): problems.append("built " + ("without" if notes else "with") + " the clinical note")
elif notes and meta.get("notes_sha256") != sha(notes): problems.append("NOTES differs from the one it was built with")
elif notes:
    # builds made before --note-window existed have no note_mode: they used the note's first max_note_chars characters
    mode = meta.get("note_mode") or "first"
    built = (mode, meta.get("note_window") if mode == "window" else meta.get("note_cap") if mode == "full" else meta.get("max_note_chars"))
    asked = (("full", int(os.environ["NOTE_CAP"]) if os.environ["NOTE_CAP"] else None) if os.environ["NOTE_FULL"] == "1"
             else ("window", int(os.environ["NOTE_WIN"])) if os.environ["NOTE_WIN"] else ("first", int(os.environ["NOTE_CHARS"])))
    say = lambda m, n: (f"{n} note characters each side of the entity" if m == "window" else  # noqa: E731
                        f"the whole note (cap {n})" if m == "full" else f"the first {n} note characters")
    if built != asked: problems.append(f"built with {say(*built)}, asked for {say(*asked)}")
want_syn = (int(os.environ["SYN"]), os.environ["SYN_PICK"]) if os.environ["SYN"] else (None, None)
have_syn = (meta.get("synonyms"), meta.get("synonym_pick"))
if have_syn != want_syn:
    problems.append(f"built with synonyms {have_syn[0] or 'none'}{' (' + have_syn[1] + ')' if have_syn[1] else ''}, asked for "
                    f"{want_syn[0] or 'none'}{' (' + want_syn[1] + ')' if want_syn[1] else ''}")
rules = os.environ["RULES"] or None
if (meta.get("rules_sha256") is None) != (rules is None): problems.append("built " + ("without" if rules else "with") + " coding rules")
elif rules and meta.get("rules_sha256") != sha(rules): problems.append("the rules file differs from the one it was built with")
elif rules and meta.get("rules_top") != int(os.environ["RULES_TOP"]): problems.append(f"built with rules for the first {meta.get('rules_top')} codes, asked for {os.environ['RULES_TOP']}")
if (meta.get("prompt") or "default") != os.environ["PROMPT"]: problems.append(f"built with prompt {meta.get('prompt') or 'default'}, asked for {os.environ['PROMPT']}")
standards = os.environ["STANDARDS"] or None
if (meta.get("standards_sha256") is None) != (standards is None): problems.append("built " + ("without" if standards else "with") + " CIHI standards")
elif standards and meta.get("standards_sha256") != sha(standards): problems.append("the standards file differs from the one it was built with")
elif standards:   # the block's format (cihi_block.py); builds made before the version was recorded hold version 1
    sys.path.insert(0, os.environ["HERE"])
    from cihi_block import BLOCK_VERSION
    if meta.get("standards_block_version", 1) != BLOCK_VERSION: problems.append(f"built with standards block version {meta.get('standards_block_version', 1)}, the code now writes {BLOCK_VERSION}")
print("; ".join(problems) if problems else f"same inputs ({meta.get('requests')} requests)")
sys.exit(1 if problems else 0)
PY
            )"; then stop "$RUN already holds requests from other inputs: $verdict. Use --name for a new folder."; fi
            say "Build: reusing $RUN/requests.jsonl ($verdict)"
        else
            build=(--src "$DATA" --run-dir "$RUN")
            [ "$DESC" = 1 ] && build+=(--descriptions "$INDEX")
            [ -n "$SYN" ] && build+=(--synonyms "$SYN" --synonym-pick "$SYN_PICK")
            [ -n "$TOP" ] && build+=(--top "$TOP")
            if [ "$NOTE" = 1 ]; then
                if [ "$NOTE_FULL" = 1 ]; then build+=(--notes "$NOTES" --note-full); [ -n "$NOTE_CAP" ] && build+=(--note-cap "$NOTE_CAP")
                elif [ -n "$NOTE_WIN" ]; then build+=(--notes "$NOTES" --note-window "$NOTE_WIN")
                else build+=(--notes "$NOTES" --max-note-chars "$NOTE_CHARS"); fi
            fi
            [ -n "$RULES" ] && build+=(--rules "$RULES" --rules-top "${RULES_TOP:-20}")
            [ -n "$STANDARDS" ] && build+=(--standards "$STANDARDS")
            [ "$PROMPT" = stage2 ] && build+=(--prompt stage2)
            say "Build: decision_eval.py build ${build[*]}"
            "$PY" decision_eval.py build "${build[@]}" || stop "build failed (see above; nothing was written)"
        fi
    else
        [ -f "$RUN/requests.jsonl" ] || stop "--report-only: $RUN has no requests.jsonl"
    fi
    if [ "$REPORT_ONLY" = 0 ]; then
        # Every model runs. One that reads fewer options than this folder's longest list (lh_core.MODELS_INFO max_options:
        # MedDecider 10, BioDecision 24, the general models 255) gets the retriever's first N codes of each longer list
        # (run_decision_model.model_view); say so here.
        kept="$(SOURCES_ARG="$SOURCES_ARG" ORDERS_ARG="$ORDERS_ARG" "$PY" - "$RUN/requests.jsonl" $RUN_MODELS <<'PY'
import json, os, sys
sys.path.insert(0, ".")
import lh_core
from run_decision_model import parse_sources, select_requests
rows = select_requests(list(map(json.loads, open(sys.argv[1], encoding="utf8"))), 1, parse_sources(os.environ["SOURCES_ARG"]),
                       parse_sources(os.environ["ORDERS_ARG"]))
largest = max(r["n_options"] for r in rows)
keep = []
for m in sys.argv[2:]:
    limit = lh_core.MODELS_INFO[m]["max_options"]
    keep.append(m)
    if limit < largest:
        print(f"[cut] {m}: reads at most {limit} options; lists here hold up to {largest}, so it gets the retriever's "
              f"first {limit} codes of each longer list (its hit@k above {limit} is N/A)", file=sys.stderr)
print(" ".join(keep))
PY
        )" || stop "could not read $RUN/requests.jsonl"
        [ -n "$kept" ] || stop "none of the models ($RUN_MODELS) can score lists this long; use a smaller --top"
        [ "$kept" = "$RUN_MODELS" ] || say "Models to run: $kept"
        RUN_MODELS="$kept"; export REALDATA_RUN_MODELS="$kept"
    fi
    if [ "$FOREGROUND" = 1 ]; then
        export REALDATA_STAGE=2
    else
        LOG="$RUN/realdata_run_$(date +%Y%m%d_%H%M%S).log"
        REALDATA_STAGE=2 nohup bash "$0" "${ARGS[@]}" > "$LOG" 2>&1 < /dev/null &
        say "Started in the background (pid $!). Follow it with:"
        echo "    tail -f $LOG | tr '\\r' '\\n' | grep --line-buffered -v 'Loading weights'"
        echo "Ctrl-C stops only tail. The log ends with DONE or STOPPED; rerun the same command to resume."
        exit 0
    fi
fi

# ---- Stage 2 ----------------------------------------------------------------------------------------------------------
exec 9>"$RUN/.realdata_run.lock"
flock -n 9 || stop "another realdata_run.sh is already working on $RUN"
RUN_MODELS="${REALDATA_RUN_MODELS:-$RUN_MODELS}"   # stage 1 dropped the models that cannot score these lists
say "Stage 2 on $RUN (pid $$, GPU $GPU, models $RUN_MODELS)"
partial=()

# run_model MODEL [--stride N]: one attempt plus one retry for requests without a result. Returns 0 only if all are ok.
run_model() {
    local m="$1"; shift
    local attempt out rc
    for attempt in 1 2; do
        out="$(mktemp)"
        set +e
        "$PY" -u run_decision_model.py run "$m" --gpu "$GPU" --run-dir "$RUN" --weights-dir "$MODELS" ${SELECT_OPT[@]+"${SELECT_OPT[@]}"} "$@" 2>&1 | tee "$out"
        rc=${PIPESTATUS[0]}
        set -e
        if [ "$rc" -ne 0 ]; then rm -f "$out"; say "$m: stopped with exit code $rc (see above)"; return 2; fi
        # "<MODEL>: finished, N/N ok" (awk, not a grep backreference: some servers alias grep to ugrep)
        if grep -q "$m: finished, 0/0 ok" "$out"; then
            rm -f "$out"; say "$m: no requests selected (with --stride, fewer requests than the stride: lower SMOKE_STRIDE or use --no-smoke)"; return 2
        fi
        if awk -v key="$m: finished, " 'index($0, key) { split(substr($0, index($0, key) + length(key)), a, "[/ ]")
                                                          if (a[1] != "" && a[1] == a[2]) found = 1 } END { exit !found }' "$out"; then
            rm -f "$out"; return 0
        fi
        rm -f "$out"
        [ "$attempt" = 1 ] && say "$m: some requests have no result; retrying them once"
    done
    return 1
}

if [ "$REPORT_ONLY" = 0 ]; then
    if [ "$SMOKE" = 1 ]; then
        if [ -n "$SMOKE_N" ]; then   # the largest stride whose sample (a hash of the request id, as in the worker) has >= N requests
            SMOKE_STRIDE="$(SOURCES_ARG="$SOURCES_ARG" ORDERS_ARG="$ORDERS_ARG" "$PY" - "$RUN/requests.jsonl" "$SMOKE_N" <<'PY'
import hashlib, json, os, sys
sys.path.insert(0, ".")
from run_decision_model import parse_sources, select_requests
rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf8") if line.strip()]
ids = [r["request_id"] for r in select_requests(rows, 1, parse_sources(os.environ["SOURCES_ARG"]),
                                                parse_sources(os.environ["ORDERS_ARG"]))]   # within --sources / --orders
n, hashes = int(sys.argv[2]), [int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) for i in ids]
s = max(2, len(ids) // n)
while s > 2 and sum(h % s == 0 for h in hashes) < n:
    s -= 1
print(s)
PY
            )"
        fi
        smoked=0
        for m in $RUN_MODELS; do
            if [ -f "$RUN/predictions_${m}.jsonl" ]; then say "Smoke test: $m skipped (its full run has started before)"; continue; fi
            meta="$RUN/predictions_${m}_smoke.jsonl.meta.json"
            if [ -f "$meta" ]; then
                old="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("stride"))' "$meta")"
                if [ "$old" != "$SMOKE_STRIDE" ]; then
                    # e.g. --smoke-n with other --sources/--orders than last time gives another stride: the model was
                    # smoke-tested here already, so go on to the full run rather than stop
                    say "Smoke test: $m skipped (smoke-tested in this folder before, with stride $old)"; continue
                fi
            fi
            say "Smoke test: $m (every ${SMOKE_STRIDE}th request${SMOKE_N:+, chosen for at least $SMOKE_N})"
            run_model "$m" --stride "$SMOKE_STRIDE" || stop "smoke test of $m did not finish cleanly (see above); fix it, then rerun"
            smoked=1
        done
        if [ "$smoked" = 1 ]; then
            say "Smoke report"
            "$PY" decision_eval.py report --run-dir "$RUN" --smoke ${SELECT_OPT[@]+"${SELECT_OPT[@]}"} ${KS_OPT[@]+"${KS_OPT[@]}"} || stop "smoke report failed (see above)"
        fi
        if [ "$SMOKE_ONLY" = 1 ]; then say "DONE (smoke test only): $RUN"; exit 0; fi
    fi
    partial=()
    for m in $RUN_MODELS; do
        say "Full run: $m"
        if run_model "$m"; then :; else
            rc=$?; [ "$rc" = 2 ] && stop "$m failed; fix it and rerun the same command (finished requests are kept)"
            partial+=("$m")
        fi
    done
fi

say "Report${SOURCES_ARG:+ (sources: $SOURCES_ARG)}${ORDERS_ARG:+ (orders: $ORDERS_ARG)}"
"$PY" decision_eval.py report --run-dir "$RUN" ${SELECT_OPT[@]+"${SELECT_OPT[@]}"} ${KS_OPT[@]+"${KS_OPT[@]}"} || stop "report failed (see above)"
for m in $RUN_MODELS; do
    if [ -f "$RUN/predictions_${m}.jsonl" ]; then
        one_order=(); [[ -n "$ORDERS_ARG" && "$ORDERS_ARG" != *" "* ]] && one_order=(--order "$ORDERS_ARG")
        "$PY" show_predictions.py --run-dir "$RUN" --model "$m" --limit 0 ${one_order[@]+"${one_order[@]}"} > "$RUN/failure_summary_${m}.txt" 2>&1 \
            && say "Failure summary: $RUN/failure_summary_${m}.txt" || say "WARN: show_predictions.py failed for $m (see $RUN/failure_summary_${m}.txt)"
    fi
done
echo
[ "${#partial[@]}" -gt 0 ] 2>/dev/null && say "WARN: ${partial[*]} still have requests without a result (rerun the same command to retry them)"
say "Tables: $RUN/ranking_tables.md, $RUN/ranking_comparison.md, $RUN/ranking_results.csv"
say "DONE: $RUN"
