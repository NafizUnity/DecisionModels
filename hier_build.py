#!/usr/bin/env python3
"""Hierarchical DM steps on a finished stage-1 DM run: chapter -> category (3-char) -> code, one run folder per step.

  python3 hier_build.py --stage1 RUN1 --index INDEX --level chapter  --out RUN_CH
  python3 hier_build.py --stage1 RUN1 --index INDEX --level category --chapter-from RUN_CH  --out RUN_CAT
  python3 hier_build.py --stage1 RUN1 --index INDEX --level code     --category-from RUN_CAT --out RUN_CODE
  python3 hier_build.py --stage1 RUN1 --index INDEX --level code     --category-from sum --beam 2 --expand index --out RUN_SIB

Each call writes RUN/requests.jsonl and RUN/build_meta.json in the format of decision_eval.py build, so the DM runs and
the report work as usual (realdata_run.sh --prebuilt --name RUN --models DREX ...). The stage-1 run gives, per entity and
source, the model's probabilities over the codes it read ('original' order request); a chapter's or category's score is
the sum of its codes' probabilities.

  --level chapter   options: the chapters of the codes in the stage-1 list, by score (high to low)
  --level category  options: the categories (first 3 characters, the index's cat3) of the listed codes, by score, within
                    the chosen chapter(s): --chapter-from sum (the top --beam chapters by score), RUN (the top --beam
                    chapters of a chapter-level DM run built by this script), or none (no chapter filter)
  --level code      options: the listed codes of the chosen categories, in stage-1 order, then (--expand index) every other
                    code of those categories in the index
                    (category by category, best first; in code order within each). --category-from sum (the top --beam categories
                    by score over the whole list), or RUN (the top --beam of a category-level DM run)
  --stage1-top K    use only stage 1's K most likely codes (its own probability order) in place of the whole list: the
                    chapters, categories, listed codes and group scores all come from those K codes. Every step of a
                    chain must use the same K (checked). Default: the whole list the model read.
The question names the level ("which ICD-10-CA chapter / category (first three characters) / code best matches..."),
with or without "Based on the clinical note as context" as in stage 1. --context same keeps stage 1's context (e.g. its
note window); --context entity gives the entity text only. Code-level options can carry --synonyms N as in the build.

Each request's reference is the reference code's chapter / category / code; it is a miss when the reference is not an
option (an earlier step chose wrongly, or the code is not in the list). The report's "Retriever" columns are stage 1's
score order of the same options, and the build prints stage 1's own accuracy at the level for comparison. A level
with a single option is kept (the DM must pick it); MedDecider needs 2 or more options, so run Drex. Requests hold
entity and note text: keep the folders on the server. Prints ids, codes and counts only. Standard library only.
"""
import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402
from decision_eval import (MAX_OPTIONS, NAMES, ORDERS, QUESTION, QUESTION_NOTE, SOURCES, SYN_PICKS, load_descriptions,  # noqa: E402
                           load_synonyms, option_with_synonyms, pick_synonyms, content_words, plain, sha)
from run_decision_model import model_view, order_for, parse_sources, rank_options, retriever_rankings  # noqa: E402

LEVELS = ("chapter", "category", "code")
WORD = {"chapter": "ICD-10-CA chapter", "category": "ICD-10-CA category (the code's first three characters)",
        "code": "ICD-10-CA code"}


def stop(msg):
    sys.exit(f"STOPPED: {msg}; nothing was written")


def question(level, with_note):
    q = QUESTION_NOTE if with_note else QUESTION
    if "ICD-10-CA code" not in q:
        stop("the build's question text changed; report it as a bug")
    return q.replace("ICD-10-CA code", WORD[level])


def load_preds(run, model, req_sha):
    """A model's full-run 'ok' predictions in a run folder, checked against its requests.jsonl: (by id, sha)."""
    pred = run / f"predictions_{model}.jsonl"
    pmeta = pred.with_name(pred.name + ".meta.json")
    if not pred.is_file() or not pmeta.is_file():
        stop(f"{pred.name} (or its .meta.json) not found in {run}: run {model} there first")
    meta = json.loads(pmeta.read_text())
    if meta.get("requests_sha256") != req_sha:
        stop(f"{run}/{pred.name} was not made from that folder's requests.jsonl")
    if meta.get("stride", 1) != 1:
        stop(f"{run}/{pred.name} is a smoke-test sample (stride {meta['stride']}); use a full run")
    return {p["request_id"]: p for p in lh_core.read_jsonl_readonly(pred)[0] if p.get("status") == "ok"}, sha(pred)


def load_run(run, model):
    """A finished DM run: (build_meta, requests by id, 'ok' predictions by id, requests sha, predictions sha)."""
    bm, rq = run / "build_meta.json", run / "requests.jsonl"
    for p in (bm, rq):
        if not p.is_file():
            stop(f"{p} not found (is {run} a DM run folder?)")
    req_sha = sha(rq)
    preds, pred_sha = load_preds(run, model, req_sha)
    reqs = {r["request_id"]: r for r in map(json.loads, open(rq, encoding="utf8"))}
    return json.loads(bm.read_text()), reqs, preds, req_sha, pred_sha


def index_hierarchy(path):
    """The index's hierarchy, keyed as the steps key their options: (chapter of code, category of code, chapter text,
    category text, codes of each category in file order). Chapter key = hierarchy.chapter.code with spaces as '_';
    category key = hierarchy.cat3.code without dots. Records without both are skipped."""
    chap_of, cat_of, chap_text, cat_text, cat_codes = {}, {}, {}, {}, {}
    with open(path, encoding="utf8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            code, h = rec.get("code"), rec.get("hierarchy") or {}
            ch, c3 = h.get("chapter") or {}, h.get("cat3") or {}
            if not code or not ch.get("code") or not c3.get("code"):
                continue
            ck, k3 = "_".join(str(ch["code"]).split()), plain(c3["code"])
            chap_of[code], cat_of[code] = ck, k3
            label = " ".join(str(ch.get("label") or "").split())
            body = " ".join(str(ch.get("long_description") or ch.get("short_description") or "").split())
            if body or label:   # the first record that has a text (not merely the first record) sets it
                chap_text.setdefault(ck, f"{label}: {body}" if label and body and label not in body else (body or label))
            c3t = " ".join(str(c3.get("long_description") or c3.get("short_description") or "").split())
            if c3t:
                cat_text.setdefault(k3, c3t)
            cat_codes.setdefault(k3, []).append(code)
    for ck in set(chap_of.values()) - set(chap_text):   # no record has a text: the key itself (counted by the build)
        chap_text[ck] = ck
    for k3 in set(cat_of.values()) - set(cat_text):
        cat_text[k3] = k3
    return chap_of, cat_of, chap_text, cat_text, cat_codes


def ranked_keys(r, p):
    """The request's option keys by the prediction's probability (ties to the earlier shown position)."""
    keys = list(r["record"]["questions"][lh_core.QUESTION_ID]["criteria"])
    if set(p["probabilities"]) != set(keys):
        stop(f"{r['request_id']}: the prediction's options differ from the request's; report it as a bug")
    rank = rank_options(keys, p["probabilities"])
    return sorted(keys, key=rank.get)


def by_score(codes, probs, group_of):
    """Groups of the codes, by summed probability (high to low); ties to the group seen first in `codes` order."""
    score, first = {}, {}
    for i, c in enumerate(codes):
        g = group_of(c)
        if g is None:
            continue
        score[g] = score.get(g, 0.0) + probs.get(c, 0.0)
        first.setdefault(g, i)
    return sorted(score, key=lambda g: (-score[g], first[g]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage1", required=True, help="the finished stage-1 DM run (whole lists)")
    ap.add_argument("--model", default="DREX", type=str.upper, choices=list(lh_core.MODELS_INFO),
                    help="the stage-1 model (default DREX)")
    ap.add_argument("--index", required=True, help="icd_snomed_index.jsonl (hierarchy, descriptions, synonyms)")
    ap.add_argument("--level", required=True, choices=LEVELS)
    ap.add_argument("--chapter-from", default="sum", help="category level: sum, none, or a chapter-level run folder")
    ap.add_argument("--category-from", default="sum", help="code level: sum, or a category-level run folder")
    ap.add_argument("--beam", type=int, default=1, help="how many chapters/categories the previous step passes on (default 1)")
    ap.add_argument("--stage1-top", type=int, default=None, metavar="K",
                    help="use only stage 1's K most likely codes (default: the whole list); the same K at every step")
    ap.add_argument("--expand", default="list", choices=("list", "index"),
                    help="code level: only the listed codes of the chosen categories (list), or every code of them in the index")
    ap.add_argument("--context", default="same", choices=("same", "entity"),
                    help="same: stage 1's context (e.g. its note window); entity: the entity text only")
    ap.add_argument("--synonyms", type=int, default=None, metavar="N", help="code level: up to N SNOMED terms per option")
    ap.add_argument("--synonym-pick", default="fixed", choices=SYN_PICKS)
    ap.add_argument("--sources", type=parse_sources, default=None, metavar="'A B C'",
                    help="default: every source stage 1 has predictions for (each must be complete)")
    ap.add_argument("--out", required=True, help="the new run folder (must not hold requests yet)")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    if (out / "requests.jsonl").exists() or list(out.glob("predictions_*.jsonl")):
        stop(f"{out} already has requests or predictions; use a new --out")
    if args.beam < 1:
        stop("--beam must be 1 or more")
    if args.stage1_top is not None and args.stage1_top < 1:
        stop("--stage1-top must be 1 or more")
    if args.synonyms is not None and (args.level != "code" or args.synonyms < 1):
        stop("--synonyms N (1 or more) is for --level code only")
    if args.level != "category" and args.chapter_from != "sum":
        stop("--chapter-from is for --level category only")
    if args.level != "code" and (args.category_from != "sum" or args.expand != "list"):
        stop("--category-from and --expand are for --level code only")

    # ---- stage 1 ---------------------------------------------------------------------------------------------------
    s1 = Path(args.stage1).resolve()
    b1, reqs1, preds1, rsha1, psha1 = load_run(s1, args.model)
    if b1.get("made_by") == "hier_build.py":
        stop(f"{s1} is a hierarchical step; --stage1 must be a normal (whole-list) DM run")
    if b1.get("top") is not None:
        stop(f"{s1} was built with --top {b1['top']}; --stage1 must be a whole-list run (its groups come from the list)")
    orig1 = {(r["entity_id"], r["source"]): r for r in reqs1.values() if r["order"] == "original"}
    eids = sorted({e for e, _ in orig1}, key=lambda x: (len(x), x))
    limit = lh_core.MODELS_INFO[args.model]["max_options"]
    rankings1 = retriever_rankings(reqs1.values())
    have = {s: sum(f"{e}|{s}|original" in preds1 for e in eids) for s in SOURCES}
    if args.sources:
        bad = sorted(set(args.sources) - set(SOURCES))
        if bad:
            stop(f"unknown source(s) {bad}; choose from {' '.join(SOURCES)}")
        sources = [s for s in SOURCES if s in args.sources]
    else:
        sources = [s for s in SOURCES if have[s] > 0]
    short = {s: have[s] for s in sources if have[s] < len(eids)}
    if short:
        stop("stage 1 lacks an 'ok' original-order prediction for some entities: "
             + ", ".join(f"{s} {n} of {len(eids)}" for s, n in short.items()) + " (finish it, or choose --sources)")
    if not sources:
        stop(f"stage 1 has no {args.model} predictions")

    # ---- the index: hierarchy, descriptions ---------------------------------------------------------------------
    chap_of, cat_of, chap_text, cat_text, cat_codes = index_hierarchy(args.index)
    if not chap_of:
        stop(f"{args.index} has no records with hierarchy.chapter.code and hierarchy.cat3.code")
    index_sha = sha(args.index)
    desc = load_descriptions(args.index) if args.level == "code" else None
    group = {"chapter": chap_of.get, "category": cat_of.get, "code": lambda c: c}[args.level]

    # ---- the previous step (a DM run of this script) -----------------------------------------------------------------
    up_from = args.chapter_from if args.level == "category" else args.category_from if args.level == "code" else "sum"
    up_level = {"category": "chapter", "code": "category"}.get(args.level)
    up = None
    if up_from not in ("sum", "none"):
        upr = Path(up_from).resolve()
        ub, ureqs, upreds, ursha, upsha = load_run(upr, args.model)
        if ub.get("made_by") != "hier_build.py" or ub.get("level") != up_level:
            stop(f"{upr} is not a {up_level}-level run of hier_build.py")
        if ub.get("stage1_predictions_sha256") != psha1:
            stop(f"{upr} was built from other stage-1 predictions")
        if ub.get("index_sha256") != index_sha:
            stop(f"{upr} was built with another index file (sha256 differs); use the same --index for every step")
        if ub.get("stage1_top") != args.stage1_top:
            stop(f"{upr} used --stage1-top {ub.get('stage1_top') or 'none (whole list)'}, this step "
                 f"{args.stage1_top or 'none (whole list)'}; use the same at every step")
        missing = [f"{e}|{s}|original" for s in sources for e in eids if f"{e}|{s}|original" not in upreds]
        if missing:
            stop(f"{upr} lacks {len(missing)} 'ok' original-order {args.model} predictions (first {missing[:3]}); finish it")
        up = {"run": str(upr), "level": up_level, "predictions_sha256": upsha, "requests": ureqs, "preds": upreds,
              "rankings": retriever_rankings(ureqs.values())}
    elif up_from == "none" and args.level != "category":
        stop("--category-from none is not allowed (a code step needs chosen categories)")

    # ---- requests --------------------------------------------------------------------------------------------------
    items, stats = [], {s: {"n": 0, "answerable": 0, "s1_level_hit1": 0, "s1_top_group_hit1": 0, "score_hit1": 0,
                            "options": [], "single": 0, "cut": 0, "longest": 0, "gained_by_index": 0,
                            "gt_not_in_index": 0, "ref_code_in_used": 0, "used": []} for s in sources}
    for e in eids:
        for s in sources:
            r1 = orig1[(e, s)]
            p1 = preds1[f"{e}|{s}|original"]
            view = model_view(r1, limit, rankings1) if r1["n_options"] > limit else r1
            full = ranked_keys(view, p1)                        # stage-1 order of the codes the model read
            order1 = full[:args.stage1_top] if args.stage1_top else full   # the codes the steps use
            probs = p1["probabilities"]
            gt_code = r1["gt_code"]
            gt = group(gt_code) if args.level != "code" else gt_code
            st = stats[s]
            st["n"] += 1
            st["gt_not_in_index"] += gt_code not in chap_of
            st["ref_code_in_used"] += gt_code in order1
            st["used"].append(len(order1))
            # stage 1 at this level: its top code's group, and the top group by summed probability (over the whole list)
            st["s1_top_group_hit1"] += gt is not None and group(full[0]) == gt
            whole = by_score(full, probs, group)
            st["score_hit1"] += bool(whole) and whole[0] == gt
            # the chosen groups of the previous step
            if args.level == "chapter":
                cands = by_score(order1, probs, group)
            else:
                if up is not None:
                    ur = up["requests"][f"{e}|{s}|original"]
                    ur = model_view(ur, limit, up["rankings"]) if ur["n_options"] > limit else ur   # as the model read it
                    chosen = ranked_keys(ur, up["preds"][f"{e}|{s}|original"])[:args.beam]
                elif up_from == "none":
                    chosen = None
                else:
                    level_of_up = chap_of.get if args.level == "category" else cat_of.get
                    chosen = by_score(order1, probs, level_of_up)[:args.beam]
                keep_up = chap_of.get if args.level == "category" else cat_of.get
                if args.level == "category":
                    inside = [c for c in order1 if chosen is None or keep_up(c) in chosen]
                    cands = by_score(inside, probs, cat_of.get)
                else:
                    listed = [c for c in order1 if cat_of.get(c) in chosen]
                    extra = []
                    if args.expand == "index":
                        seen = set(listed)
                        for k3 in chosen:
                            extra += sorted(c for c in cat_codes.get(k3, []) if c not in seen)
                    cands = listed + extra
            st["longest"] = max(st["longest"], len(cands))
            if len(cands) > MAX_OPTIONS:
                cands = cands[:MAX_OPTIONS]
                st["cut"] += 1
            if args.level == "code":   # counted after the cut: a reference past position 255 is not an option
                st["gained_by_index"] += gt_code in extra and gt_code in cands
            if not cands:
                stop(f"{e} {s}: no options left at the {args.level} level; report it as a bug")
            st["single"] += len(cands) == 1
            st["options"].append(len(cands))
            ans = gt in cands
            st["answerable"] += ans
            st["s1_level_hit1"] += ans and cands[0] == gt
            items.append((e, s, r1, cands, gt, gt_code, ans))

    # ---- option text (code level: descriptions, and synonyms for the option codes only) -------------------------------
    syn, words = None, {}
    if args.level != "code":   # a chapter / category with no text in the index would be shown as its bare key
        names = chap_text if args.level == "chapter" else cat_text
        bare = sorted({g for it in items for g in it[3] if names[g] == g})
        if bare:
            stop(f"{len(bare)} {args.level} options have no description in {args.index} (first {bare[:5]})")
    if args.level == "code":
        needed = {c for it in items for c in it[3]}
        lacking = sorted(needed - set(desc))
        if lacking:
            stop(f"{len(lacking)} option codes have no description in {args.index} (first {lacking[:5]})")
        if args.synonyms is not None:
            syn = load_synonyms(args.index, {c: desc[c] for c in needed})[0]
            if args.synonym_pick == "match":   # the build's words: entity_text + query_text from the stage-1 input file
                src = Path(b1.get("src") or "")
                if not src.is_file() or sha(src) != b1.get("src_sha256"):
                    stop(f"--synonym-pick match reads the entity text from {src}, which is missing or changed since stage 1")
                words = {str(d["entity_id"]): content_words(f"{d['entity_text']} {d.get('query_text') or ''}")
                         for d in json.load(open(src, encoding="utf8"))}
    rows = []
    for e, s, r1, cands, gt, gt_code, ans in items:
        if args.level == "code":
            text = {c: desc[c] if syn is None else option_with_synonyms(
                desc[c], pick_synonyms(syn.get(c, []), args.synonyms, args.synonym_pick, words.get(e, set())))
                for c in cands}
        else:
            text = {g: (chap_text if args.level == "chapter" else cat_text)[g] for g in cands}
        with_note = r1["record"]["questions"][lh_core.QUESTION_ID]["instructions"] == QUESTION_NOTE
        if args.context == "entity":
            state, with_note = r1.get("entity_state", r1["record"]["state"]), False
        else:
            state = r1["record"]["state"]
        rank = cands.index(gt) + 1 if ans else None
        link = {k: r1[k] for k in ("note_id", "start", "end", "entity_state") if k in r1}
        for order in ORDERS:
            keys = order_for(cands, order, f"{e}|{s}", f"hier-{args.level}")
            rows.append({"request_id": f"{e}|{s}|{order}", "entity_id": e, **link, "source": s, "order": order,
                         "n_options": len(keys), "gt_code": gt if gt is not None else f"?{gt_code}",
                         "ground_truth_codes": list(r1["ground_truth_codes"]), "answerable": ans,
                         "gt_letter": gt if ans else None, "gt_position": keys.index(gt) + 1 if ans else None,
                         "retriever_rank": rank, "rank1_correct": rank == 1, "codes": keys,
                         "option_text": f"hier_{args.level}", "top": None, "level": args.level,
                         "record": {"state": state, "questions": {lh_core.QUESTION_ID: {
                             "type": "choice", "instructions": question(args.level, with_note),
                             "criteria": {k: text[k] for k in keys}}}}})

    # ---- write -----------------------------------------------------------------------------------------------------
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "requests.jsonl.tmp"
    with open(tmp, "w", encoding="utf8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out / "requests.jsonl")
    n = len(eids)
    summary = {s: {"entities": st["n"], "answerable (ceiling)": round(st["answerable"] / n, 6),
                   "stage1_score_order_hit1_on_these_options": round(st["s1_level_hit1"] / n, 6),
                   "stage1_top_code_group_hit1": round(st["s1_top_group_hit1"] / n, 6),
                   "stage1_score_order_hit1_whole_list": round(st["score_hit1"] / n, 6),
                   "options_min_median_max": [min(st["options"]), statistics.median(st["options"]), max(st["options"])],
                   "stage1_codes_used_min_median_max": [min(st["used"]), statistics.median(st["used"]), max(st["used"])],
                   "reference_code_in_used_codes": round(st["ref_code_in_used"] / n, 6),
                   "single_option_requests": st["single"], "lists_cut_to_255": st["cut"],
                   "reference_gained_by_index_expansion": st["gained_by_index"],
                   "reference_code_not_in_index": st["gt_not_in_index"]} for s, st in stats.items()}
    meta = {"made_by": "hier_build.py", "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "level": args.level, "stage1_run": str(s1), "stage1_model": args.model,
            "stage1_requests_sha256": rsha1, "stage1_predictions_sha256": psha1,
            "previous_step": ({"run": up["run"], "level": up["level"], "predictions_sha256": up["predictions_sha256"]}
                              if up else None if args.level == "chapter" else up_from), "beam": args.beam if args.level != "chapter" else None,
            "stage1_top": args.stage1_top,
            "expand": args.expand if args.level == "code" else None, "context": args.context, "sources": sources,
            "index": str(Path(args.index).resolve()), "index_sha256": index_sha,
            "requests": len(rows), "summary": summary,
            # the keys decision_eval.py report reads
            "src": b1.get("src"), "src_sha256": b1.get("src_sha256"), "top": None,
            "option_text": f"hier_{args.level}", "max_options_read": MAX_OPTIONS,
            "lists_cut_to_max": sum(st["cut"] for st in stats.values()),
            "longest_list_in_src": max(st["longest"] for st in stats.values()), "question": question(args.level, False),
            "notes_sha256": b1.get("notes_sha256") if args.context == "same" else None,
            "note_mode": b1.get("note_mode") if args.context == "same" else None,
            "max_note_chars": b1.get("max_note_chars") if args.context == "same" else None,
            "note_window": b1.get("note_window") if args.context == "same" else None,
            "note_cap": b1.get("note_cap") if args.context == "same" else None,
            "synonyms": args.synonyms, "synonym_pick": args.synonym_pick if args.synonyms else None}
    lh_core.write_json_atomic(out / "build_meta.json", meta)

    how = {"chapter": "chapters of the listed codes",
           "category": f"categories of the listed codes within {'all chapters' if up_from == 'none' else f'the top {args.beam} chapter(s) by ' + ('stage-1 score' if up_from == 'sum' else 'the chapter run')}",
           "code": f"{'listed codes' if args.expand == 'list' else 'all index codes'} of the top {args.beam} categor{'y' if args.beam == 1 else 'ies'} by "
                   + ("stage-1 score" if up_from == "sum" else "the category run")}[args.level]
    print(f"{args.level} level, options: {how}; context: {args.context}; stage 1: {NAMES[args.model]} in {s1.name}"
          + (f", its top {args.stage1_top} codes" if args.stage1_top else ", the whole list"))
    if args.stage1_top:
        print("  reference code among the codes used (stage 1's recall@{}): ".format(args.stage1_top)
              + ", ".join(f"{s} {summary[s]['reference_code_in_used_codes']:.3f}" for s in sources))
    print(f"  {'source':<16} {'ceiling':>8} {'stage-1 @1':>11} {'top-code grp':>13} {'options min/med/max':>20} {'single':>7}"
          + ("  gained by index" if args.level == "code" else ""))
    for s in sources:
        x = summary[s]
        print(f"  {s:<16} {x['answerable (ceiling)']:>8.3f} {x['stage1_score_order_hit1_on_these_options']:>11.3f} "
              f"{x['stage1_top_code_group_hit1']:>13.3f} {'/'.join(f'{v:g}' for v in x['options_min_median_max']):>20} "
              f"{x['single_option_requests']:>7}" + (f"  {x['reference_gained_by_index_expansion']:>15}" if args.level == "code" else ""))
    print("  ceiling = share of entities whose reference is an option; stage-1 @1 = stage 1's score order on these options "
          "(the report's Retriever @1); top-code grp = the group of stage 1's top code")
    if any(summary[s]["single_option_requests"] for s in sources):
        print("NOTE: some requests have a single option (the DM can only pick it); MedDecider needs 2 or more: run Drex")
    nx = sum(summary[s]["reference_code_not_in_index"] for s in sources)
    if nx:
        print(f"WARNING: {nx} reference codes are not in the index; their chapter/category is unknown (counted as misses)")
    print(f"wrote {len(rows)} requests -> {out / 'requests.jsonl'}")


if __name__ == "__main__":
    main()
