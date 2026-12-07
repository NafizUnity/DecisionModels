#!/usr/bin/env python3
"""A ranking file for a second-stage DM run: each list in a finished DM run's own order (stage 1 -> stage 2).

  python3 stage2_rankings.py --dm-run results/mdace500/drex_med_desc_notewin500 [--model DREX] [--sources "A B C"]
                             [--out FILE]

Reads the stage-1 run folder (build_meta.json, requests.jsonl, predictions_<MODEL>.jsonl) and its input ranking file,
and writes a new ranking file in the same format: every entity with all its fields, and each chosen source's list
replaced by the stage-1 model's order of that list (its probabilities on the 'original' request, high to low; an exact
tie goes to the earlier code in the retriever's order, the rule of decision_eval.py report). Codes the model did not
read (MedDecider reads the first 10) follow in the retriever's order. Sources the model was not run on keep the
retriever's list and are listed in the meta file. Then build and run stage 2 on it as usual, e.g.

  bash realdata_run.sh --data <this file> --name drex2_top20_desc --desc --top 20 --orders original --models DREX

In that run the "Retriever" columns are the stage-1 model's order (stage 1's hit@k), the baseline stage 2 must beat.

Writes <out> (default: <dm-run>/stage2_rankings_<MODEL>.json; never overwrites) and <out>.meta.json (where it came
from). The output holds entity text and note links like the input: keep it on the server. Prints ids, codes and
counts only. Stops on: predictions not made from this requests.jsonl, a smoke-test sample, the input file changed
since stage 1, a chosen source with an entity lacking an 'ok' prediction, or stage-1 hit@k that differ from the
stage-1 ranking_results.csv. Standard library only.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402
from decision_eval import NAMES, SOURCES, cap_rankings  # noqa: E402
from run_decision_model import model_view, parse_sources, rank_options, retriever_rankings  # noqa: E402

KS = (1, 3, 5, 10, 20)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stop(msg):
    sys.exit(f"STOPPED: {msg}; nothing was written")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dm-run", required=True, help="the finished stage-1 DM run folder")
    ap.add_argument("--model", default="DREX", type=str.upper, choices=list(lh_core.MODELS_INFO),
                    help="the stage-1 model whose order is used (default DREX)")
    ap.add_argument("--sources", type=parse_sources, default=None, metavar="'A B C'",
                    help="sources to reorder (default: every source the model has predictions for; each must be complete)")
    ap.add_argument("--out", default=None, help="output ranking file (default <dm-run>/stage2_rankings_<MODEL>.json)")
    args = ap.parse_args()

    run = Path(args.dm_run).resolve()
    out = Path(args.out).resolve() if args.out else run / f"stage2_rankings_{args.model}.json"
    meta_out = out.with_name(out.name + ".meta.json")
    for p in (out, meta_out):
        if p.exists():
            stop(f"{p} already exists (choose another --out, or remove it yourself)")

    # ---- stage 1: build, input file, requests, predictions -----------------------------------------------------------
    bm_path, req_path = run / "build_meta.json", run / "requests.jsonl"
    for p in (bm_path, req_path):
        if not p.is_file():
            stop(f"{p} not found (is --dm-run a DM run folder?)")
    build = json.loads(bm_path.read_text())
    src = Path(build.get("src") or "")
    if not src.is_file():
        stop(f"the stage-1 input file {src} (build_meta.json 'src') is not found")
    if sha256(src) != build.get("src_sha256"):
        stop(f"{src} has changed since the stage-1 build (sha256 differs)")
    req_sha = sha256(req_path)
    reqs = [json.loads(line) for line in open(req_path, encoding="utf8") if line.strip()]
    orig = {(r["entity_id"], r["source"]): r for r in reqs if r["order"] == "original"}
    pred_path = run / f"predictions_{args.model}.jsonl"
    pmeta_path = pred_path.with_name(pred_path.name + ".meta.json")
    if not pred_path.is_file() or not pmeta_path.is_file():
        stop(f"{pred_path.name} (or its .meta.json) not found in {run}: run {args.model} first")
    pmeta = json.loads(pmeta_path.read_text())
    if pmeta.get("requests_sha256") != req_sha:
        stop(f"{pred_path.name} was not made from this requests.jsonl")
    if pmeta.get("stride", 1) != 1:
        stop(f"{pred_path.name} is a smoke-test sample (stride {pmeta['stride']}); use a full run")
    preds = {p["request_id"]: p for p in lh_core.read_jsonl_readonly(pred_path)[0] if p.get("status") == "ok"}
    limit = lh_core.MODELS_INFO[args.model]["max_options"]
    rankings = retriever_rankings(reqs)

    data = json.load(open(src, encoding="utf8"))
    cap_rankings(data)   # the codes stage 1 read (the build cuts lists to the models' maximum the same way)
    eids = [str(d["entity_id"]) for d in data]
    if set(eids) != {e for e, _ in orig}:
        stop(f"the entities of {src.name} and of requests.jsonl differ")

    # ---- which sources ---------------------------------------------------------------------------------------------
    have = {s: sum(f"{e}|{s}|original" in preds for e in eids) for s in SOURCES}
    if args.sources:
        bad = sorted(set(args.sources) - set(SOURCES))
        if bad:
            stop(f"unknown source(s) {bad}; choose from {' '.join(SOURCES)}")
        chosen = [s for s in SOURCES if s in args.sources]
    else:
        chosen = [s for s in SOURCES if have[s] > 0]
    short = {s: have[s] for s in chosen if have[s] < len(eids)}
    if short:
        stop("these sources lack an 'ok' original-order prediction for some entities: "
             + ", ".join(f"{s} {n} of {len(eids)}" for s, n in short.items())
             + " (finish the stage-1 run, or leave them out with --sources)")
    if not chosen:
        stop(f"{pred_path.name} has no original-order predictions")
    kept = [s for s in SOURCES if s not in chosen]

    # ---- the new lists ---------------------------------------------------------------------------------------------
    new_data, ties, hits = [], {s: 0 for s in chosen}, {s: {k: 0 for k in KS} for s in chosen}
    for d in data:
        e = str(d["entity_id"])
        rk = dict(d["rankings"])
        for s in chosen:
            r = orig[(e, s)]
            p = preds[f"{e}|{s}|original"]
            view = model_view(r, limit, rankings) if r["n_options"] > limit else r
            keys = list(view["record"]["questions"][lh_core.QUESTION_ID]["criteria"])
            if keys != view["codes"] or set(p["probabilities"]) != set(keys):
                stop(f"{r['request_id']}: the prediction's options differ from the request's codes; report it as a bug")
            rank = rank_options(keys, p["probabilities"])
            order = sorted(keys, key=rank.get)
            order += [c for c in r["codes"] if c not in rank]          # codes the model did not read, retriever order
            if sorted(order) != sorted(r["codes"]) or len(set(order)) != len(order):
                stop(f"{r['request_id']}: the new list does not hold the request's codes exactly; report it as a bug")
            if list(rk[s][:len(r["codes"])]) != list(r["codes"]):
                stop(f"{r['request_id']}: requests.jsonl and {src.name} hold different lists; report it as a bug")
            order += rk[s][len(r["codes"]):]      # a --top K stage 1 read only the first K: the rest keep their order
            top = max(p["probabilities"].values())
            ties[s] += sum(v == top for v in p["probabilities"].values()) > 1
            gt = r["gt_code"]
            for k in KS:
                hits[s][k] += gt in order[:k]
            rk[s] = order
        new_data.append({**d, "rankings": rk})

    # ---- parity with stage 1's own report -------------------------------------------------------------------------
    n = len(eids)
    res_path = run / "ranking_results.csv"
    checked = []
    if res_path.is_file():
        rows = {(x["source"], x["order"], x["model"]): x for x in csv.DictReader(open(res_path, encoding="utf8"))}
        for s in chosen:
            x = rows.get((s, "original", NAMES[args.model]))
            if x is None or int(x["n"]) != n:
                continue
            for k in KS:
                col = f"model_hit@{k}"
                if col not in x or x[col] in ("", "N/A") or k > limit:
                    continue
                if not math.isclose(float(x[col]), hits[s][k] / n, abs_tol=1e-9):
                    stop(f"{s}: the new order's hit@{k} {hits[s][k] / n:.6f} differs from stage 1's report "
                         f"{float(x[col]):.6f} ({res_path.name}); report it as a bug")
            checked.append(s)

    # ---- write ----------------------------------------------------------------------------------------------------
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", encoding="utf8") as fh:
        json.dump(new_data, fh, ensure_ascii=False)
    tmp.replace(out)
    meta = {"made_by": "stage2_rankings.py", "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "stage1_run": str(run), "stage1_model": args.model, "stage1_order": "original",
            "stage1_requests_sha256": req_sha, "stage1_predictions_sha256": sha256(pred_path),
            "stage1_build": {k: build.get(k) for k in ("top", "option_text", "note_mode", "max_note_chars", "note_window",
                                                       "synonyms", "synonym_pick")},
            "src": str(src), "src_sha256": build.get("src_sha256"), "entities": n,
            "sources_reordered": chosen, "sources_kept_retriever_order": kept,
            "model_reads_first": limit, "lists_with_tied_top": ties,
            "stage1_hit": {s: {f"@{k}": round(hits[s][k] / n, 6) for k in KS} for s in chosen},
            "parity_checked_against_ranking_results": checked, "out_sha256": sha256(out)}
    lh_core.write_json_atomic(meta_out, meta)
    print(f"{n} entities. Reordered by stage-1 {NAMES[args.model]}: {' '.join(chosen)}"
          + (f"; kept in retriever order (not chosen, or no stage-1 predictions): {' '.join(kept)}" if kept else ""))
    print("  stage-1 hit@k of the new order (the stage-2 baseline):  " + "  ".join(f"@{k}" for k in KS))
    for s in chosen:
        print(f"    {s:<16} " + "  ".join(f"{hits[s][k] / n:.3f}" for k in KS) + f"   tied top: {ties[s]}")
    print(f"  matches stage 1's ranking_results.csv: {', '.join(checked) if checked else 'not checked (no matching rows)'}")
    print(f"saved {out}")
    print(f"saved {meta_out}")


if __name__ == "__main__":
    main()
