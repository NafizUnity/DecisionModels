#!/usr/bin/env python3
"""hit@k of a DM run at three levels: the full code, its first 3 characters (3-char) and its ICD-10 chapter.

  python3 level_report.py --run-dir results/mdace500/drex_med_desc_500 [--sources rrf_csv+fsn+syn] [--orders original]

Reads a DM run folder (requests.jsonl and predictions_<MODEL>.jsonl, as decision_eval.py report does) and writes two
new files there, level_results.csv and level_tables.md (level_results_smoke.* with --smoke); running it again replaces
only these two. It prints only where it saved them. Ids, codes and numbers only: no entity or note text.

  code      hit@k = the reference code is among the model's k most likely codes (the same number as
            decision_eval.py report; the script stops if they differ)
  3-char    hit@k = a code with the reference code's first 3 characters is among the k most likely codes
            (reference J44.1, J44.9 in the top k: a hit; dots ignored)
  chapter   hit@k = a code of the reference code's ICD-10 chapter is among the k most likely codes
The retriever's hit@k on the same lists (its own order) is the baseline. At 3-char and chapter, an entity whose exact
code is not in the list can still be a hit. A model that reads fewer codes than the list holds (MedDecider: the
retriever's first 10) gets the same cut list as in decision_eval.py report; its hit@k above that is N/A.
Standard library only.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402
from decision_eval import NAMES, ORDERS, SOURCES, f3, hit_metrics, parse_ks  # noqa: E402
from picker_report import chapter, dotless  # noqa: E402
from run_decision_model import model_view, parse_sources, rank_options, retriever_rankings, select_requests  # noqa: E402

LEVELS = ("code", "3-char", "chapter")


def key(level, code):
    c = dotless(code)
    if level == "code":
        return c
    if level == "3-char":
        return c[:3] if len(c) >= 3 else None
    return chapter(c)


def hits(order_codes, gt, level, ks, limit=None):
    """{k: 1/0/None} for one list: does a code at the reference code's level sit among the first k codes."""
    g = key(level, gt)
    first = next((i for i, c in enumerate(order_codes, 1) if g is not None and key(level, c) == g), None)
    return {k: (None if limit and k > limit else int(first is not None and first <= k)) for k in ks}


def model_order(r, p):
    """The request's codes in the model's order (high to low probability; ties to the earlier position)."""
    keys = list(r["record"]["questions"][lh_core.QUESTION_ID]["criteria"])
    if len(keys) != len(r["codes"]):
        sys.exit(f"STOPPED: {r['request_id']}: options and codes differ in number; report it as a bug")
    code_of = dict(zip(keys, r["codes"]))
    rank = rank_options(keys, p["probabilities"])
    return [code_of[k] for k in sorted(keys, key=rank.get)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="a DM run folder (holds requests.jsonl and predictions_*.jsonl)")
    ap.add_argument("--smoke", action="store_true", help="the smoke-test predictions (writes level_results_smoke.*)")
    ap.add_argument("--sources", type=parse_sources, default=None, metavar="'A B'", help="default: all")
    ap.add_argument("--orders", type=parse_sources, default=None, metavar="'original'",
                    help="option orders (original, shuf1; default: both)")
    ap.add_argument("--ks", type=parse_ks, default=[1, 3, 5, 10, 20], metavar="'1,3,5,10,20'",
                    help="hit@k cutoffs (default 1,3,5,10,20; a k above the longest list is dropped)")
    args = ap.parse_args()

    out = Path(args.run_dir).resolve()
    req_path = out / "requests.jsonl"
    if not req_path.is_file():
        sys.exit(f"STOPPED: {req_path} not found (is it a DM run folder?)")
    reqs = {r["request_id"]: r for r in map(json.loads, open(req_path, encoding="utf8"))}
    if not reqs or any("n_options" not in r for r in reqs.values()):
        sys.exit(f"STOPPED: {req_path} is empty or from the earlier top-k version; this reads whole-ranking runs")
    req_sha = hashlib.sha256(req_path.read_bytes()).hexdigest()
    for name, given, allowed in (("source", args.sources, SOURCES), ("order", args.orders, ORDERS)):
        bad = sorted(set(given or ()) - set(allowed))
        if bad:
            sys.exit(f"STOPPED: unknown {name}(s) {bad}; choose from {' '.join(allowed)}")
    sources = [s for s in SOURCES if not args.sources or s in args.sources]
    orders = [o for o in ORDERS if not args.orders or o in args.orders]
    longest = max(r["n_options"] for r in reqs.values())
    ks = [k for k in args.ks if k <= longest]
    if not ks:
        sys.exit(f"STOPPED: every --ks value is above {longest}, the longest list")
    suffix = "_smoke" if args.smoke else ""

    preds, selected, warnings = {}, {}, []
    for model in NAMES:
        path = out / f"predictions_{model}{suffix}.jsonl"
        if not path.exists():
            continue
        meta = path.with_name(path.name + ".meta.json")
        recorded = json.loads(meta.read_text()) if meta.exists() else {}
        if recorded.get("requests_sha256") != req_sha:
            warnings.append(f"skipped {path.name}: not made from this requests.jsonl"
                            + ("" if meta.exists() else f" ({meta.name} is missing)"))
            continue
        preds[model] = {p["request_id"]: p for p in lh_core.read_jsonl_readonly(path)[0] if p.get("status") == "ok"}
        selected[model] = {r["request_id"] for r in select_requests(list(reqs.values()), recorded.get("stride", 1),
                                                                   args.sources, args.orders)}
    if not preds:
        sys.exit(f"STOPPED: no {'smoke-test ' if args.smoke else ''}predictions made from this requests.jsonl in {out}")
    limits = {m: lh_core.MODELS_INFO[m]["max_options"] for m in preds}
    capped = {m: limits[m] for m in preds if limits[m] < longest}
    rankings = retriever_rankings(reqs.values())

    rows = []
    for source in sources:
        for order in orders:
            mine_all = [i for i, r in reqs.items() if r["source"] == source and r["order"] == order]
            if not mine_all:
                continue
            # the retriever: its own ranking of the source (the same for both orders), on the requests any model was
            # given (all of them, except in a smoke test)
            mine_all = [i for i in mine_all if any(i in selected[m] for m in preds)]
            if not mine_all:
                continue
            retr = {lv: {k: [] for k in ks} for lv in LEVELS}
            for i in mine_all:
                r = reqs[i]
                ranking = rankings[(r["entity_id"], r["source"])]
                for lv in LEVELS:
                    for k, v in hits(ranking, r["gt_code"], lv, ks).items():
                        retr[lv][k].append(v)
            # parity with decision_eval.py report: the retriever's code level from retriever_rank
            for k in ks:
                want = sum(reqs[i]["retriever_rank"] is not None and reqs[i]["retriever_rank"] <= k for i in mine_all)
                if sum(retr["code"][k]) != want:
                    sys.exit(f"STOPPED: {source} {order}: the retriever's code hit@{k} differs from retriever_rank; "
                             "report it as a bug")
            for lv in LEVELS:
                rows.append({"source": source, "order": order, "model": "Retriever", "level": lv, "n": len(mine_all),
                             "n_expected": len(mine_all),
                             **{f"hit@{k}": sum(retr[lv][k]) / len(mine_all) for k in ks}})
            for model, done in preds.items():
                mine = [i for i in mine_all if i in selected[model]]
                views = {i: model_view(reqs[i], capped[model], rankings) if model in capped else reqs[i] for i in mine}
                items = [(views[i], done[i]) for i in mine if i in done]
                if not items:
                    continue
                got = {lv: {k: [] for k in ks} for lv in LEVELS}
                for r, p in items:
                    order_codes = model_order(r, p)
                    for lv in LEVELS:
                        for k, v in hits(order_codes, r["gt_code"], lv, ks, capped.get(model)).items():
                            got[lv][k].append(v)
                ref = hit_metrics(items, ks, capped.get(model))   # decision_eval.py report's own numbers
                for k in ks:
                    mine_v = float("nan") if got["code"][k][0] is None else sum(got["code"][k]) / len(items)
                    theirs = ref[f"model_hit@{k}"]
                    if not ((math.isnan(mine_v) and math.isnan(theirs)) or abs(mine_v - theirs) < 1e-12):
                        sys.exit(f"STOPPED: {NAMES[model]} {source} {order}: code hit@{k} {mine_v} differs from "
                                 f"decision_eval.py report's {theirs}; report it as a bug")
                for lv in LEVELS:
                    rows.append({"source": source, "order": order, "model": NAMES[model], "level": lv, "n": len(items),
                                 "n_expected": len(mine),
                                 **{f"hit@{k}": (float("nan") if got[lv][k][0] is None else sum(got[lv][k]) / len(items))
                                    for k in ks}})
    if not rows:
        sys.exit("STOPPED: no requests for these sources and orders")
    short = sorted({r["model"] for r in rows if r["n"] < r["n_expected"]})
    if short:
        warnings.append(f"{', '.join(short)}: results for fewer requests than expected (see n). Its numbers are on the "
                        "requests it finished; the retriever's are on all of them (decision_eval.py report uses the "
                        "model's finished requests for the retriever too)")

    csv_path, md_path = out / f"level_results{suffix}.csv", out / f"level_tables{suffix}.md"
    with open(csv_path, "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: ("N/A" if isinstance(v, float) and math.isnan(v) else (f"{v:.4f}" if isinstance(v, float) else v))
                      for k, v in row.items()} for row in rows])
    md = [f"# hit@k by level: {out.name}{' (smoke)' if args.smoke else ''}\n",
          "*code* = the reference code is in the top k; *3-char* = a code with its first 3 characters is in the top k "
          "(J44.1 and J44.9 match); *chapter* = a code of its ICD-10 chapter is in the top k. The retriever uses its own "
          "order of the same list. *n* = entities with a result (of those expected). N/A = above the codes the model "
          "reads (MedDecider: the retriever's first 10).\n"]
    if warnings:
        md.append("**Warnings:**\n" + "\n".join(f"- {x}" for x in warnings) + "\n")
    head = ["Level", "Model", "n"] + [f"hit@{k}" for k in ks]
    for source in sources:
        for order in orders:
            part = [r for r in rows if r["source"] == source and r["order"] == order]
            if not part:
                continue
            md.append(f"## {source}, {order} order\n")
            md.append("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
            for lv in LEVELS:
                for r in (x for x in part if x["level"] == lv):
                    md.append(f"| {lv} | {r['model']} | {r['n']}/{r['n_expected']} | "
                              + " | ".join(f3(r[f'hit@{k}']) for k in ks) + " |")
            md.append("")
    md_path.write_text("\n".join(md) + "\n", encoding="utf8")
    print(f"saved {csv_path}")
    print(f"saved {md_path}")


if __name__ == "__main__":
    main()
