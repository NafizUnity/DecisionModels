#!/usr/bin/env python3
"""Accuracy at every level for a chain of hierarchical steps (hier_build.py), against stage 1.

  python3 hier_report.py --steps RUN_CH RUN_CAT RUN_CODE [--model DREX] [--sources "A B C"] [--out-dir DIR]
  python3 hier_report.py --steps RUN_SIB                   # a single step (e.g. arm B's code step)

For each source (original order) and each step, the DM's pick (its most likely option) is mapped up the ICD hierarchy
with the index the steps were built with: a category pick implies its chapter, a code pick its category and chapter.
Each row gives, over all entities:
  chapter / category / code   share of entities whose pick is right at that level (blank below the step's level)
  ceiling                     share whose reference was one of the step's options (earlier steps chose right)
  acc | reachable             accuracy at the step's own level among those entities (the step's own skill)
The stage-1 rows are the same measures for stage 1 itself: its top code, and the top group by summed probability
(what the steps' "Retriever" columns show). An entity counts only when every given step has an 'ok' prediction for
it; n says how many. Steps must come from the same stage-1 predictions and index (checked). Writes
<out-dir>/hier_steps.md and hier_steps.csv (default <last step>/hier_report_<UTC time>; a new folder each run).
Ids, codes and numbers only. Standard library only.
"""
import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402
from decision_eval import NAMES, SOURCES, sha  # noqa: E402
from hier_build import LEVELS, by_score, index_hierarchy, load_run, ranked_keys, stop  # noqa: E402
from run_decision_model import model_view, parse_sources, retriever_rankings  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", required=True, help="hier_build.py run folders (finished), coarse to fine")
    ap.add_argument("--model", default="DREX", type=str.upper, choices=list(lh_core.MODELS_INFO))
    ap.add_argument("--sources", type=parse_sources, default=None, metavar="'A B C'", help="default: the steps' sources")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    # ---- the steps -------------------------------------------------------------------------------------------------
    steps = []
    for d in args.steps:
        run = Path(d).resolve()
        meta, reqs, preds, _, psha = load_run(run, args.model)
        if meta.get("made_by") != "hier_build.py":
            stop(f"{run} is not a hier_build.py step")
        steps.append({"run": run, "meta": meta, "reqs": reqs, "preds": preds, "psha": psha, "level": meta["level"],
                      "rankings": retriever_rankings(reqs.values())})
    first = steps[0]["meta"]
    for st in steps[1:]:
        for k in ("stage1_predictions_sha256", "index_sha256", "stage1_model", "stage1_top"):
            if st["meta"].get(k) != first.get(k):
                stop(f"{st['run']} and {steps[0]['run']} differ in {k}: steps must share stage 1, the index and --stage1-top")
    if first.get("stage1_model") != args.model:
        stop(f"the steps were built on stage-1 {first.get('stage1_model')} predictions; use --model {first.get('stage1_model')}")
    for a, b in zip(steps, steps[1:]):
        if LEVELS.index(b["level"]) <= LEVELS.index(a["level"]):
            stop(f"give one step per level, coarse to fine ({a['level']} came before {b['level']})")
        prev = b["meta"].get("previous_step")
        if not isinstance(prev, dict) or Path(prev.get("run", "")).resolve() != a["run"]:
            stop(f"{b['run'].name} was not built from {a['run'].name} (its previous step: "
                 f"{prev['run'] if isinstance(prev, dict) else prev}); give one chain")
        if prev.get("predictions_sha256") != a["psha"]:
            stop(f"{a['run'].name}'s predictions changed after {b['run'].name} was built from them; rebuild the later steps")
    index = Path(first["index"])
    if not index.is_file() or sha(index) != first.get("index_sha256"):
        stop(f"the steps' index {index} is missing or has changed since they were built")
    chap_of, cat_of = index_hierarchy(index)[:2]
    hier = {c: (chap_of[c], cat_of[c]) for c in chap_of}

    # ---- stage 1 ---------------------------------------------------------------------------------------------------
    s1 = Path(first["stage1_run"])
    _, reqs1, preds1, _, psha1 = load_run(s1, args.model)
    if psha1 != first["stage1_predictions_sha256"]:
        stop(f"the stage-1 predictions in {s1} have changed since the steps were built")
    rankings1 = retriever_rankings(reqs1.values())
    limit = lh_core.MODELS_INFO[args.model]["max_options"]
    top_k = first.get("stage1_top")   # the steps used only stage 1's top K codes (None: the whole list)

    common = set.intersection(*(set(st["meta"]["sources"]) for st in steps))
    if args.sources:
        bad = sorted(set(args.sources) - common)
        if bad:
            stop(f"source(s) {bad} are not in every step (they share {' '.join(sorted(common)) or 'none'})")
    sources = [s for s in SOURCES if s in common and (not args.sources or s in args.sources)]
    if not sources:
        stop("the steps share no source")

    chapter_of_cat = {}
    for ch, c3 in hier.values():
        chapter_of_cat.setdefault(c3, ch)

    def levels_of_pick(level, key):
        """{level: key} for the pick and every coarser level it implies."""
        if level == "chapter":
            return {"chapter": key}
        if level == "category":
            return {"category": key, "chapter": chapter_of_cat.get(key)}
        ch, c3 = hier.get(key, (None, None))
        return {"code": key, "category": c3, "chapter": ch}

    rows, md = [], []
    for s in sources:
        ents = sorted({r["entity_id"] for r in reqs1.values() if r["source"] == s and r["order"] == "original"},
                      key=lambda x: (len(x), x))
        done = [e for e in ents if f"{e}|{s}|original" in preds1
                and all(f"{e}|{s}|original" in st["preds"] for st in steps)]
        n = len(done)
        if not n:
            continue
        truth = {}
        for e in done:
            gt = reqs1[f"{e}|{s}|original"]["gt_code"]
            ch, c3 = hier.get(gt, (None, None))
            truth[e] = {"code": gt, "category": c3, "chapter": ch}
        table = []
        # stage 1: its top code, and the top group by summed probability
        tops, summed, summed_k = ({lv: 0 for lv in LEVELS} for _ in range(3))
        in_k = 0
        for e in done:
            r1 = reqs1[f"{e}|{s}|original"]
            p1 = preds1[f"{e}|{s}|original"]
            view = model_view(r1, limit, rankings1) if r1["n_options"] > limit else r1
            order1 = ranked_keys(view, p1)
            pick = levels_of_pick("code", order1[0])
            for lv in LEVELS:
                tops[lv] += pick[lv] is not None and pick[lv] == truth[e][lv]
            in_k += bool(top_k) and truth[e]["code"] in order1[:top_k]
            for lv, f in (("chapter", lambda c: hier.get(c, (None, None))[0]),
                          ("category", lambda c: hier.get(c, (None, None))[1]), ("code", lambda c: c)):
                g = by_score(order1, p1["probabilities"], f)
                summed[lv] += bool(g) and g[0] == truth[e][lv]
                if top_k:
                    g = by_score(order1[:top_k], p1["probabilities"], f)
                    summed_k[lv] += bool(g) and g[0] == truth[e][lv]
        table.append({"row": f"stage 1: {NAMES[args.model]}'s top code", **{lv: tops[lv] / n for lv in LEVELS},
                      "ceiling": None, "acc_reachable": None})
        table.append({"row": "stage 1: top group by summed probability", **{lv: summed[lv] / n for lv in LEVELS},
                      "ceiling": None, "acc_reachable": None})
        if top_k:
            table.append({"row": f"stage 1: top group by summed probability over its top {top_k} codes",
                          **{lv: summed_k[lv] / n for lv in LEVELS}, "ceiling": in_k / n, "acc_reachable": None})
        for st in steps:
            lv0 = st["level"]
            right = {lv: 0 for lv in LEVELS}
            reach = own = 0
            for e in done:
                r = st["reqs"][f"{e}|{s}|original"]
                v = model_view(r, limit, st["rankings"]) if r["n_options"] > limit else r
                pick = levels_of_pick(lv0, ranked_keys(v, st["preds"][f"{e}|{s}|original"])[0])
                for lv in pick:
                    right[lv] += pick[lv] is not None and pick[lv] == truth[e][lv]
                if v["answerable"]:   # the reference was an option the model read
                    reach += 1
                    own += pick[lv0] == truth[e][lv0]
            label = f"step: {lv0} ({st['run'].name})"
            table.append({"row": label, **{lv: (right[lv] / n if LEVELS.index(lv) <= LEVELS.index(lv0) else None)
                                           for lv in LEVELS},
                          "ceiling": reach / n, "acc_reachable": own / reach if reach else None})
        for t in table:
            rows.append({"source": s, "n": n, "n_expected": len(ents), **t})
        md.append(f"## {s} (n = {n} of {len(ents)})\n")
        md.append("| | chapter | category | code | ceiling | acc \\| reachable |\n|---|---|---|---|---|---|")
        f3 = lambda x: "" if x is None else f"{x:.3f}"  # noqa: E731
        for t in table:
            md.append(f"| {t['row']} | {f3(t['chapter'])} | {f3(t['category'])} | {f3(t['code'])} | "
                      f"{f3(t['ceiling'])} | {f3(t['acc_reachable'])} |")
        md.append("")
    if not rows:
        stop("no entity has an 'ok' prediction in every step")

    out = Path(args.out_dir).resolve() if args.out_dir else \
        steps[-1]["run"] / f"hier_report_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if out.exists() and any(out.iterdir()):
        stop(f"{out} is not empty; choose another --out-dir")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "hier_steps.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: ("" if v is None else f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()}
                     for r in rows])
    head = [f"# Hierarchical steps: accuracy at every level ({NAMES[args.model]})\n",
            f"Stage 1: `{s1}`. Steps: " + ", ".join(f"`{st['run'].name}` ({st['level']})" for st in steps) + ".\n",
            "Each cell is the share of all entities whose pick is right at that level (a category pick implies its "
            "chapter, a code pick its category and chapter); blank = below the step's level. *ceiling* = the reference "
            "was one of the step's options; *acc | reachable* = the step's accuracy at its own level among those. "
            "Stage-1 rows: its top code, and the top chapter / category / code by summed probability"
            + (f" (over its whole list, and over its top {top_k} codes, which the steps used; that row's ceiling = the "
               f"reference code is among those {top_k})" if top_k else "") + ". Original order.\n"]
    (out / "hier_steps.md").write_text("\n".join(head + md) + "\n", encoding="utf8")
    print(f"saved {out / 'hier_steps.md'}")
    print(f"saved {out / 'hier_steps.csv'}")


if __name__ == "__main__":
    main()
