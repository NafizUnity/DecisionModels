#!/usr/bin/env python3
"""DM runs compared entity by entity with a base run, and simple combinations of the two (no LLM).

  python3 dm_compare.py --base RUN1 [--base-model DREX] --other RUN1:MEDDECIDER31 --other RUN_B:DREX \
      [--sources "A B C"] [--folds 5] [--seed 0] [--out-dir DIR]

--base is a finished code-level DM run (e.g. stage 1); each --other is FOLDER:MODEL, a finished code-level run of the
same entities: another model in the same folder, a stage-2 run (stage2_rankings.py), or a code-level hier_build.py
step. Per source (original order), on the entities both have an 'ok' prediction for:

  base / other         top-1 accuracy (the most likely code; ties to the earlier shown option)
  fixed / broke        other right and base wrong / the reverse; p = exact McNemar test
  either right         base or other right: the most any choice between them can reach
  mean (w=0.5)         codes scored by 0.5 x base + 0.5 x other probability (0 for a code a run did not see)
  mean (w chosen)      the same with the weight w in 0, 0.1, ..., 1 chosen on the other folds
  gate (top-1 / margin) base's code when its top probability (or top minus second) is at least a threshold chosen
                       on the other folds, else the other's code
Folds group whole notes (note_id; the entity when there is none), so no note is in both parts. Writes
<out-dir>/dm_compare.md and dm_compare.csv (default <base>/dm_compare_<UTC time>; a new folder each run). Ids, codes
and numbers only. Standard library only.
"""
import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402
from decision_eval import NAMES, SOURCES  # noqa: E402
from failure_analysis import gate_cv, mcnemar, note_folds  # noqa: E402
from hier_build import load_preds, load_run, ranked_keys, stop  # noqa: E402
from run_decision_model import model_view, parse_sources, retriever_rankings  # noqa: E402

WEIGHTS = [i / 10 for i in range(11)]


def load(folder, model, same=None):
    """A code-level run; `same` = an already loaded run of the same folder (its requests are reused)."""
    run = Path(folder).resolve()
    if same is not None and same["run"] == run:
        preds, psha = load_preds(run, model, same["req_sha"])
        return {**same, "model": model, "preds": preds, "psha": psha,
                "limit": lh_core.MODELS_INFO[model]["max_options"]}
    meta, reqs, preds, req_sha, psha = load_run(run, model)
    if meta.get("made_by") == "hier_build.py" and meta.get("level") != "code":
        stop(f"{run} is a {meta.get('level')}-level step; only code-level runs can be compared")
    orig = {}
    for r in reqs.values():
        if r["order"] == "original":
            orig.setdefault(r["source"], []).append(r["entity_id"])
    return {"run": run, "model": model, "meta": meta, "reqs": reqs, "preds": preds, "psha": psha, "req_sha": req_sha,
            "orig": orig, "rankings": retriever_rankings(reqs.values()),
            "limit": lh_core.MODELS_INFO[model]["max_options"]}


def scored(R, rid):
    """(codes in the model's order, {code: probability}) for one request, as the model read it."""
    r = R["reqs"][rid]
    v = model_view(r, R["limit"], R["rankings"]) if r["n_options"] > R["limit"] else r
    p = R["preds"][rid]
    return ranked_keys(v, p), p["probabilities"]


def fuse(w, ob, pb, oo, po):
    """The code with the highest w*base + (1-w)*other probability. Ties go to the order of the run with the larger
    weight (base when w >= 0.5), then the other's, so w=1 gives the base's pick and w=0 the other's."""
    first, second = (ob, oo) if w >= 0.5 else (oo, ob)
    pos = {c: i for i, c in enumerate(first)}
    pos.update({c: len(first) + i for i, c in enumerate(second) if c not in pos})
    return max(pos, key=lambda c: (w * pb.get(c, 0.0) + (1 - w) * po.get(c, 0.0), -pos[c]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the base run folder (e.g. stage 1)")
    ap.add_argument("--base-model", default="DREX", type=str.upper, choices=list(lh_core.MODELS_INFO))
    ap.add_argument("--other", action="append", required=True, metavar="FOLDER:MODEL",
                    help="a run to compare (repeat for several)")
    ap.add_argument("--sources", type=parse_sources, default=None, metavar="'A B C'",
                    help="default: the sources with base predictions")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if args.folds < 2:
        stop("--folds must be 2 or more")

    base = load(args.base, args.base_model)
    others = []
    for spec in args.other:
        folder, sep, model = spec.rpartition(":")
        if not sep or not folder or model.upper() not in lh_core.MODELS_INFO:
            stop(f"--other {spec!r} must be FOLDER:MODEL with MODEL one of {' '.join(lh_core.MODELS_INFO)}")
        o = load(folder, model.upper(), same=base)
        if o["run"] == base["run"] and o["model"] == base["model"]:
            stop(f"--other {spec} is the base run itself")
        others.append(o)

    have = {r["source"] for r in base["reqs"].values() if r["order"] == "original" and r["request_id"] in base["preds"]}
    if args.sources:
        bad = sorted(set(args.sources) - set(SOURCES))
        if bad:
            stop(f"unknown source(s) {bad}")
        lacking = sorted(set(args.sources) - have)
        if lacking:
            stop(f"the base run has no original-order predictions for {lacking}")
        sources = [s for s in SOURCES if s in args.sources]
    else:
        sources = [s for s in SOURCES if s in have]
    if not sources:
        stop("the base run has no original-order predictions")

    def note_key(r):
        nid = r.get("note_id")
        return ("note", str(nid)) if nid not in (None, "") else ("entity", r["entity_id"])
    note_of = {}
    for r in base["reqs"].values():
        if r["order"] == "original":
            k = note_key(r)
            if note_of.setdefault(r["entity_id"], k) != k:
                stop(f"entity {r['entity_id']} has two note ids in {base['run']}")
    fold_of_all = note_folds(note_of, args.folds, args.seed)   # one split for every row

    rows, skipped = [], []
    for s in sources:
        for o in others:
            ents = sorted({e for e in base["orig"].get(s, []) if f"{e}|{s}|original" in base["preds"]
                           and f"{e}|{s}|original" in o["preds"]}, key=lambda x: (len(x), x))
            n_base = len(base["orig"].get(s, []))
            if not ents:
                if args.sources:
                    stop(f"{o['run'].name}:{o['model']} has no original-order predictions for {s} (given in --sources)")
                skipped.append(f"{s} vs {o['run'].name}:{NAMES[o['model']]}")
                continue
            gt, ob, pb, oo, po = {}, {}, {}, {}, {}
            for e in ents:
                rid = f"{e}|{s}|original"
                rb, ro = base["reqs"][rid], o["reqs"].get(rid)
                if ro is None or ro["gt_code"] != rb["gt_code"] or \
                        list(ro.get("ground_truth_codes") or []) != list(rb.get("ground_truth_codes") or []) or \
                        any(k in ro and k in rb and ro[k] != rb[k] for k in ("note_id", "start", "end")):
                    stop(f"{rid}: the two runs disagree on the entity (reference code, ground truth or note link); "
                         "are they built from the same input file?")
                gt[e] = rb["gt_code"]
                ob[e], pb[e] = scored(base, rid)
                oo[e], po[e] = scored(o, rid)
            n = len(ents)
            b_right = {e: ob[e][0] == gt[e] for e in ents}
            o_right = {e: oo[e][0] == gt[e] for e in ents}
            conf_top = {e: pb[e][ob[e][0]] for e in ents}
            conf_margin = {e: pb[e][ob[e][0]] - (pb[e][ob[e][1]] if len(ob[e]) > 1 else 0.0) for e in ents}
            fixed = sum(o_right[e] and not b_right[e] for e in ents)
            broke = sum(b_right[e] and not o_right[e] for e in ents)
            fold_of = {e: fold_of_all[e] for e in ents}

            def summary(right):
                f_, b_ = (sum(right[e] and not b_right[e] for e in ents), sum(b_right[e] and not right[e] for e in ents))
                return sum(right.values()) / n, f_, b_, mcnemar(f_, b_)

            fused = {w: {e: fuse(w, ob[e], pb[e], oo[e], po[e]) == gt[e] for e in ents} for w in WEIGHTS}
            cv_w, w_chosen = {}, []
            for f in range(args.folds):
                train = [e for e in ents if fold_of[e] != f]
                test = [e for e in ents if fold_of[e] == f]
                if not test:
                    continue
                # most right on the other folds; a tie goes to the larger base weight (closer to the base alone)
                w = max(WEIGHTS, key=lambda x: (sum(fused[x][e] for e in train), x))
                w_chosen.append(w)
                cv_w.update({e: fused[w][e] for e in test})
            gates = {}
            for name, conf in (("gate (top-1)", conf_top), ("gate (margin)", conf_margin)):
                right, override, ts = gate_cv(ents, conf, b_right, o_right, fold_of, args.folds)
                gates[name] = (right, sum(override.values()) / n)
            either = sum(b_right[e] or o_right[e] for e in ents) / n
            label = f"{o['run'].name}:{NAMES[o['model']]}"
            line = {"source": s, "other": label, "n": n, "n_base": n_base,
                    "base": sum(b_right.values()) / n, "other_acc": sum(o_right.values()) / n,
                    "fixed": fixed, "broke": broke, "p_other_vs_base": mcnemar(fixed, broke), "either_right": either}
            for name, right in (("mean w=0.5", fused[0.5]), ("mean w chosen", cv_w)):
                acc, f_, b_, p = summary(right)
                line.update({f"{name}": acc, f"{name} fixed": f_, f"{name} broke": b_, f"{name} p": p})
            line["weights chosen"] = " ".join(f"{w:g}" for w in w_chosen)
            for name, (right, share) in gates.items():
                acc, f_, b_, p = summary(right)
                line.update({name: acc, f"{name} fixed": f_, f"{name} broke": b_, f"{name} p": p,
                             f"{name} overridden": share})
            rows.append(line)
    if not rows:
        stop("nothing to compare")

    out = Path(args.out_dir).resolve() if args.out_dir else \
        base["run"] / f"dm_compare_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if out.exists() and any(out.iterdir()):
        stop(f"{out} is not empty; choose another --out-dir")
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "dm_compare.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    fp = lambda x: "<0.001" if x < 0.001 else f"{x:.3f}"  # noqa: E731
    md = [f"# DM runs against `{base['run'].name}` ({NAMES[base['model']]}), original order\n",
          f"Base: `{base['run']}`. Folds: {args.folds}, grouped by note, seed {args.seed}. Accuracy = top-1 over the "
          "entities both runs have a prediction for (n). *+fixed / -broke* = right where the base is wrong / the "
          "reverse; p = exact McNemar test against the base. *Either right* = the most any choice between the two can "
          "reach. *mean* = codes scored by w x base + (1-w) x other probability; *gate* = base's code unless its "
          "confidence is below a threshold chosen on the other folds. *overridden* = share of entities given the other's "
          "code.\n"]
    if skipped:
        md.append("Not compared (the other run has no predictions for that source): " + "; ".join(skipped) + ".\n")
        print("not compared (no predictions): " + "; ".join(skipped))
    md.append("| source | other | n | base | other | +fixed -broke (p) | either right | mean w=0.5 | mean w chosen "
              "| gate top-1 (overridden) | gate margin (overridden) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        md.append(f"| {r['source']} | {r['other']} | {r['n']}/{r['n_base']} | {f3(r['base'])} | {f3(r['other_acc'])} | "
                  f"+{r['fixed']} -{r['broke']} ({fp(r['p_other_vs_base'])}) | {f3(r['either_right'])} | "
                  f"{f3(r['mean w=0.5'])} ({fp(r['mean w=0.5 p'])}) | {f3(r['mean w chosen'])} ({fp(r['mean w chosen p'])}; "
                  f"w {r['weights chosen']}) | {f3(r['gate (top-1)'])} ({fp(r['gate (top-1) p'])}; "
                  f"{r['gate (top-1) overridden']:.1%}) | {f3(r['gate (margin)'])} ({fp(r['gate (margin) p'])}; "
                  f"{r['gate (margin) overridden']:.1%}) |")
    (out / "dm_compare.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print(f"saved {out / 'dm_compare.md'}")
    print(f"saved {out / 'dm_compare.csv'}")


if __name__ == "__main__":
    main()
