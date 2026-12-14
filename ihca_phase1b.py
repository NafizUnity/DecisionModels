#!/usr/bin/env python3
"""IH-CA ranker, Phase 1B: diagnostics and ablations of Experiment 1 (why did R3/R1 at K = 5 beat Drex?). Reads the
frozen Phase 1 export and fit; writes only to a new folder <export-dir>/phase1b_<UTC>/; never changes Phase 1 outputs.
No new Drex inference, no new models: the same conditional logit, scaling, penalty grid, inner selection and optimizer
as ihca_ranker.py (imported, not copied).

  ~/DecisionModels/miniforge3/envs/realdata-drex/bin/python ihca_phase1b.py \
      --export-dir RESULTS/gemini500/ihca_ranker_<export time> [--fit-dir <that export>/fit_<fit time>]

Sections (report.md):
  1  retrieval-feature ablation at K = 5 on the frozen folds (paired against Drex and against R1)
  2  residual errors of Drex, R1 K5, R3 K5 and R1 K20 (exploratory), with the error-state transition matrices
  3  outer fold 0 against folds 1-4, with a null from random balanced note partitions (descriptors only)
  4  oracle diagnostics for Drex, R1 K5 and R3 K5 on pools of 5, 10, 20 and the full list (not achievable results)
  5  the two definitions of "repeated within a note" (307 vs 74) and how often reranking reverses Drex's order
  6  robustness: R1 K5 and R3 K5 refitted on 20 predefined alternative balanced note assignments (exploratory)
First it refits R1 K5, R3 K5 and R1 K20 on the frozen folds and stops unless every out-of-fold pick equals Phase 1's.

Outputs (on the server; ids and codes, never text): summary.json, report.md, ablation_mentions.csv,
ablation_candidates.csv, ablation_coefficients.csv, residual_mentions.csv, robustness_mentions.csv,
folds_alternative.json. Entity text and note text are read only to count lengths and repeats; they are never written.
The console gets counts only.
"""
import argparse
import collections
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ihca_ranker as R  # noqa: E402

K_ABL = 5
ABLATION = (("Drex", ()), ("Drex+RRF", (0, 1)), ("Drex+CSV", (0, 2)), ("Drex+FSN", (0, 3)), ("Drex+SYN", (0, 4)),
            ("Drex+FSN+SYN", (0, 3, 4)), ("Drex+CSV+FSN+SYN", (0, 2, 3, 4)), ("R1", (0, 1, 2, 3, 4)),
            ("R1-SYN", (0, 1, 2, 3)), ("R1-FSN", (0, 1, 2, 4)), ("R1-CSV", (0, 1, 3, 4)), ("R1-RRF", (0, 2, 3, 4)))
R1_COLS, R3_COLS = (0, 1, 2, 3, 4), tuple(range(9))
SYSTEMS = (("Drex", None, None), ("R1 K5", R1_COLS, 5), ("R3 K5", R3_COLS, 5), ("R1 K20", R1_COLS, 20))
PHASE1 = {"R1 K5": ("R1", 5), "R3 K5": ("R3", 5), "R1 K20": ("R1", 20)}
SOURCES = ("rrf", "csv", "fsn", "syn")
RAW = {"csv": "csv_dense", "fsn": "snomed_fsn", "syn": "snomed_syn"}
STATES = ("correct", "sibling (same category)", "same chapter, other category", "other chapter")
RANK_BUCKETS = (("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-5", 4, 5), ("6-10", 6, 10), ("11-20", 11, 20),
                ("21-255", 21, 10 ** 6), ("not in list", 0, 0))
NOTE_BUCKETS = ((1, 5), (6, 10), (11, 20), (21, 10 ** 6))
POOLS = (5, 10, 20, None)                    # None = the whole list Drex read
ALT_SEEDS = tuple(range(1, 21))              # predefined before any Phase 1B result
NULL_PARTITIONS, NULL_SEED = 1000, 20261215


def stop(msg):
    sys.exit(f"STOPPED: {msg}")


def balanced_random(sizes, k, rng):
    """{group: fold}: groups in a seeded random order, each to the fold with the fewest mentions (ties: lower fold)."""
    order = sorted(sizes)
    rng.shuffle(order)
    load, out = [0] * k, {}
    for g in order:
        f = min(range(k), key=lambda i: (load[i], i))
        load[f] += sizes[g]
        out[g] = f
    return out


# ----------------------------------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------------------------------
def load(args, np):
    from decision_eval import load_notes
    from drex_errors import chapter
    from ihca_audit import load_run, ranking, sha

    exp = Path(args.export_dir)
    meta = json.loads((exp / "export_meta.json").read_text())
    folds = json.loads((exp / "folds.json").read_text())
    if args.fit_dir:
        fit_dir = Path(args.fit_dir)
    else:
        fits = sorted(p for p in exp.glob("fit_*") if p.is_dir())
        if len(fits) != 1:
            stop(f"{len(fits)} fit_* folders in {exp}; give --fit-dir")
        fit_dir = fits[0]
    if not (fit_dir / "oof_mentions.csv").is_file():
        stop(f"{fit_dir} has no oof_mentions.csv")

    cases = collections.defaultdict(list)
    with open(exp / "candidates.csv", encoding="utf8", newline="") as fh:
        for r in csv.DictReader(fh):
            cases[r["case_id"]].append(r)
    ids = sorted(cases)
    for c in ids:
        cases[c].sort(key=lambda r: int(r["drex_rank"]))
    first = [cases[c][0] for c in ids]

    W = load_run(meta["win_run"], meta["source"], meta["order"], meta["dm"])
    if sha(W["run"] / "requests.jsonl") != meta["win_requests_sha256"] or \
            sha(W["run"] / f"predictions_{meta['dm']}.jsonl") != meta["win_predictions_sha256"]:
        stop("the window run changed since the Phase 1 export")
    b = W["build"]
    for key, skey in (("src", "src_sha256"), ("notes", "notes_sha256")):
        if not b.get(key) or not Path(b[key]).is_file() or sha(b[key]) != meta[skey]:
            stop(f"the {key} file changed or is missing since the Phase 1 export")
    data = {str(d["entity_id"]): d for d in json.load(open(b["src"], encoding="utf8"))}
    notes = load_notes(b["notes"])

    n = len(ids)
    D = {"ids": ids, "n": n, "meta": meta, "folds": folds, "fit_dir": fit_dir, "exp": exp, "chapter": chapter}
    D["gold"] = np.array([r["gold"] for r in first])
    D["group"] = [r["group_id"] for r in first]
    D["batch"] = np.array([r["batch_id"] or "(none)" for r in first])
    D["changed"] = np.array([int(r["changed"]) for r in first])
    D["g_unspec"] = np.array([int(r["gold_unspecified"]) for r in first])
    D["g_rank"] = np.array([int(r["gold_rank"]) for r in first])
    D["p1"] = np.array([float(r["drex_p1"]) for r in first])
    D["repeat"] = np.array([int(r["entity_repeat"]) for r in first])
    D["repeat_note"] = np.array([int(r["entity_repeat_note"]) for r in first])
    D["codes20"] = np.array([[r["code"] for r in cases[c]] for c in ids])
    D["num"] = {k: np.array([[float(r[k]) for r in cases[c]] for c in ids]) for k in
                ("p500", "p0", "rrf_rank", "csv_rank", "fsn_rank", "syn_rank", "unspecified")}
    squash = lambda t: " ".join((t or "").lower().split())    # noqa: E731
    full, srank, own1, ent_key, span_rep, note_chars = [], [], [], [], [], {}
    for i, e in enumerate(ids):
        r, p = W["by_entity"][e]
        if p is None or e not in data:
            stop("a mention of the export is missing from the window run or the entity file")
        order = ranking(r, p)
        if order[:R.KMAX] != list(D["codes20"][i]) or r["gt_code"] != D["gold"][i]:
            stop("the window run's ranking differs from candidates.csv")
        full.append(order)
        d = data[e]
        pos = {"rrf": {c: j for j, c in enumerate(r["codes"], 1)}}
        for s, src in RAW.items():
            pos[s] = {c: j for j, c in enumerate(d["rankings"].get(src) or [], 1)}
        srank.append(pos)
        own1.append({"rrf": r["codes"][0], **{s: (d["rankings"].get(RAW[s]) or [None])[0] for s in RAW}})
        ent_key.append(squash(d["entity_text"]))
        nid = str(r.get("note_id"))
        note = notes.get(nid)
        if note is not None:
            note_chars[nid] = len(note)
            s0, s1 = r.get("start"), r.get("end")
            span = note[s0:s1] if isinstance(s0, int) and isinstance(s1, int) else ""
            span_rep.append(int(bool(span) and note.lower().count(span.lower()) > 1))
        else:
            span_rep.append(0)
    D["full"], D["srank"], D["own1"] = full, srank, own1
    D["ent_key"] = ent_key                            # in memory only
    D["span_repeat"] = np.array(span_rep)
    D["note_chars"] = note_chars
    D["notes_missing"] = sum(1 for g in set(D["group"]) if g not in note_chars)
    return D


def features(np, D, K):
    """X [n, K, 9], offset and target as in ihca_ranker.cmd_fit."""
    num, codes = D["num"], D["codes20"][:, :K]
    y = np.array([list(row).index(g) if g in row else -1 for row, g in zip(codes, D["gold"])])
    p500, p0 = num["p500"][:, :K], num["p0"][:, :K]
    off = np.log(np.maximum(p500, R.EPS))
    shift = np.clip(np.log(np.maximum(p0, R.EPS)) - off, -6, 6)
    un = num["unspecified"][:, :K]
    X = np.stack([off] + [1 / np.sqrt(num[k][:, :K]) for k in ("rrf_rank", "csv_rank", "fsn_rank", "syn_rank")]
                 + [shift, un, un * shift, D["changed"][:, None] * shift], axis=2)
    return {"X": X, "off": off, "y": y, "codes": codes}


def fit(np, D, F, cols, K, folds):
    f = F[K]
    d = len(cols)
    X = f["X"][:, :, list(cols)] if d else f["X"]
    pick, scores, outer, info = R.run_model(np, X, f["off"], f["y"], D["group"], folds, d, True, D["changed"])
    n = D["n"]
    new = f["codes"][np.arange(n), pick]
    order = np.argsort(-scores, axis=1, kind="stable")
    ranked = [[f["codes"][i, j] for j in order[i]] + D["full"][i][K:] for i in range(n)]
    y = f["y"]
    new_rank = np.where(y >= 0, np.array([list(o).index(t) + 1 if t >= 0 else 0 for o, t in zip(order, y)]),
                        D["g_rank"])
    return {"pick": pick, "new": new, "scores": scores, "outer": outer, "info": info, "ranked": ranked,
            "new_rank": new_rank, "cols": cols, "K": K, "order": order}


# ----------------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------------
def state(D, a, g):
    """0 correct, 1 same category, 2 same chapter other category, 3 other chapter (or no chapter)."""
    if a == g:
        return 0
    if a[:3] == g[:3]:
        return 1
    ca, cg = D["chapter"](a), D["chapter"](g)
    return 2 if ca is not None and ca == cg else 3


def pref(D, i, pool, s):
    """Source s's preferred code among pool (its best rank; None if every code is absent from its list)."""
    pos = D["srank"][i][s]
    best = min(pool, key=lambda c: (pos.get(c, 501), pool.index(c)))
    return best if pos.get(best, 501) <= 500 else None


class Boot:
    def __init__(self, np, group):
        self.np = np
        u, self.gid = np.unique(np.array(group), return_inverse=True)
        self.sizes = np.bincount(self.gid)
        rng = np.random.default_rng(R.SEED)
        self.boot = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=R.BOOT)

    def stats(self, delta):
        np = self.np
        net_g = np.bincount(self.gid, weights=delta, minlength=len(self.sizes))
        draws = 100 * (self.boot @ net_g) / (self.boot @ self.sizes)
        best = int(np.argmax(net_g))
        return {"ci_pp": [round(float(x), 2) for x in np.percentile(draws, [2.5, 97.5])],
                "groups_positive": int((net_g > 0).sum()), "groups_negative": int((net_g < 0).sum()),
                "net_without_best_group": int(net_g.sum() - net_g[best])}


def paired(np, boot, right, base):
    delta = right.astype(int) - base.astype(int)
    fix, brk = int(((delta == 1)).sum()), int((delta == -1).sum())
    return {"fixed": fix, "broken": brk, "net": fix - brk, "delta_pp": round(100 * delta.mean(), 2), **boot.stats(delta)}


def tr(right, base, mask):
    return {"n": int(mask.sum()), "base": int((base & mask).sum()), "new": int((right & mask).sum()),
            "fixed": int((mask & ~base & right).sum()), "broken": int((mask & base & ~right).sum())}


# ----------------------------------------------------------------------------------------------------------------------
# sections
# ----------------------------------------------------------------------------------------------------------------------
def section_ablation(np, D, F, boot, out, fits):
    base = D["codes20"][:, 0] == D["gold"]
    res, done = {}, {}
    r1 = fits["R1 K5"]["new"] == D["gold"]
    mfh = open(out / "ablation_mentions.csv", "w", newline="", encoding="utf8")
    cfh = open(out / "ablation_candidates.csv", "w", newline="", encoding="utf8")
    kfh = open(out / "ablation_coefficients.csv", "w", newline="", encoding="utf8")
    mw, cw, kw = csv.writer(mfh), csv.writer(cfh), csv.writer(kfh)
    mw.writerow(["config", "K", "case_id", "fold", "gold", "drex_pick", "new_pick", "gold_rank_after"])
    cw.writerow(["config", "K", "case_id", "drex_rank", "code", "score", "new_rank"])
    kw.writerow(["config", "K", "fold", "penalty", "feature", "w_std", "w_raw", "iterations", "converged", "at_floor"])
    for name, cols in ABLATION:
        if cols in done:
            res[name] = dict(res[done[cols]], same_as=done[cols])
            continue
        t0 = time.time()
        m = fits["R1 K5"] if cols == R1_COLS else fit(np, D, F, cols, K_ABL, D["folds"])
        right = m["new"] == D["gold"]
        r = {"columns": [R.FEATURES[j] for j in cols], "correct": int(right.sum()),
             "vs_drex": paired(np, boot, right, base), "vs_r1": paired(np, boot, right, r1),
             "changes": int((m["pick"] != 0).sum()),
             "by_fold": {str(f): tr(right, base, m["outer"] == f) for f in range(R.N_OUTER)}}
        if m["info"]:
            Wm = np.array([f["w_std"] for f in m["info"]])
            r["penalties_by_fold"] = [f["penalty"] for f in m["info"]]
            r["coefficients"] = {R.FEATURES[c]: {"mean": round(float(Wm[:, j].mean()), 3), "sd": round(float(Wm[:, j].std()), 3),
                                                 "same_sign_folds": int(max((Wm[:, j] > 0).sum(), (Wm[:, j] < 0).sum()))}
                                 for j, c in enumerate(cols)}
            r["optimizer"] = {"final_not_converged": sum(not f["converged"] for f in m["info"]),
                              "inner_not_converged": sum(f["inner_fits_not_converged"] for f in m["info"])}
            if r["optimizer"]["final_not_converged"] or r["optimizer"]["inner_not_converged"]:
                print(f"WARNING: {name}: fits did not converge {r['optimizer']}")
            for f in m["info"]:
                for j, c in enumerate(cols):
                    kw.writerow([name, K_ABL, f["fold"], f["penalty"], R.FEATURES[c], repr(f["w_std"][j]),
                                 repr(f["w_raw"][j]), f["iterations"], f["converged"], f["at_floor"]])
        for i in range(D["n"]):
            mw.writerow([name, K_ABL, D["ids"][i], int(m["outer"][i]), D["gold"][i], D["codes20"][i, 0], m["new"][i],
                         int(m["new_rank"][i])])
            rk = {int(t): q + 1 for q, t in enumerate(m["order"][i])}
            for j in range(K_ABL):
                cw.writerow([name, K_ABL, D["ids"][i], j + 1, D["codes20"][i, j], repr(float(m["scores"][i, j])), rk[j]])
        res[name] = r
        done[cols] = name
        print(f"ablation {name:<17} correct {r['correct']} net vs Drex {r['vs_drex']['net']:+d} vs R1 {r['vs_r1']['net']:+d} "
              f"({time.time() - t0:.1f}s)", flush=True)
    mfh.close(); cfh.close(); kfh.close()
    return res


def section_residual(np, D, fits, out):
    n, gold = D["n"], D["gold"]
    base = D["codes20"][:, 0] == gold
    sys_ = {"Drex": {"new": D["codes20"][:, 0], "new_rank": D["g_rank"], "K": None}}
    for name in ("R1 K5", "R3 K5", "R1 K20"):
        sys_[name] = fits[name]
    prefs = {p: [{s: pref(D, i, list(D["codes20"][i, :p]), s) for s in SOURCES} for i in range(n)] for p in (5, 20)}
    note_size = collections.Counter(D["group"])
    group = np.array(D["group"])
    res = {}
    states = {}
    for name, m in sys_.items():
        new, nr = m["new"], m["new_rank"]
        right = new == gold
        st = np.array([state(D, a, g) for a, g in zip(new, gold)])
        states[name] = st
        err = ~right
        pool = m["K"] or 255
        r = {"correct": int(right.sum()), "errors": int(err.sum()),
             "reference_rank": {lab: int(((nr >= lo) & (nr <= hi)).sum()) if lo else int((nr == 0).sum())
                                for lab, lo, hi in RANK_BUCKETS},
             "error_states": {STATES[k]: int((st == k).sum()) for k in (1, 2, 3)},
             "errors_reference_outside_pool": int((err & ((D["g_rank"] == 0) | (D["g_rank"] > pool))).sum()),
             "by_reference": {"unspecified": tr(right, base, D["g_unspec"] == 1), "specific": tr(right, base, D["g_unspec"] == 0)},
             "by_confidence": {f"[{lo},{min(hi, 1)})": tr(right, base, (D["p1"] >= lo) & (D["p1"] < hi)) for lo, hi in R.BANDS},
             "by_expansion": {"expanded": tr(right, base, D["changed"] == 1), "unchanged": tr(right, base, D["changed"] == 0)},
             "by_repetition": {"entity unique in dataset": tr(right, base, D["repeat"] == 1),
                               "entity repeated in dataset": tr(right, base, D["repeat"] > 1),
                               "entity shared with another mention of its note (B)": tr(right, base, D["repeat_note"] > 1),
                               "span text occurs more than once in its note (A)": tr(right, base, D["span_repeat"] == 1)},
             "by_batch": {str(b): tr(right, base, D["batch"] == b) for b in sorted(set(D["batch"]))},
             "by_note_size": {f"{lo}-{hi if hi < 10 ** 6 else 'max'} mentions":
                              tr(right, base, np.array([lo <= note_size[g] <= hi for g in D["group"]])) for lo, hi in NOTE_BUCKETS}}
        per_note = collections.defaultdict(lambda: [0, 0, 0])      # mentions, errors, net vs Drex
        for i in range(n):
            pn = per_note[D["group"][i]]
            pn[0] += 1
            pn[1] += int(err[i])
            pn[2] += int(right[i]) - int(base[i])
        errs = sorted((v[1] for v in per_note.values()), reverse=True)
        r["notes"] = {"notes": len(per_note), "notes_with_errors": sum(e > 0 for e in errs),
                      "errors_in_10_worst_notes": sum(errs[:10]),
                      "notes_better_than_drex": sum(v[2] > 0 for v in per_note.values()),
                      "notes_worse_than_drex": sum(v[2] < 0 for v in per_note.values())}
        for p in (5, 20):
            pr = prefs[p]
            agree = {}
            for i in range(n):
                votes = collections.Counter(c for c in pr[i].values() if c is not None)
                top = votes.most_common(1)[0] if votes else (None, 0)
                lab = {4: "4 of 4 agree", 3: "3 of 4 agree", 2: "2 of 4 agree (best)"}.get(top[1], "no two agree")
                a = agree.setdefault(lab, {"n": 0, "correct": 0, "errors": 0, "errors_majority_is_reference": 0,
                                           "majority_equals_pick": 0})
                a["n"] += 1
                a["correct"] += int(right[i])
                a["majority_equals_pick"] += int(top[0] == new[i])
                if err[i]:
                    a["errors"] += 1
                    a["errors_majority_is_reference"] += int(top[0] == gold[i])
            r[f"source_agreement_top{p}"] = agree
            r[f"errors_where_source_prefers_reference_top{p}"] = {
                **{s: int(sum(err[i] and pr[i][s] == gold[i] for i in range(n))) for s in SOURCES},
                "any source": int(sum(err[i] and any(pr[i][s] == gold[i] for s in SOURCES) for i in range(n))),
                "all four": int(sum(err[i] and all(pr[i][s] == gold[i] for s in SOURCES) for i in range(n)))}
        res[name] = r
    res["transitions_from_drex"] = {name: [[int(((states["Drex"] == a) & (states[name] == b)).sum()) for b in range(4)]
                                           for a in range(4)] for name in ("R1 K5", "R3 K5", "R1 K20")}
    with open(out / "residual_mentions.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "note_id", "batch_id", "fold", "gold"] + [f"{s}_{c}" for s in sys_ for c in ("pick", "state", "gold_rank")]
                   + [f"pref{p}_{s}" for p in (5, 20) for s in SOURCES])
        for i in range(n):
            w.writerow([D["ids"][i], group[i], D["batch"][i], D["folds"]["outer"][group[i]], gold[i]]
                       + [x for s in sys_ for x in (sys_[s]["new"][i], int(states[s][i]), int(sys_[s]["new_rank"][i]))]
                       + [prefs[p][i][s] or "" for p in (5, 20) for s in SOURCES])
    return res


def fold_descriptors(np, D, fold_of_note):
    """Descriptors of every fold of one note assignment (used for the Phase 1 folds and the random null)."""
    group = D["group"]
    f_m = np.array([fold_of_note[g] for g in group])
    gold, codes = D["gold"], D["codes20"]
    k = max(fold_of_note.values()) + 1
    notes_of_code, notes_of_ent = collections.defaultdict(set), collections.defaultdict(set)
    for i, g in enumerate(group):
        notes_of_code[gold[i]].add(g)
        notes_of_ent[D["ent_key"][i]].add(g)
    out = []
    for f in range(k):
        m = f_m == f
        fn = {g for g, x in fold_of_note.items() if x == f}
        unseen_code = np.array([notes_of_code[gold[i]] <= fn for i in range(D["n"])])
        unseen_ent = np.array([notes_of_ent[D["ent_key"][i]] <= fn for i in range(D["n"])])
        nm = int(m.sum())
        out.append({"mentions": nm, "notes": len(fn),
                    "drex_accuracy": float((codes[m, 0] == gold[m]).mean()),
                    "reference_in_top5": float(((D["g_rank"][m] >= 1) & (D["g_rank"][m] <= 5)).mean()),
                    "reference_unspecified": float(D["g_unspec"][m].mean()), "expanded": float(D["changed"][m].mean()),
                    "entity_repeated_in_dataset": float((D["repeat"][m] > 1).mean()),
                    "mean_drex_p1": float(D["p1"][m].mean()), "mentions_per_note": nm / max(len(fn), 1),
                    "unseen_reference_code": float(unseen_code[m].mean()),
                    "unseen_entity_text": float(unseen_ent[m].mean())})
    return out


def section_fold0(np, D, fits):
    n, gold, group = D["n"], D["gold"], D["group"]
    outer = D["folds"]["outer"]
    f_m = np.array([outer[g] for g in group])
    base = D["codes20"][:, 0] == gold
    size = collections.Counter(group)
    res = {"per_fold": {}}
    chap = np.array([D["chapter"](g) or "?" for g in gold])
    for f in range(R.N_OUTER):
        m, tm = f_m == f, f_m != f
        notes_f = sorted({g for g in group if outer[g] == f}, key=lambda g: -size[g])
        chars = [D["note_chars"][g] for g in notes_f if g in D["note_chars"]]
        train_codes, train_cats = set(gold[tm]), {g[:3] for g in gold[tm]}
        train_ents = {D["ent_key"][i] for i in range(n) if tm[i]}
        own = {s: float(np.mean([D["own1"][i][s] == gold[i] for i in range(n) if m[i]])) for s in SOURCES}
        own_all = float(np.mean([len({D["own1"][i][s] for s in SOURCES}) == 1 for i in range(n) if m[i]]))
        p5 = {s: float(np.mean([pref(D, i, list(D["codes20"][i, :5]), s) == gold[i] for i in range(n) if m[i]]))
              for s in SOURCES}
        ch = collections.Counter(map(str, chap[m]))
        ch_rest = collections.Counter(map(str, chap[tm]))
        tv = 0.5 * sum(abs(ch[c] / m.sum() - ch_rest[c] / tm.sum()) for c in set(ch) | set(ch_rest))
        d = {"mentions": int(m.sum()), "notes": len(notes_f),
             "mentions_per_note": {"median": statistics.median(size[g] for g in notes_f), "max": max(size[g] for g in notes_f),
                                   "sizes": [size[g] for g in notes_f]},
             "note_characters": {"median": statistics.median(chars) if chars else None, "max": max(chars) if chars else None},
             "batches": dict(collections.Counter(map(str, D["batch"][m])).most_common()),
             "drex_correct": int(base[m].sum()),
             "source_own_top1_accuracy": own, "sources_own_top1_all_agree": own_all,
             "source_preferred_in_drex_top5_accuracy": p5,
             "reference_in_drex_top": {k: int(((D["g_rank"][m] >= 1) & (D["g_rank"][m] <= k)).sum()) for k in (1, 5, 10, 20)},
             "reference_in_list": int((D["g_rank"][m] > 0).sum()),
             "reference_unspecified": int(D["g_unspec"][m].sum()),
             "reference_code_length": dict(sorted(collections.Counter(len(g) for g in gold[m]).items())),
             "reference_chapters": dict(ch.most_common()), "chapter_total_variation_vs_rest": round(tv, 3),
             "distinct_reference_codes": len(set(gold[m])),
             "expanded": int(D["changed"][m].sum()),
             "entity_repeated_in_dataset": int((D["repeat"][m] > 1).sum()),
             "entity_shared_within_note_B": int((D["repeat_note"][m] > 1).sum()),
             "span_repeated_in_note_A": int(D["span_repeat"][m].sum()),
             "unseen_reference_code": int(sum(gold[i] not in train_codes for i in range(n) if m[i])),
             "unseen_reference_category": int(sum(gold[i][:3] not in train_cats for i in range(n) if m[i])),
             "unseen_entity_text": int(sum(D["ent_key"][i] not in train_ents for i in range(n) if m[i])),
             "confidence_bands": {f"[{lo},{min(hi, 1)})": int((m & (D["p1"] >= lo) & (D["p1"] < hi)).sum()) for lo, hi in R.BANDS},
             "mean_drex_p1": round(float(D["p1"][m].mean()), 3)}
        for name in ("R1 K5", "R3 K5"):
            mm = fits[name]
            right = mm["new"] == gold
            fx, br = m & ~base & right, m & base & ~right
            ch_ = m & (mm["pick"] != 0)
            notes_tab = []
            for g in notes_f:
                gm = np.array([x == g for x in group])
                notes_tab.append([size[g], int((gm & base).sum()), int((gm & ~base & right).sum()), int((gm & base & ~right).sum())])
            d[name] = {"correct": int(right[m].sum()), "fixed": int(fx.sum()), "broken": int(br.sum()), "changes": int(ch_.sum()),
                       "changes_right": int((ch_ & right).sum()),
                       "fixed_by_reference_rank": dict(sorted(collections.Counter(int(x) for x in D["g_rank"][fx]).items())),
                       "broken_by_promoted_drex_rank": dict(sorted(collections.Counter(int(x) + 1 for x in mm["pick"][br]).items())),
                       "broken_new_state": dict(collections.Counter(STATES[state(D, a, b)] for a, b in zip(mm["new"][br], gold[br]))),
                       "broken_reference_unspecified": int(D["g_unspec"][br].sum()),
                       "fixed_reference_unspecified": int(D["g_unspec"][fx].sum()),
                       "changes_by_confidence": {f"[{lo},{min(hi, 1)})": int((ch_ & (D["p1"] >= lo) & (D["p1"] < hi)).sum())
                                                 for lo, hi in R.BANDS},
                       "notes_mentions_drexright_fixed_broken": notes_tab}
        res["per_fold"][str(f)] = d
    # null: the same descriptors on random balanced note partitions (descriptive; no refits)
    obs = fold_descriptors(np, D, outer)
    rng = random.Random(NULL_SEED)
    null = collections.defaultdict(list)
    for _ in range(NULL_PARTITIONS):
        for d in fold_descriptors(np, D, balanced_random(dict(size), R.N_OUTER, rng)):
            for k_, v in d.items():
                null[k_].append(v)
    res["null"] = {}
    for k_ in obs[0]:
        if k_ in ("mentions", "notes"):
            continue
        v = np.array(null[k_])
        res["null"][k_] = {"fold_values": [round(o[k_], 4) for o in obs],
                           "null_median": round(float(np.median(v)), 4),
                           "null_2.5_97.5": [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])],
                           "fold0_share_null_at_most": round(float((v <= obs[0][k_] + 1e-12).mean()), 3),
                           "fold0_share_null_at_least": round(float((v >= obs[0][k_] - 1e-12).mean()), 3)}
    return res


def section_oracle(np, D, fits):
    n, gold = D["n"], D["gold"]
    chap = D["chapter"]
    rk = {"Drex": [list(x) for x in D["full"]], "R1 K5": fits["R1 K5"]["ranked"], "R3 K5": fits["R3 K5"]["ranked"]}
    pick = {"Drex": D["codes20"][:, 0], "R1 K5": fits["R1 K5"]["new"], "R3 K5": fits["R3 K5"]["new"]}
    res = {}
    src_pref = {}
    for p in POOLS:
        src_pref[p] = [{s: pref(D, i, D["full"][i][:p] if p else D["full"][i], s) for s in SOURCES} for i in range(n)]
    for name in rk:
        r = {"model_top1": int((pick[name] == gold).sum())}
        for p in POOLS:
            lab = str(p) if p else "full"
            c = collections.Counter()
            for i in range(n):
                pool = rk[name][i][:p] if p else rk[name][i]
                g = gold[i]
                inpool = g in pool
                c["reference_in_pool"] += inpool
                if not inpool:
                    continue
                gch = chap(g)
                c["perfect_chapter_then_model"] += next((x for x in pool if chap(x) == gch), None) == g
                c["perfect_category_then_model"] += next((x for x in pool if x[:3] == g[:3]), None) == g
                c["model_category_then_perfect_code"] += pick[name][i][:3] == g[:3]
                sp = src_pref[p][i]
                c["perfect_choice_among_source_preferences"] += any(sp[s] == g for s in SOURCES)
                c["perfect_choice_among_source_preferences_and_model_pick"] += any(sp[s] == g for s in SOURCES) or pick[name][i] == g
            r[lab] = dict(c)
        res[name] = r
    right = {k: v == gold for k, v in pick.items()}
    res["either_right"] = {"R1 K5 or R3 K5": int((right["R1 K5"] | right["R3 K5"]).sum()),
                           "Drex or R1 K5": int((right["Drex"] | right["R1 K5"]).sum()),
                           "Drex or R3 K5": int((right["Drex"] | right["R3 K5"]).sum()),
                           "R1 K5 and R3 K5 disagree": int((pick["R1 K5"] != pick["R3 K5"]).sum())}
    return res


def section_definitions(np, D, fits):
    note_ent = collections.Counter(zip(D["group"], D["ent_key"]))
    A = D["span_repeat"] == 1
    B = D["repeat_note"] > 1
    C = D["repeat"] > 1
    chk = np.array([note_ent[(g, e)] > 1 for g, e in zip(D["group"], D["ent_key"])])
    if not (chk == B).all():
        stop("entity_repeat_note in candidates.csv does not match the entity file")
    out = {"A_span_text_occurs_more_than_once_in_its_note": int(A.sum()),
           "B_entity_text_shared_with_another_annotated_mention_of_its_note": int(B.sum()),
           "C_entity_text_shared_with_another_annotated_mention_in_the_dataset": int(C.sum()),
           "A_and_B": int((A & B).sum()), "A_not_B": int((A & ~B).sum()), "B_not_A": int((B & ~A).sum()),
           "notes_missing_text": D["notes_missing"]}
    rev = {}
    for name in ("R1 K5", "R3 K5", "R1 K20"):
        m = fits[name]
        K = m["K"]
        rev[name] = {"top1_changed": int((m["pick"] != 0).sum()),
                     "any_reversal_within_top_k": int((m["order"] != np.arange(K)[None, :]).any(axis=1).sum())}
    out["reversals"] = rev
    return out


def section_robustness(np, D, F):
    gold, group = D["gold"], D["group"]
    size = dict(collections.Counter(group))
    base = D["codes20"][:, 0] == gold
    bar = int(-(-(base.sum() + 0.02 * D["n"] - 1e-9) // 1))
    res = {"bar": bar, "assignments": []}
    alt = {}
    rows = []
    for seed in ALT_SEEDS:
        outer = balanced_random(size, R.N_OUTER, random.Random(seed))
        inner = {str(f): balanced_random({g: s for g, s in size.items() if outer[g] != f}, R.N_INNER,
                                         random.Random(seed * 100 + f)) for f in range(R.N_OUTER)}
        folds = {"outer": outer, "inner": inner}
        alt[str(seed)] = folds
        rec = {"seed": seed, "fold_sizes": [sum(s for g, s in size.items() if outer[g] == f) for f in range(R.N_OUTER)],
               "same_as_phase1": outer == D["folds"]["outer"]}
        for name, cols in (("R1 K5", R1_COLS), ("R3 K5", R3_COLS)):
            m = fit(np, D, F, cols, 5, folds)
            right = m["new"] == gold
            f_m = m["outer"]
            rec[name] = {"correct": int(right.sum()), "fixed": int((~base & right).sum()), "broken": int((base & ~right).sum()),
                         "net": int(right.sum() - base.sum()),
                         "fold_net": [int(right[f_m == f].sum() - base[f_m == f].sum()) for f in range(R.N_OUTER)],
                         "penalties": [f["penalty"] for f in m["info"]],
                         "not_converged": sum(not f["converged"] for f in m["info"]) + sum(f["inner_fits_not_converged"] for f in m["info"])}
            if rec[name]["not_converged"]:
                print(f"WARNING: robustness seed {seed} {name}: {rec[name]['not_converged']} fits did not converge")
            rows += [[seed, name, D["ids"][i], int(f_m[i]), gold[i], m["new"][i]] for i in range(D["n"])]
        res["assignments"].append(rec)
        print(f"robustness seed {seed:>2}: R1 K5 {rec['R1 K5']['correct']} R3 K5 {rec['R3 K5']['correct']}", flush=True)
    for name in ("R1 K5", "R3 K5"):
        c = [a[name]["correct"] for a in res["assignments"]]
        dpp = [100 * (x - int(base.sum())) / D["n"] for x in c]
        folds_net = [x for a in res["assignments"] for x in a[name]["fold_net"]]
        res[name] = {"correct_median": statistics.median(c), "correct_min": min(c), "correct_max": max(c),
                     "delta_pp_median": round(statistics.median(dpp), 2), "delta_pp_min": round(min(dpp), 2),
                     "delta_pp_max": round(max(dpp), 2), "assignments_meeting_bar": sum(x >= bar for x in c),
                     "assignments": len(c), "folds_with_negative_net": sum(x < 0 for x in folds_net),
                     "folds": len(folds_net), "fold_net_min": min(folds_net), "fold_net_max": max(folds_net)}
    return res, alt, rows


# ----------------------------------------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------------------------------------
def pct(a, b):
    return f"{a} / {b} ({100 * a / b:.1f}%)" if b else f"{a} / 0"


def report(S):
    L = []
    a = L.append
    n = S["n"]
    a("# IH-CA ranker, Phase 1B diagnostics (script output)\n")
    a(f"Export {S['export']}; Phase 1 fit {S['fit_dir']}. All {n} mentions in every denominator. Codes and counts only.\n")
    a(f"Parity: R1 K5, R3 K5 and R1 K20 refitted on the frozen folds; out-of-fold picks identical to Phase 1 "
      f"({S['parity']}).\n")

    a("## 1. Retrieval-feature ablation (K = 5, frozen folds)\n")
    a("| config | features | correct | vs Drex fixed/broken/net | vs Drex CI (pp) | w/o best note | vs R1 fixed/broken/net | vs R1 CI (pp) | changes | λ by fold |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for name, r in S["ablation"].items():
        vd, vr = r["vs_drex"], r["vs_r1"]
        a(f"| {name}{' (= ' + r['same_as'] + ')' if r.get('same_as') else ''} | {', '.join(r['columns'][1:]) or '—'} | {r['correct']} | "
          f"{vd['fixed']}/{vd['broken']}/{vd['net']:+d} | {vd['ci_pp'][0]:+.2f} to {vd['ci_pp'][1]:+.2f} | {vd['net_without_best_group']:+d} | "
          f"{vr['fixed']}/{vr['broken']}/{vr['net']:+d} | {vr['ci_pp'][0]:+.2f} to {vr['ci_pp'][1]:+.2f} | {r['changes']} | "
          f"{r.get('penalties_by_fold', '—')} |")
    a("\nPer fold (correct; Drex correct per fold in the first row):\n")
    a("| config | " + " | ".join(f"fold {f}" for f in range(R.N_OUTER)) + " |")
    a("|---|" + "---|" * R.N_OUTER)
    first = next(iter(S["ablation"].values()))
    a("| Drex | " + " | ".join(str(first["by_fold"][str(f)]["base"]) for f in range(R.N_OUTER)) + " |")
    for name, r in S["ablation"].items():
        if name == "Drex" or r.get("same_as"):
            continue
        a(f"| {name} | " + " | ".join(f"{r['by_fold'][str(f)]['new']} (+{r['by_fold'][str(f)]['fixed']} −{r['by_fold'][str(f)]['broken']})"
                                     for f in range(R.N_OUTER)) + " |")
    a("\nCoefficients (standardized; mean ± SD over the 5 outer fits; folds with the majority sign):\n")
    for name, r in S["ablation"].items():
        if r.get("coefficients") and not r.get("same_as"):
            a(f"- {name}: " + "; ".join(f"{k} {v['mean']:+.3f} ± {v['sd']:.3f} ({v['same_sign_folds']}/5)"
                                       for k, v in r["coefficients"].items())
              + f"; optimizer {r['optimizer']}")

    a("\n## 2. Residual errors\n")
    Rz = S["residual"]
    names = ("Drex", "R1 K5", "R3 K5", "R1 K20")
    a("| | " + " | ".join(names) + " |")
    a("|---|" + "---|" * len(names))
    a("| correct | " + " | ".join(str(Rz[x]["correct"]) for x in names) + " |")
    a("| errors | " + " | ".join(str(Rz[x]["errors"]) for x in names) + " |")
    for k in STATES[1:]:
        a(f"| errors: {k} | " + " | ".join(str(Rz[x]["error_states"][k]) for x in names) + " |")
    a("| errors with the reference outside the model's pool (K, or 255 for Drex) | " +
      " | ".join(str(Rz[x]["errors_reference_outside_pool"]) for x in names) + " |")
    for lab, _, _ in RANK_BUCKETS:
        a(f"| reference rank {lab} | " + " | ".join(str(Rz[x]["reference_rank"][lab]) for x in names) + " |")
    a("")
    for grp, title in (("by_reference", "Reference unspecified / specific"), ("by_confidence", "Drex confidence band"),
                       ("by_expansion", "Expansion"), ("by_repetition", "Entity repetition"), ("by_note_size", "Note size"),
                       ("by_batch", "Batch")):
        a(f"**{title}** (n; correct for Drex / R1 K5 / R3 K5 / R1 K20):\n")
        for k in Rz["Drex"][grp]:
            a(f"- {k}: n {Rz['Drex'][grp][k]['n']}; " + " / ".join(str(Rz[x][grp][k]["new"]) for x in names))
        a("")
    a("**Notes** (per system): " + "; ".join(f"{x}: {Rz[x]['notes']}" for x in names) + "\n")
    for p in (5, 20):
        a(f"**Source agreement among the four sources' preferred codes in Drex's top {p}** (per system: n, correct, errors, "
          f"errors where the majority code is the reference, majority = pick):\n")
        for x in names:
            a(f"- {x}: " + "; ".join(f"{k}: n {v['n']}, correct {v['correct']}, errors {v['errors']}, majority=reference "
                                     f"{v['errors_majority_is_reference']}, majority=pick {v['majority_equals_pick']}"
                                     for k, v in sorted(Rz[x][f"source_agreement_top{p}"].items())))
        a(f"\n**Remaining errors where a source's preferred code in Drex's top {p} is the reference:**\n")
        for x in names:
            a(f"- {x}: " + ", ".join(f"{k} {v}" for k, v in Rz[x][f"errors_where_source_prefers_reference_top{p}"].items()))
        a("")
    a("**Transition matrices** (rows: Drex state; columns: reranked state; order: " + " | ".join(STATES) + "):\n")
    for x, mat in Rz["transitions_from_drex"].items():
        a(f"{x}:\n```")
        for s, row in zip(STATES, mat):
            a(f"{s:<32} " + " ".join(f"{v:>5}" for v in row))
        a("```")

    a("\n## 3. Outer fold 0 vs folds 1-4\n")
    Fz = S["fold0"]
    keys = ("mentions", "notes", "drex_correct", "reference_in_list", "reference_unspecified", "distinct_reference_codes",
            "expanded", "entity_repeated_in_dataset", "entity_shared_within_note_B", "span_repeated_in_note_A",
            "unseen_reference_code", "unseen_reference_category", "unseen_entity_text", "mean_drex_p1",
            "chapter_total_variation_vs_rest", "sources_own_top1_all_agree")
    a("| | " + " | ".join(f"fold {f}" for f in range(R.N_OUTER)) + " |")
    a("|---|" + "---|" * R.N_OUTER)
    for k in keys:
        a(f"| {k} | " + " | ".join(str(round(Fz['per_fold'][str(f)][k], 3) if isinstance(Fz['per_fold'][str(f)][k], float)
                                       else Fz['per_fold'][str(f)][k]) for f in range(R.N_OUTER)) + " |")
    for k in ("reference_in_drex_top", "source_own_top1_accuracy", "source_preferred_in_drex_top5_accuracy",
              "reference_code_length", "confidence_bands", "mentions_per_note", "note_characters"):
        a(f"| {k} | " + " | ".join(json.dumps({kk: (round(v, 3) if isinstance(v, float) else v)
                                                for kk, v in Fz['per_fold'][str(f)][k].items() if kk != 'sizes'})
                                     for f in range(R.N_OUTER)) + " |")
    a("")
    for f in range(R.N_OUTER):
        d = Fz["per_fold"][str(f)]
        a(f"- fold {f}: note sizes {d['mentions_per_note']['sizes']}; batches {d['batches']}; chapters {d['reference_chapters']}")
    a("")
    for name in ("R1 K5", "R3 K5"):
        a(f"**{name} per fold:**\n")
        for f in range(R.N_OUTER):
            d = Fz["per_fold"][str(f)][name]
            a(f"- fold {f}: correct {d['correct']} (Drex {Fz['per_fold'][str(f)]['drex_correct']}), fixed {d['fixed']}, broken {d['broken']}, "
              f"changes {d['changes']} (right {d['changes_right']}); fixed by reference rank {d['fixed_by_reference_rank']}; "
              f"broken by promoted rank {d['broken_by_promoted_drex_rank']}; broken new state {d['broken_new_state']}; "
              f"reference unspecified in fixed {d['fixed_reference_unspecified']} / broken {d['broken_reference_unspecified']}; "
              f"changes by confidence {d['changes_by_confidence']}")
            a(f"  - notes [mentions, Drex right, fixed, broken], largest first: {d['notes_mentions_drexright_fixed_broken']}")
        a("")
    a(f"**Null from {NULL_PARTITIONS} random balanced note partitions** (fold descriptors only, no refits): fold values "
      f"0-4, null median, null 95% range, share of null folds ≤ / ≥ fold 0:\n")
    for k, v in Fz["null"].items():
        a(f"- {k}: {v['fold_values']}; null {v['null_median']} [{v['null_2.5_97.5'][0]}, {v['null_2.5_97.5'][1]}]; "
          f"≤ {v['fold0_share_null_at_most']}, ≥ {v['fold0_share_null_at_least']}")

    a("\n## 4. Oracle diagnostics (not achievable results)\n")
    Oz = S["oracle"]
    for x in ("Drex", "R1 K5", "R3 K5"):
        a(f"**{x}** (model top-1 {Oz[x]['model_top1']}):\n")
        a("| pool | reference in pool | perfect chapter → model | perfect category → model | model category → perfect code | "
          "perfect among source preferences | … and model pick |")
        a("|---|---|---|---|---|---|---|")
        for p in POOLS:
            lab = str(p) if p else "full"
            c = Oz[x][lab]
            a(f"| {lab} | {c.get('reference_in_pool', 0)} | {c.get('perfect_chapter_then_model', 0)} | "
              f"{c.get('perfect_category_then_model', 0)} | {c.get('model_category_then_perfect_code', 0)} | "
              f"{c.get('perfect_choice_among_source_preferences', 0)} | {c.get('perfect_choice_among_source_preferences_and_model_pick', 0)} |")
        a("")
    a(f"Either right: {Oz['either_right']}\n")

    a("## 5. Definitions and reversals\n")
    Dz = S["definitions"]
    for k, v in Dz.items():
        a(f"- {k}: {v}")

    a("\n## 6. Robustness: 20 predefined alternative balanced note assignments (exploratory)\n")
    Bz = S["robustness"]
    a(f"Bar {Bz['bar']}. Seeds {list(ALT_SEEDS)}; outer: notes in seeded random order, each to the lightest fold; inner "
      f"likewise (seed × 100 + fold).\n")
    for name in ("R1 K5", "R3 K5"):
        a(f"- {name}: {Bz[name]}")
    a("\n| seed | fold sizes | R1 K5 correct (fold nets) | R3 K5 correct (fold nets) | λ R1 | λ R3 |")
    a("|---|---|---|---|---|---|")
    for r in Bz["assignments"]:
        a(f"| {r['seed']} | {r['fold_sizes']} | {r['R1 K5']['correct']} ({r['R1 K5']['fold_net']}) | "
          f"{r['R3 K5']['correct']} ({r['R3 K5']['fold_net']}) | {r['R1 K5']['penalties']} | {r['R3 K5']['penalties']} |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--fit-dir", default=None, help="default: the only fit_* folder of the export")
    args = ap.parse_args()
    import numpy as np

    t0 = time.time()
    D = load(args, np)
    print(f"loaded {D['n']} mentions, {len(set(D['group']))} notes; Drex correct {int((D['codes20'][:, 0] == D['gold']).sum())}", flush=True)
    F = {K: features(np, D, K) for K in (5, 20)}
    fits = {name: fit(np, D, F, cols, K, D["folds"]) for name, cols, K in SYSTEMS if cols}
    phase1 = collections.defaultdict(dict)
    with open(D["fit_dir"] / "oof_mentions.csv", encoding="utf8", newline="") as fh:
        for r in csv.DictReader(fh):
            phase1[(r["model"], int(r["K"]))][r["case_id"]] = r["new_pick"]
    parity = {}
    for name, key in PHASE1.items():
        ref = phase1.get(key)
        if not ref:
            stop(f"Phase 1 oof_mentions.csv has no {key}")
        diff = sum(ref[c] != fits[name]["new"][i] for i, c in enumerate(D["ids"]))
        if diff:
            stop(f"{name}: {diff} out-of-fold picks differ from Phase 1; nothing was written")
        parity[name] = int((fits[name]["new"] == D["gold"]).sum())
    print(f"parity with Phase 1: {parity}", flush=True)

    out = D["exp"] / f"phase1b_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    out.mkdir()
    boot = Boot(np, D["group"])
    S = {"export": D["exp"].name, "fit_dir": D["fit_dir"].name, "n": D["n"], "parity": parity}
    S["ablation"] = section_ablation(np, D, F, boot, out, fits)
    S["residual"] = section_residual(np, D, fits, out)
    print("residual analysis done", flush=True)
    S["fold0"] = section_fold0(np, D, fits)
    print("fold investigation done", flush=True)
    S["oracle"] = section_oracle(np, D, fits)
    S["definitions"] = section_definitions(np, D, fits)
    S["robustness"], alt, rows = section_robustness(np, D, F)
    (out / "folds_alternative.json").write_text(json.dumps(alt))
    with open(out / "robustness_mentions.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "model", "case_id", "fold", "gold", "new_pick"])
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    (out / "report.md").write_text(report(S))
    rb = S["robustness"]
    print(f"robustness: R1 K5 {rb['R1 K5']['correct_min']}-{rb['R1 K5']['correct_max']} (median {rb['R1 K5']['correct_median']}), "
          f"R3 K5 {rb['R3 K5']['correct_min']}-{rb['R3 K5']['correct_max']} (median {rb['R3 K5']['correct_median']}); "
          f"meeting bar {rb['bar']}: {rb['R1 K5']['assignments_meeting_bar']}/20 and {rb['R3 K5']['assignments_meeting_bar']}/20")
    print(f"wrote {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
