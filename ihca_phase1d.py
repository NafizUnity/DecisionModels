#!/usr/bin/env python3
"""R2-SURF Phase 1D: fixed fusion, one learned trade-off and saved learned rankers on the frozen IH-CA export.

Exploratory comparison on a previously examined cohort (r2surf_phase1d_understanding.md, decisions D1-D11 of the
Phase 1D implementation brief). The methods below are frozen before any real score is seen:
  A  historical rules (winner only): A0 Drex, A1 FSN/SYN agreement else Drex, A2 CSV+FSN+SYN consensus, A3 + RRF.
  B  fixed fusion (no labels): B1 Borda over Drex, CSV, FSN, SYN; B2 sum of 1/(60 + original rank) over the same four
     lists; B2w the same with positions among the observed pool candidates; F4 / F3 / F2 score fusion
     (1 - a) * L / SD(L) + a * mean_s x_s / SD(x_s), a = 0.5, over RRF+CSV+FSN+SYN / CSV+FSN+SYN / FSN+SYN with
     L = log max(p500, 1e-12) and x = 1/sqrt(rank) (501 = missing); F4o = F4 with 1/sqrt(Drex rank) for L.
     F4e (sensitivity, label-dependent): F4 with every SD taken from outer-training mentions whose reference is in the
     pool.
  C  one supervised trade-off: C4 / C2 choose a in {0, 0.1, ..., 1} on the four original inner folds of each outer
     fold (pooled inner validation hits, ties to the smaller a), then rescale on the outer-training rows and score the
     outer test fold.
  saved learned rankers (never refitted): R1 (oof_candidates.csv, scores checked against the saved fold parameters)
     and, at K = 5, the Phase 1B ablations Drex+FSN+SYN (L2src) and Drex+CSV+FSN+SYN (L3src) when present.
Every scale is a population SD over the top-K candidate rows of training notes only (constant feature: scale 1). All
final score ties go to the earlier Drex rank (scores compared after rounding to TIE_DECIMALS places, so that the
order of floating-point summation cannot break a tie). Ranks beyond K keep Drex's order.

  ~/DecisionModels/miniforge3/envs/realdata-drex/bin/python ihca_phase1d.py \
      --export-dir RESULTS/gemini500/ihca_ranker_<export time> [--fit-dir ...] [--phase1b-dir ...] \
      [--phase1c2-dir ...] [--ks 5,10,20] [--validate-historical]

Gate: the run first loads and validates every input, rebuilds the historical rules, checks the saved R1 and Phase 1B
rows against their own files, compares every input hash with the Phase 1C.2 record (a mismatch stops; a file
without a recorded hash is reported as unverified) and (when given or found) reproduces the Phase 1C.2 paired rows; with
--validate-historical it also checks the real IH-CA targets. Any failure writes only a sanitised
parity_failures.json (check names, counts, discrepancies) into the new output folder and exits non-zero, before any
new method is scored. The same holds for a failed internal identity after scoring. Shareable outputs hold counts and
rates only; case rows go to server_only/ and stay on the server. No model is refitted on real data, no inference is
run and no earlier output is changed. New-method scores are ordered after rounding (TIE_DECIMALS); T7 counts the
mentions whose order would differ unrounded.
"""
import argparse
import collections
import json
import math
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ihca_phase1c as P1C  # noqa: E402  (importing it reads no data)
import ihca_phase1c2 as P2  # noqa: E402
import ihca_ranker as R  # noqa: E402
from ihca_phase1c import SOURCES, UNFUSED, Phase1CError, rnd  # noqa: E402

EPS = R.EPS                                   # probability floor, as the historical features
TIE_DECIMALS = 12
SD_MIN = 1e-12                                # a population SD below this is a constant feature: scale 1
RRF_K = 60
ALPHAS = tuple(i / 10 for i in range(11))
ALPHA_FIXED = 0.5
SETS_F = {"F4": SOURCES, "F3": UNFUSED, "F2": ("fsn", "syn")}
BORDA_LISTS = ("drex",) + UNFUSED
ABLATION_ROWS = {"L2src": "Drex+FSN+SYN", "L3src": "Drex+CSV+FSN+SYN"}
ABLATION_K = 5
MAIN = ("R1", "F4", 5)
SCRIPTS = ("ihca_phase1d.py", "ihca_phase1c.py", "ihca_phase1c2.py", "ihca_ranker.py")
GROUP_LABELS = ("G1", "G2", "G3", "G4")

METHODS = (  # id, family, output, labels used, description
    ("A0", "A historical rule", "full ranking", "none", "Drex"),
    ("A1", "A historical rule", "winner only", "none", "FSN/SYN agreement, else Drex"),
    ("A2", "A historical rule", "winner only", "none", "CSV+FSN+SYN consensus, else Drex"),
    ("A3", "A historical rule", "winner only", "none", "RRF+CSV+FSN+SYN consensus, else Drex"),
    ("B1", "B fixed fusion", "full ranking", "none", "Borda over Drex, CSV, FSN, SYN (within-pool positions)"),
    ("B2", "B fixed fusion", "full ranking", "none", "sum of 1/(60 + original rank) over Drex, CSV, FSN, SYN"),
    ("B2w", "B fixed fusion (sensitivity)", "full ranking", "none", "B2 with positions among observed pool candidates"),
    ("F4", "B fixed fusion", "full ranking", "none", "0.5 Drex log p + 0.5 mean scaled RRF, CSV, FSN, SYN"),
    ("F3", "B fixed fusion", "full ranking", "none", "0.5 Drex log p + 0.5 mean scaled CSV, FSN, SYN"),
    ("F2", "B fixed fusion", "full ranking", "none", "0.5 Drex log p + 0.5 mean scaled FSN, SYN"),
    ("F4o", "B fixed fusion", "full ranking", "none", "F4 with 1/sqrt(Drex rank) in place of log p"),
    ("F4e", "B sensitivity (label-dependent scaling)", "full ranking", "eligibility filter for scales",
     "F4 with scales from training mentions whose reference is in the pool"),
    ("C4", "C supervised trade-off", "full ranking", "alpha chosen on inner folds", "alpha over F4 inputs"),
    ("C2", "C supervised trade-off", "full ranking", "alpha chosen on inner folds", "alpha over F2 inputs"),
    ("R1", "saved learned ranker", "full ranking", "learned (saved out-of-fold)", "saved R1, never refitted"),
    ("L2src", "saved learned (Phase 1B, post hoc)", "full ranking", "learned (saved out-of-fold)",
     "saved Phase 1B Drex+FSN+SYN at K = 5"),
    ("L3src", "saved learned (Phase 1B, post hoc)", "full ranking", "learned (saved out-of-fold)",
     "saved Phase 1B Drex+CSV+FSN+SYN at K = 5"),
)
METHOD_INFO = {m[0]: m for m in METHODS}

# Real IH-CA targets (Phase 1, 1B, 1C.2 reports and the Phase 1D brief). Compared only with --validate-historical,
# after every calculation; never an input or a default. Synthetic tests use their own expectations.
# "R1 G3 fixes = 0" is an observed IH-CA value, not a mathematical invariant: a learned linear scorer can promote a
# candidate that no single source ranks first (tests/test_ihca_phase1d.py shows one). Only G4 fixes = 0 is an identity.
HISTORICAL = {
    "mentions": 1095, "notes": 79, "candidate_rows": 21900, "mentions_per_outer_fold": 219, "absent_from_255": 23,
    "drex_hits": {1: 680, 3: 909, 5: 977, 10: 1022, 20: 1044},
    "correct": {5: {"A0": 680, "A1": 713, "A2": 703, "A3": 690, "R1": 728},
                10: {"A0": 680, "A1": 683, "A2": 671, "A3": 661, "R1": 728},
                20: {"A0": 680, "A1": 667, "A2": 666, "A3": 650, "R1": 737}},
    "fixes_breaks": {5: {"R1": (77, 29), "A1": (109, 76)}, 10: {"R1": (82, 34), "A1": (112, 109)},
                     20: {"R1": (85, 28), "A1": (106, 119)}},
    "groups_S4": {5: [680, 160, 137, 118], 10: [680, 172, 170, 73], 20: [680, 168, 196, 51]},
    "R1_K20_hits": {1: 737, 3: 945, 5: 996, 10: 1032, 20: 1044}, "R1_K20_mrr_4dp": 0.7762,
    "R1_vs_A1": {5: {"uc": (6, 38), "up": (53, 6), "shared_corrections": 71, "shared_preservations": 598},
                 10: {"uc": (9, 39), "up": (82, 7), "shared_corrections": 73, "shared_preservations": 564},
                 20: {"uc": (20, 41), "up": (96, 5), "shared_corrections": 65, "shared_preservations": 556,
                      "both_break": 23, "both_break_same": 17, "both_break_different": 6}},
    "ablation": {"L2src": {"fixes": 83, "breaks": 31, "vs_R1": (11, 7)},
                 "L3src": {"fixes": 85, "breaks": 33, "vs_R1": (11, 7)}},
    "cross_k_R1K20_vs_A1K5": {"net": 24, "fix_difference": -24, "fewer_breaks": 48},
    "R3_K5": {"correct": 728, "fixes": 79, "breaks": 31},
}


class Phase1DError(Phase1CError):
    """A stop: invalid input, a broken invariant or a failed parity check."""


def fail(msg):
    raise Phase1DError(msg)


# ----------------------------------------------------------------------------------------------------------------------
# inputs
# ----------------------------------------------------------------------------------------------------------------------
def validate_folds(np, D, par):
    """Outer and inner note folds: complete coverage, disjoint notes, one fold per note. Returns outer fold per
    mention and the inner fold per mention for every outer fold (-1 for the outer test notes)."""
    folds = D["folds"]
    if D["group_differs_from_note"]:
        fail("candidates.csv: group_id differs from note_id")
    outer = folds.get("outer") or {}
    inner = folds.get("inner") or {}
    notes = sorted(set(D["group"]))
    nf = R.N_OUTER
    if any(not isinstance(outer.get(g), int) or not 0 <= outer[g] < nf for g in notes):
        fail("folds.json: a note has no valid outer fold")
    of = np.array([outer[g] for g in D["group"]], dtype=int)
    sizes = [int((of == f).sum()) for f in range(nf)]
    if min(sizes) == 0:
        fail("folds.json: an empty outer fold")
    inn = {}
    for f in range(nf):
        m = inner.get(str(f))
        if not isinstance(m, dict):
            fail(f"folds.json: no inner folds for outer fold {f}")
        train_notes = {g for g in notes if outer[g] != f}
        test_notes = {g for g in notes if outer[g] == f}
        if set(m) & test_notes:
            fail(f"folds.json: an outer-test note of fold {f} appears in its inner folds (note leakage)")
        if set(m) != train_notes:
            fail(f"folds.json: inner folds of outer fold {f} do not cover its training notes exactly")
        if any(not isinstance(v, int) or not 0 <= v < R.N_INNER for v in m.values()):
            fail(f"folds.json: an invalid inner fold in outer fold {f}")
        arr = np.array([m.get(g, -1) if outer[g] != f else -1 for g in D["group"]], dtype=int)
        for j in range(R.N_INNER):
            if not ((arr == j).any()):
                fail(f"folds.json: inner fold {j} of outer fold {f} is empty")
        inn[f] = arr
    par.add("input", "outer folds: notes per fold are disjoint and cover every note", len(notes),
            sum(len({g for g in notes if outer[g] == f}) for f in range(nf)))
    par.add("input", "mentions per outer fold (held out)", list(folds.get("mentions_per_outer_fold", sizes)), sizes)
    return of, inn, sizes


def check_export(np, D, par):
    """Schema and baseline beyond ihca_phase1c.load_export: one note, reference and reference rank per case (checked
    there), K pool fits, baseline equals export_meta."""
    base = D["meta"].get("baseline") or {}
    gr, n = D["g_rank"], D["n"]
    if D["kmax"] != R.KMAX:
        fail(f"export_meta kmax {D['kmax']} differs from {R.KMAX}")
    if D["candidate_rows"] != n * D["kmax"]:
        fail("candidates.csv: rows are not mentions x kmax")
    got = {"mentions": n, "notes": len(set(D["group"])), "top1": int((gr == 1).sum())}
    for key, v in got.items():
        if key in base:
            par.add("export_meta", f"baseline {key}", base[key], v)
    for k, v in (base.get("in_top") or {}).items():
        par.add("export_meta", f"baseline reference in top {k}", v, int(((gr >= 1) & (gr <= int(k))).sum()))
    if not base:
        par.skipped("export_meta", "baseline", "export_meta.json has no baseline")


def prediction_inputs(np, D, K):
    """Everything a prediction may use at pool size K: no reference, reference rank or group. Float64."""
    p = D["p"][:, :K].astype(float)
    if not np.isfinite(p).all():
        fail("a non-finite probability")
    ranks = {s: D["ranks"][s][:, :K].astype(int) for s in SOURCES}
    for s in SOURCES:
        hi = P1C.VALID_MAX[s] if s == "rrf" else P1C.MISSING
        if (ranks[s] < 1).any() or (ranks[s] > hi).any():
            fail(f"{s} rank outside 1..{hi}")
    drank = np.tile(np.arange(1, K + 1), (D["n"], 1))
    return {"K": K, "n": D["n"], "L": np.log(np.maximum(p, EPS)), "at_floor": p < EPS,
            "x": {s: 1.0 / np.sqrt(ranks[s].astype(float)) for s in SOURCES},
            "xd": 1.0 / np.sqrt(drank.astype(float)), "ranks": ranks, "drank": drank}


def gold_index(np, D, K):
    """Reference position in the pool (0-based) or -1. Evaluation and supervised selection only."""
    g = D["g_rank"]
    return np.where((g >= 1) & (g <= K), g - 1, -1)


# ----------------------------------------------------------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------------------------------------------------------
def order_from_scores(np, S):
    """Positions sorted by score (high first), ties to the earlier Drex rank."""
    return np.argsort(-np.round(np.asarray(S, dtype=float), TIE_DECIMALS), axis=1, kind="stable")


def rounding_diag(np, S, codes, gold):
    """The rounded order (the one used) and counts of mentions whose top-1 pick, top-1 correctness or full order would
    differ under the unrounded stable order. Diagnostic only."""
    o = order_from_scores(np, S)
    u = np.argsort(-np.asarray(S, dtype=float), axis=1, kind="stable")
    ar = np.arange(o.shape[0])
    return o, {"top1_differs": int((o[:, 0] != u[:, 0]).sum()),
               "top1_correctness_differs": int(((codes[ar, o[:, 0]] == gold) != (codes[ar, u[:, 0]] == gold)).sum()),
               "ranking_differs": int((o != u).any(axis=1).sum())}


def fixed_rules(np, pos, n):
    """A0-A3 winners as pool positions. pos: ihca_phase1c.preferences output (-1 = abstention)."""
    f, s = pos["fsn"], pos["syn"]
    out = {"A0": np.zeros(n, dtype=int), "A1": np.where((f >= 0) & (s >= 0) & (f == s), f, 0)}
    for name, srcs in (("A2", UNFUSED), ("A3", SOURCES)):
        w = np.zeros(n, dtype=int)
        for i in range(n):
            c = P1C.classify_votes([int(pos[x][i]) for x in srcs if pos[x][i] >= 0], len(srcs))[2]
            w[i] = 0 if c == "" else int(c)
        out[name] = w
    return out


def list_ranks(X):
    """The four Borda / RRF lists over the pool: (ranks, valid) with Drex's own ranks 1..K."""
    out = {"drex": (X["drank"], X["drank"] >= 1)}
    for s in UNFUSED:
        r = X["ranks"][s]
        out[s] = (r, r <= P1C.VALID_MAX[s])
    return out


def within_positions(np, r, valid):
    """Positions 1..m of the valid candidates (original rank, then Drex rank); 0 for invalid. Also m per mention."""
    n, K = r.shape
    pos = np.zeros((n, K), dtype=int)
    m = valid.sum(axis=1)
    for i in range(n):
        idx = sorted((j for j in range(K) if valid[i, j]), key=lambda j: (r[i, j], j))
        for q, j in enumerate(idx, 1):
            pos[i, j] = q
    return pos, m


def borda(np, X):
    K = X["K"]
    S = np.zeros((X["n"], K))
    for r, valid in list_ranks(X).values():
        pos, m = within_positions(np, r, valid)
        pts = np.where(valid, K - pos, ((K - m - 1) / 2.0)[:, None])
        S += pts
    return S


def rrf60(np, X, within=False):
    S = np.zeros((X["n"], X["K"]))
    for r, valid in list_ranks(X).values():
        rr = within_positions(np, r, valid)[0] if within else r
        S += np.where(valid, 1.0 / (RRF_K + np.maximum(rr, 1)), 0.0)
    return S


def scales(np, X, rows):
    """Population SD over every top-K candidate row of the selected mentions: L, Drex-rank transform and each source.
    A constant feature (SD < SD_MIN) gets scale 1. Returns (scales, constant features, row count)."""
    if not rows.any():
        fail("no training rows for a scale")
    out, const = {}, []
    for key, arr in [("L", X["L"]), ("xd", X["xd"])] + [(s, X["x"][s]) for s in SOURCES]:
        sd = float(np.std(arr[rows].ravel()))
        if not math.isfinite(sd) or sd < SD_MIN:
            const.append(key)
            sd = 1.0
        out[key] = sd
    return out, const, int(rows.sum()) * X["K"]


def retrieval_term(np, X, srcs, sc):
    return sum(X["x"][s] / sc[s] for s in srcs) / len(srcs)


def fusion(np, X, srcs, alpha, sc, drex_term="L"):
    d = X["L"] / sc["L"] if drex_term == "L" else X["xd"] / sc["xd"]
    return (1.0 - alpha) * d + alpha * retrieval_term(np, X, srcs, sc)


def fold_fusions(np, X, outer, nf, eligible=None):
    """F4, F3, F2, F4o scores ([n, K] each) with every scale from the outer-training rows of each fold (restricted to
    eligible mentions for F4e). Returns (scores, per-fold scale records)."""
    S = {k: np.zeros((X["n"], X["K"])) for k in ("F4", "F3", "F2", "F4o")}
    recs = []
    for f in range(nf):
        tr, te = outer != f, outer == f
        rows = tr if eligible is None else tr & eligible
        sc, const, nrows = scales(np, X, rows)
        for name, srcs in SETS_F.items():
            S[name][te] = fusion(np, X, srcs, ALPHA_FIXED, sc)[te]
        S["F4o"][te] = fusion(np, X, SOURCES, ALPHA_FIXED, sc, "xd")[te]
        D_ = X["L"][rows] / sc["L"]
        rec = {"fold": f, "training_mentions": int(rows.sum()), "training_rows": nrows,
               "fraction_at_probability_floor": rnd(float(X["at_floor"][rows].mean()), 6),
               **{f"sd_{k}": sc[k] for k in ("L", "xd") + SOURCES}, "constant_features": "+".join(const) or "none",
               "sd_D": rnd(float(np.std(D_)), 6), "sd_D_rank": rnd(float(np.std(X["xd"][rows] / sc["xd"])), 6)}
        for name, srcs in SETS_F.items():
            rec[f"sd_T_{name}"] = rnd(float(np.std(retrieval_term(np, X, srcs, sc)[rows])), 6)
        recs.append(rec)
    return S, recs


def select_alpha(np, X, y_train, train, inner_f, srcs):
    """Smallest alpha maximising pooled hits over the four inner validation sets of one outer fold. y_train holds the
    reference position for training mentions; entries outside `train` are never read. Scales come from the
    inner-training rows of each split."""
    hits = [0] * len(ALPHAS)
    denom, inner_scales = 0, []
    for j in range(R.N_INNER):
        val = train & (inner_f == j)
        fit_rows = train & (inner_f != j) & (inner_f >= 0)
        sc, _, _ = scales(np, X, fit_rows)
        inner_scales.append(sc)
        yv = y_train[val]
        denom += int(val.sum())
        for a, alpha in enumerate(ALPHAS):
            pick = order_from_scores(np, fusion(np, X, srcs, alpha, sc)[val])[:, 0]
            hits[a] += int((pick == yv).sum())
    best = max(hits)
    a = hits.index(best)                                  # first maximum = smallest alpha
    return {"alpha": ALPHAS[a], "hits": hits, "denominator": denom, "inner_scales": inner_scales}


def supervised_tradeoff(np, X, y, outer, inner, nf, srcs):
    """C4 / C2: per outer fold choose alpha on its inner folds, rescale on all outer-training rows, score the test
    fold. Held-out labels are masked before selection."""
    S = np.zeros((X["n"], X["K"]))
    recs = []
    for f in range(nf):
        tr, te = outer != f, outer == f
        y_train = np.where(tr, y, -9)                    # held-out labels are not available to the selection
        sel = select_alpha(np, X, y_train, tr, inner[f], srcs)
        sc, _, _ = scales(np, X, tr)
        S[te] = fusion(np, X, srcs, sel["alpha"], sc)[te]
        recs.append({"fold": f, "alpha": sel["alpha"], "hits": sel["hits"], "denominator": sel["denominator"]})
    return S, recs


# ----------------------------------------------------------------------------------------------------------------------
# saved learned rankers
# ----------------------------------------------------------------------------------------------------------------------
def saved_r1(np, D, F, K, par):
    """Saved R1 at K: picks (codes), order and the score checks (fold parameters, picks, ranks). Never refitted."""
    if ("R1", K) not in F["picks"]:
        return None
    S, missing = P2.load_r1_scores(np, D, F, K)
    if missing:
        fail(f"saved R1 K{K}: missing {', '.join(missing)}")
    if not np.isfinite(S["scores"]).all():
        fail(f"saved R1 K{K}: a missing or non-finite saved score")
    if not S["summ"]:
        fail(f"saved R1 K{K}: no saved fold parameters")
    P2.score_reconstruction(np, D, F, S, K, par)        # fold assignment, coefficient files, scores (1e-9), picks
    order = np.argsort(S["new_rank"], axis=1, kind="stable")
    stable = np.argsort(-S["scores"], axis=1, kind="stable")
    par.add("saved R1", f"R1 K{K}: saved new ranks equal the stable order of the saved scores (mentions differing)", 0,
            int((stable != order).any(axis=1).sum()))
    return {"pick": D["codes"][np.arange(D["n"]), order[:, 0]], "order": order, "scores": S, "kind": "saved"}


def load_ablation(np, D, outer, p1b_dir):
    """Saved Phase 1B ablation rows (L2src, L3src) at K = 5. Returns ({id: record}, status). Missing folder or files:
    unavailable. Present but inconsistent: stop."""
    if p1b_dir is None:
        return {}, "unavailable: no phase1b_* folder"
    p1b_dir = Path(p1b_dir)
    files = [p1b_dir / f for f in ("ablation_mentions.csv", "ablation_candidates.csv", "summary.json")]
    if not all(f.is_file() for f in files):
        return {}, "unavailable: ablation files not in the Phase 1B folder"
    summ = json.loads(files[2].read_text()).get("ablation") or {}
    idx = {c: i for i, c in enumerate(D["ids"])}
    n, K = D["n"], ABLATION_K
    want = set(ABLATION_ROWS.values())
    men = collections.defaultdict(dict)
    rows, header = P1C.read_csv(files[0])
    for c in ("config", "K", "case_id", "fold", "gold", "drex_pick", "new_pick", "gold_rank_after"):
        if c not in header:
            fail("ablation_mentions.csv lacks expected columns")
    for r in rows:
        if r["config"] not in want:
            continue
        if P1C.as_int(r["K"], "ablation K") != K:
            fail("ablation_mentions.csv: a row with K other than 5")
        if r["case_id"] not in idx:
            fail("ablation_mentions.csv: a mention not in the export")
        if r["case_id"] in men[r["config"]]:
            fail("ablation_mentions.csv: a duplicate (config, mention) row")
        men[r["config"]][r["case_id"]] = r
    cand = collections.defaultdict(list)
    rows, header = P1C.read_csv(files[1])
    for c in ("config", "K", "case_id", "drex_rank", "code", "score", "new_rank"):
        if c not in header:
            fail("ablation_candidates.csv lacks expected columns")
    for r in rows:
        if r["config"] in want:
            cand[(r["config"], r["case_id"])].append(r)
    out = {}
    for mid, name in ABLATION_ROWS.items():
        if not men.get(name):
            fail(f"ablation files lack the {name} rows")
        if len(men[name]) != n:
            fail(f"ablation_mentions.csv: {name} covers {len(men[name])} of {n} mentions")
        pick = np.empty(n, dtype=object)
        order = np.zeros((n, K), dtype=int)
        scores = np.zeros((n, K))
        for c, r in men[name].items():
            i = idx[c]
            where = f"{name} mention #{i}"
            if r["gold"] != D["gold"][i] or r["drex_pick"] != D["codes"][i, 0]:
                fail(f"ablation_mentions.csv: {where}: reference or Drex pick differs from the export")
            if P1C.as_int(r["fold"], "fold") != outer[i]:
                fail(f"ablation_mentions.csv: {where}: fold differs from folds.json")
            rr = sorted(cand.get((name, c), []), key=lambda x: P1C.as_int(x["drex_rank"], "drex_rank"))
            if [int(x["drex_rank"]) for x in rr] != list(range(1, K + 1)) or [x["code"] for x in rr] != list(D["codes"][i, :K]):
                fail(f"ablation_candidates.csv: {where}: candidates differ from Drex's top {K}")
            nr = [P1C.as_int(x["new_rank"], "new_rank") for x in rr]
            if sorted(nr) != list(range(1, K + 1)):
                fail(f"ablation_candidates.csv: {where}: new ranks are not a permutation")
            sc = [P1C.as_float(x["score"], "score") for x in rr]
            o = sorted(range(K), key=lambda j: nr[j])
            st = list(np.argsort(-np.array(sc), kind="stable"))
            if o != st:
                fail(f"ablation_candidates.csv: {where}: new ranks differ from the stable order of the saved scores")
            if r["new_pick"] != D["codes"][i, o[0]]:
                fail(f"ablation_mentions.csv: {where}: saved pick differs from new rank 1")
            g = D["g_rank"][i]
            a = P1C.as_int(r["gold_rank_after"], "gold_rank_after")
            expect = (o.index(g - 1) + 1) if 1 <= g <= K else g
            if a != expect:
                fail(f"ablation_mentions.csv: {where}: reference rank after reranking differs")
            pick[i], order[i], scores[i] = r["new_pick"], o, sc
        out[mid] = {"pick": pick, "order": order, "scores": scores, "summary": summ.get(name), "config": name}
    return out, "available"


# ----------------------------------------------------------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------------------------------------------------------
def new_gold_rank(np, D, K, order):
    g = D["g_rank"]
    out = g.copy()
    for i in range(D["n"]):
        if 1 <= g[i] <= K:
            out[i] = int(np.nonzero(order[i] == g[i] - 1)[0][0]) + 1
    return out


def evaluate(np, D, K, mid, pick, order, outer, nf):
    gold, drex = D["gold"], D["codes"][:, 0]
    right, dr = pick == gold, drex == gold
    info = METHOD_INFO[mid]
    row = {"family": info[1], "method": mid, "description": info[4], "K": K, "output": info[2], "labels_used": info[3],
           "status": "available", "n": D["n"], "correct": int(right.sum()), "accuracy": rnd(right.mean(), 4)}
    if order is not None:
        nr = new_gold_rank(np, D, K, order)
        for k in P1C.HIT_KS:
            row[f"hit@{k}"] = int(((nr >= 1) & (nr <= k)).sum())
        row["mrr"] = rnd(float(np.where(nr > 0, 1.0 / np.maximum(nr, 1), 0.0).mean()), 6)
        row["hit_k_invariant_vs_drex_for_k_ge"] = K
    else:
        for k in P1C.HIT_KS:
            row[f"hit@{k}"] = None
        row["mrr"], row["hit_k_invariant_vs_drex_for_k_ge"] = None, None
        row["hit@1"] = int(right.sum())
    fx, br = ~dr & right, dr & ~right
    row.update({"fixes": int(fx.sum()), "breaks": int(br.sum()), "preservations": int((dr & right).sum()),
                "wrong_to_different_wrong": int((~dr & ~right & (pick != drex)).sum()),
                "net_vs_drex": int(fx.sum()) - int(br.sum()),
                "delta_pp_vs_drex": rnd(100 * (int(fx.sum()) - int(br.sum())) / D["n"], 4)})
    folds = [{"method": mid, "K": K, "fold": f, "n": int((outer == f).sum()),
              "drex_correct": int((dr & (outer == f)).sum()), "correct": int((right & (outer == f)).sum()),
              "fixes": int((fx & (outer == f)).sum()), "breaks": int((br & (outer == f)).sum())} for f in range(nf)]
    return row, folds, (None if order is None else nr)


def unavailable_row(mid, K, why):
    info = METHOD_INFO[mid]
    return {"family": info[1], "method": mid, "description": info[4], "K": K, "output": info[2], "labels_used": info[3],
            "status": why}


def paired(np, boot, D, a_pick, b_pick, first, second, K, role):
    """Paired comparison of two pick vectors (codes). Returns (T2 row, T3 row)."""
    gold, dr = D["gold"], D["codes"][:, 0] == D["gold"]
    a, b = a_pick == gold, b_pick == gold
    st = boot.stats(a.astype(int) - b.astype(int))
    only_a, only_b = a & ~b, ~a & b
    n_notes = len(boot.sizes)
    t2 = {"role": role, "comparison": f"{first} vs {second}", "K": K, "first": first, "second": second, "n": D["n"],
          "first_correct": int(a.sum()), "second_correct": int(b.sum()), "only_first_correct": int(only_a.sum()),
          "only_second_correct": int(only_b.sum()),
          "both_wrong_different_picks": int((~a & ~b & (a_pick != b_pick)).sum()), "net": st["net"],
          "diff_pp": st["point_pp"], "ci_low_pp": st["ci_low_pp"], "ci_high_pp": st["ci_high_pp"],
          "interval_includes_zero": int(st["ci_low_pp"] <= 0 <= st["ci_high_pp"]),
          "notes_first_better": st["notes_positive"], "notes_tied": n_notes - st["notes_positive"] - st["notes_negative"],
          "notes_second_better": st["notes_negative"], "net_without_best_note": st["net_without_best_note"],
          "pp_without_best_note": st["pp_without_best_note"]}
    bb = dr & ~a & ~b
    t3 = {"comparison": t2["comparison"], "K": K, "first": first, "second": second,
          "drex_errors": int((~dr).sum()), "unique_corrections_first": int((only_a & ~dr).sum()),
          "unique_corrections_second": int((only_b & ~dr).sum()), "shared_corrections": int((a & b & ~dr).sum()),
          "drex_correct": int(dr.sum()), "unique_preservations_first": int((only_a & dr).sum()),
          "unique_preservations_second": int((only_b & dr).sum()), "shared_preservations": int((a & b & dr).sum()),
          "both_break": int(bb.sum()), "both_break_same_wrong": int((bb & (a_pick == b_pick)).sum()),
          "both_break_different_wrong": int((bb & (a_pick != b_pick)).sum())}
    t3["signed_sum"] = (t3["unique_corrections_first"] - t3["unique_corrections_second"]
                        + t3["unique_preservations_first"] - t3["unique_preservations_second"])
    return t2, t3


def comparison_plan(ks, have):
    """(first, K1, second, K2, role) in a fixed order, no reversed duplicates. `have` = {(method, K)} available."""
    plan, seen = [], set()

    def add(x, kx, y, ky, role):
        key = frozenset([(x, kx), (y, ky)])
        if (x, kx) in have and (y, ky) in have and key not in seen and (x, kx) != (y, ky):
            seen.add(key)
            plan.append((x, kx, y, ky, role))

    for K in ks:
        if (MAIN[0], K) in have and K == MAIN[2]:
            add(MAIN[0], K, MAIN[1], K, "main exploratory")
    for K in ks:
        for m in ("A1", "A2", "A3", "B1", "B2", "B2w", "F4", "F3", "F2", "F4o", "F4e", "C4", "C2", "R1", "L2src", "L3src"):
            add(m, K, "A0", K, "historical reproduction" if m in ("A1", "A2", "A3") else "secondary descriptive")
        for m in ("A1", "A2", "A3"):
            add("R1", K, m, K, "historical reproduction")
        for m in ("B1", "B2", "B2w", "F4", "F3", "F2", "F4o", "F4e", "C4", "C2"):
            add("R1", K, m, K, "secondary descriptive")
        for x, y in (("F4", "A1"), ("F4", "F4o"), ("C4", "F4"), ("C2", "F2"), ("F3", "F4"), ("F2", "F3"), ("F2", "F4"),
                     ("C2", "C4"), ("B2w", "B2"), ("F4e", "F4")):
            add(x, K, y, K, "secondary descriptive")
        if K == ABLATION_K:
            for x, y in (("L2src", "F2"), ("L2src", "C2"), ("L2src", "R1"), ("L3src", "F3"), ("L3src", "R1")):
                add(x, K, y, K, "secondary descriptive (post hoc)")
    if 20 in ks and 5 in ks:
        add("R1", 20, "A1", 5, "retrospective cross-K")
    return plan


# ----------------------------------------------------------------------------------------------------------------------
# validation helpers
# ----------------------------------------------------------------------------------------------------------------------
def find_dir(exp, prefix, explicit, required):
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            fail(f"{prefix} folder not found")
        return p
    found = sorted(p for p in Path(exp).glob(f"{prefix}_*") if p.is_dir())
    if len(found) > 1:
        fail(f"{len(found)} {prefix}_* folders in the export folder; give the folder explicitly")
    if not found and required:
        fail(f"no {prefix}_* folder in the export folder")
    return found[0] if found else None


def load_phase1c2(np, p2_dir):
    sm = Path(p2_dir) / "summary.json"
    if not sm.is_file():
        fail("summary.json not found in the Phase 1C.2 folder")
    S = json.loads(sm.read_text())
    if "tables" not in S or "paired_comparisons" not in S["tables"]:
        fail("Phase 1C.2 summary.json lacks tables.paired_comparisons")
    return S


PRIOR_FIELDS = ("first_correct", "second_correct", "fixes_vs_second", "breaks_vs_second", "net", "diff_pp", "ci_low_pp",
                "ci_high_pp", "net_without_best_note", "pp_without_best_note", "notes_positive", "notes_negative")
PRIOR_NAMES = {"Drex": "A0", "FSN+SYN agreement": "A1", "S3 consensus": "A2", "S4 consensus": "A3", "R1": "R1"}


def phase1d_inputs(exp, fit_dir, p1b_dir, p2_dir):
    """Every file Phase 1D reads, keyed 'folder/file' as the earlier phases record them."""
    files = {f"{exp.name}/{f}": exp / f for f in ("candidates.csv", "export_meta.json", "folds.json")}
    for d, names in ((fit_dir, ("oof_mentions.csv", "oof_candidates.csv", "summary.json", "coefficients.csv")),
                     (p1b_dir, ("ablation_mentions.csv", "ablation_candidates.csv", "summary.json")),
                     (p2_dir, ("summary.json",))):
        if d is not None:
            files.update({f"{d.name}/{f}": d / f for f in names if (d / f).is_file()})
    return files


HASH_KIND = "input hash"


def verify_hashes(exp, S2, used, p1b_dir, p2_dir, par):
    """Every hash recorded by Phase 1C.2 (inputs_sha256 and extra_inputs_sha256) against the current file, and every
    Phase 1D input against the record. matched / mismatched (a failure: stops the run) / unverified (explained, never
    counted as verified). Returns (rows, counts)."""
    prov = (S2 or {}).get("provenance") or {}
    rec = {**(prov.get("inputs_sha256") or {}), **(prov.get("extra_inputs_sha256") or {})}
    rows = []
    for key in sorted(set(rec) | set(used)):
        parent, _, name = key.partition("/")
        path = used.get(key) or (exp / name if parent == exp.name else exp / parent / name)
        actual = P1C.sha256(path) if path.is_file() else None
        expected = rec.get(key)
        if expected is not None and actual is not None:
            status = "matched" if expected == actual else "mismatched"
            note = "" if status == "matched" else "file differs from the one Phase 1C.2 read: stop"
            par.add(HASH_KIND, f"sha256 equals the Phase 1C.2 record: {key}", expected, actual)
        elif expected is not None:
            status = "unverified: recorded file not found"
            note = "listed by Phase 1C.2 but not found under the export folder; not read by Phase 1D"
            par.skipped(HASH_KIND, f"sha256 of {key}", note)
        else:
            status = "unverified: no hash recorded"
            if S2 is None:
                note = "no Phase 1C.2 folder, so no recorded hash to compare"
            elif p2_dir is not None and parent == p2_dir.name:
                note = "the Phase 1C.2 summary itself; a run cannot record its own output hash"
            elif p1b_dir is not None and parent == p1b_dir.name and name.startswith("ablation_"):
                note = ("Phase 1B ablation output: Phase 1B recorded no output hashes and Phase 1C.2 did not read it; "
                        "checked instead row by row and against the Phase 1B summary")
            else:
                note = "Phase 1C.2 recorded no hash for this file"
            par.skipped(HASH_KIND, f"sha256 of {key}", note)
        rows.append({"file": key, "read_by_phase1d": int(key in used), "expected_sha256": expected,
                     "actual_sha256": actual, "status": status, "note": note})
    counts = {"expected": len(rec), "matched": sum(r["status"] == "matched" for r in rows),
              "mismatched": sum(r["status"] == "mismatched" for r in rows),
              "recorded_file_missing": sum(r["status"] == "unverified: recorded file not found" for r in rows),
              "read_without_recorded_hash": sum(r["status"] == "unverified: no hash recorded" for r in rows)}
    return rows, counts


def reproduce_phase1c2(np, boot, D, picks, ks, S2, par):
    """Phase 1C.2 paired rows (A1-A3 vs Drex, R1 vs each) recomputed with ihca_phase1c2.compare at stored precision.
    The input hashes are checked separately (verify_hashes)."""
    kind = "phase1c2 reproduction"
    n_done = 0
    for r in S2["tables"]["paired_comparisons"]:
        a, b = PRIOR_NAMES.get(r.get("first")), PRIOR_NAMES.get(r.get("second"))
        K = r.get("K")
        if a is None or b is None or not isinstance(K, int) or K not in ks:
            continue
        if (a, K) not in picks or (b, K) not in picks:
            continue
        mine = P2.compare(boot, picks[(a, K)] == D["gold"], picks[(b, K)] == D["gold"], r["first"], r["second"], K)
        for fld in PRIOR_FIELDS:
            par.add(kind, f"{r['comparison']} K{K}: {fld}", r.get(fld), mine.get(fld))
        n_done += 1
    par.add(kind, "Phase 1C.2 paired rows reproduced (A1-A3 vs Drex, R1 vs each, per K)",
            sum(1 for r in S2["tables"]["paired_comparisons"] if PRIOR_NAMES.get(r.get("first")) and
                PRIOR_NAMES.get(r.get("second")) and r.get("K") in ks), n_done)


def availability(S2):
    """Records whether earlier aggregate tables hold the G4 bins and G2 means (not recomputed)."""
    T = (S2 or {}).get("tables") or {}
    g4 = T.get("g4_rank_bins") or []
    g2 = T.get("g2_populations") or []
    rows = [{"item": "G4 rank bins for references absent from the 255 options", "source": "Phase 1C.2 tables.g4_rank_bins",
             "available": int(any("absent" in str(r.get("subgroup", "")) for r in g4)), "rows": len(g4)},
            {"item": "G2 means alongside medians", "source": "Phase 1C.2 tables.g2_populations",
             "available": int(bool(g2) and all(any(k.endswith("_mean") for k in r) for r in g2)), "rows": len(g2)}]
    if S2 is None:
        for r in rows:
            r.update(available=None, rows=None, source=r["source"] + " (no Phase 1C.2 folder)")
    return rows


def historical_checks(np, D, out, par):
    """Real IH-CA targets (--validate-historical only)."""
    kind, H = "historical IH-CA", HISTORICAL
    T1 = {(r["method"], r["K"]): r for r in out["T1"] if r.get("status") == "available"}
    par.add(kind, "mentions", H["mentions"], D["n"])
    par.add(kind, "notes", H["notes"], len(set(D["group"])))
    par.add(kind, "candidate rows", H["candidate_rows"], D["candidate_rows"])
    par.add(kind, "mentions held out per outer fold", [H["mentions_per_outer_fold"]] * R.N_OUTER, out["fold_sizes"])
    par.add(kind, "references absent from the 255 options", H["absent_from_255"], int((D["g_rank"] == 0).sum()))
    for k, v in H["drex_hits"].items():
        par.add(kind, f"Drex hit@{k}", v, int(((D["g_rank"] >= 1) & (D["g_rank"] <= k)).sum()))
    for K, d in H["correct"].items():
        for m, v in d.items():
            par.add(kind, f"{m} K{K} correct", v, (T1.get((m, K)) or {}).get("correct"))
        for m, (fx, br) in H["fixes_breaks"][K].items():
            r = T1.get((m, K)) or {}
            par.add(kind, f"{m} K{K} fixes / breaks", [fx, br], [r.get("fixes"), r.get("breaks")])
        g = [x for x in out["T4"] if x["method"] == "A0" and x["K"] == K]
        par.add(kind, f"S4 groups K{K}", H["groups_S4"][K], [g[0][f"{lab}_n"] for lab in GROUP_LABELS] if g else None)
        r1g = [x for x in out["T4"] if x["method"] == "R1" and x["K"] == K]
        par.add(kind, f"R1 K{K} G3 fixes (S4)", 0, r1g[0]["G3_fixes"] if r1g else None)
    r = T1.get(("R1", 20)) or {}
    par.add(kind, "R1 K20 hit@1/3/5/10/20", list(H["R1_K20_hits"].values()), [r.get(f"hit@{k}") for k in H["R1_K20_hits"]])
    par.add(kind, "R1 K20 MRR (4 dp)", H["R1_K20_mrr_4dp"], None if r.get("mrr") is None else round(r["mrr"], 4))
    T3 = {(x["first"], x["second"], x["K"]): x for x in out["T3"]}
    for K, d in H["R1_vs_A1"].items():
        x = T3.get(("R1", "A1", K)) or {}
        par.add(kind, f"R1 vs A1 K{K}: unique corrections R1 / A1", list(d["uc"]),
                [x.get("unique_corrections_first"), x.get("unique_corrections_second")])
        par.add(kind, f"R1 vs A1 K{K}: unique preservations R1 / A1", list(d["up"]),
                [x.get("unique_preservations_first"), x.get("unique_preservations_second")])
        par.add(kind, f"R1 vs A1 K{K}: both correct on Drex errors", d["shared_corrections"], x.get("shared_corrections"))
        par.add(kind, f"R1 vs A1 K{K}: both preserve a correct Drex answer", d["shared_preservations"],
                x.get("shared_preservations"))
        if "both_break" in d:
            par.add(kind, f"R1 vs A1 K{K}: both break / same wrong / different wrong",
                    [d["both_break"], d["both_break_same"], d["both_break_different"]],
                    [x.get("both_break"), x.get("both_break_same_wrong"), x.get("both_break_different_wrong")])
    for mid, d in H["ablation"].items():
        r = T1.get((mid, ABLATION_K))
        if r is None:
            par.skipped(kind, f"{mid} fixes / breaks", "saved Phase 1B row unavailable")
            continue
        par.add(kind, f"{mid} fixes / breaks", [d["fixes"], d["breaks"]], [r["fixes"], r["breaks"]])
        x = T3.get((mid, "R1", ABLATION_K)) or {}
        par.add(kind, f"{mid} vs R1 K5: only {mid} / only R1 correct", list(d["vs_R1"]),
                [x.get("unique_corrections_first", 0) + x.get("unique_preservations_first", 0),
                 x.get("unique_corrections_second", 0) + x.get("unique_preservations_second", 0)])
    x = next((t for t in out["T2"] if t["first"] == "R1" and t["second"] == "A1" and t["K"] == "20 vs 5"), None)
    c = H["cross_k_R1K20_vs_A1K5"]
    r20, a5 = T1.get(("R1", 20)) or {}, T1.get(("A1", 5)) or {}
    par.add(kind, "R1 K20 vs A1 K5: net", c["net"], None if x is None else x["net"])
    par.add(kind, "R1 K20 vs A1 K5: fix difference vs Drex", c["fix_difference"],
            None if not r20 or not a5 else r20["fixes"] - a5["fixes"])
    par.add(kind, "R1 K20 vs A1 K5: fewer breaks vs Drex", c["fewer_breaks"],
            None if not r20 or not a5 else a5["breaks"] - r20["breaks"])
    r3 = out.get("R3_K5") or {}
    par.add(kind, "Phase 1 primary R3 K5 correct / fixes / breaks (saved summary)",
            [H["R3_K5"]["correct"], H["R3_K5"]["fixes"], H["R3_K5"]["breaks"]],
            [r3.get("correct"), r3.get("fixes"), r3.get("breaks")])


# ----------------------------------------------------------------------------------------------------------------------
# computation
# ----------------------------------------------------------------------------------------------------------------------
def gate(par):
    return [x for x in par.failures]


def compute(np, args):
    """Stage 1 (gate) then stage 2 (new methods). Raises Phase1DError on input failures; returns the results with the
    parity ledger. Stage 2 runs only when stage 1 has no failure."""
    exp = Path(args.export_dir)
    ks = sorted({int(k) for k in str(args.ks).split(",") if k.strip()})
    D = P1C.load_export(np, exp)
    if not ks or any(k < 2 or k > D["kmax"] for k in ks):
        fail(f"--ks must be within 2..{D['kmax']}")
    par = P1C.Parity()
    check_export(np, D, par)
    outer, inner, fold_sizes = validate_folds(np, D, par)
    nf = R.N_OUTER
    fit_dir = find_dir(exp, "fit", args.fit_dir, True)
    F = P1C.load_fit(np, D, fit_dir)
    p1b_dir = find_dir(exp, "phase1b", args.phase1b_dir, False)
    p2_dir = find_dir(exp, "phase1c2", args.phase1c2_dir, bool(args.validate_historical))
    gold, codes, n = D["gold"], D["codes"], D["n"]
    drex_right = codes[:, 0] == gold
    D["drex_right"] = drex_right
    boot = P1C.Boot(np, D["group"])
    picks, orders, T1, T1f, T4, T5, T6, T7, ranks_new, srv = {}, {}, [], [], [], [], [], [], {}, {}
    X, P, groups = {}, {}, {}

    def record(mid, K, pick_pos=None, order=None, pick_codes=None):
        if pick_codes is None:
            pick_codes = codes[np.arange(n), pick_pos]
        picks[(mid, K)] = pick_codes
        orders[(mid, K)] = order
        row, folds, nr = evaluate(np, D, K, mid, pick_codes, order, outer, nf)
        T1.append(row)
        T1f.extend(folds)
        if nr is not None:
            ranks_new[(mid, K)] = nr
        g = groups[K]
        right = pick_codes == gold
        T4.append({"method": mid, "K": K, **{f"{lab}_n": int(m.sum()) for lab, m in zip(GROUP_LABELS, g)},
                   "G1_breaks": int((g[0] & ~right).sum()), "G2_fixes": int((g[1] & right).sum()),
                   "G3_fixes": int((g[2] & right).sum()), "G4_fixes": int((g[3] & right).sum())})

    # stage 1: inputs, historical rules, saved learned rankers, prior rows
    abl, abl_status = load_ablation(np, D, outer, p1b_dir) if 5 in ks else ({}, "not requested (K 5 not in --ks)")
    for K in ks:
        X[K] = prediction_inputs(np, D, K)
        pos, _ = P1C.preferences(np, D["ranks"], K)
        P[K] = {"pos": pos, "code": P1C.pref_codes(np, codes, pos)}
        groups[K] = P1C.four_groups(np, P[K]["code"], codes[:, 0], gold, D["g_rank"], K, SOURCES)
        A = fixed_rules(np, pos, n)
        record("A0", K, A["A0"], order=np.tile(np.arange(K), (n, 1)))
        for mid in ("A1", "A2", "A3"):
            record(mid, K, A[mid])
        _, fs_right = P1C.fsn_syn_policy(np, P[K]["code"], codes[:, 0], gold, K)
        par.add("internal", f"K{K} A1 equals ihca_phase1c.fsn_syn_policy (mentions differing)", 0,
                int(((picks[("A1", K)] == gold) != fs_right).sum()))
        for mid, srcs in (("A2", UNFUSED), ("A3", SOURCES)):
            cr, _ = P2.consensus_right(np, P[K]["code"], codes[:, 0], gold, srcs)
            par.add("internal", f"K{K} {mid} equals ihca_phase1c2.consensus_right (mentions differing)", 0,
                    int(((picks[(mid, K)] == gold) != cr).sum()))
        r1 = saved_r1(np, D, F, K, par)
        if r1 is None:
            T1.append(unavailable_row("R1", K, "unavailable: no saved R1 at this K"))
        else:
            record("R1", K, order=r1["order"], pick_codes=r1["pick"])
            par.add("saved R1", f"R1 K{K}: picks equal oof_mentions.csv (mentions differing)", 0,
                    int((r1["pick"] != F["picks"][("R1", K)]).sum()))
            par.add("saved R1", f"R1 K{K}: reference ranks equal oof_mentions.csv (mentions differing)", 0,
                    int((ranks_new[("R1", K)] != F["new_rank"][("R1", K)]).sum()))
            res = (F["summary"].get("results") or {}).get(f"R1_K{K}") or {}
            row = T1[-1]
            for k in P1C.HIT_KS:
                if f"hit@{k}" in res:
                    par.add("saved R1", f"R1 K{K}: hit@{k} equals the fit summary", res[f"hit@{k}"], row[f"hit@{k}"])
            if "mrr" in res:
                par.add("saved R1", f"R1 K{K}: MRR equals the fit summary (1e-6)", res["mrr"], row["mrr"], tol=1e-6)
            if "correct" in res:
                par.add("saved R1", f"R1 K{K}: correct equals the fit summary", res["correct"], row["correct"])
        if K == ABLATION_K:
            for mid in ABLATION_ROWS:
                if mid in abl:
                    a = abl[mid]
                    record(mid, K, order=a["order"], pick_codes=a["pick"])
                    s, row = a["summary"], T1[-1]
                    if s:
                        par.add("saved Phase 1B", f"{mid} correct equals the Phase 1B summary", s.get("correct"),
                                row["correct"])
                        vd = s.get("vs_drex") or {}
                        par.add("saved Phase 1B", f"{mid} fixes / breaks vs Drex equal the Phase 1B summary",
                                [vd.get("fixed"), vd.get("broken")], [row["fixes"], row["breaks"]])
                    else:
                        par.skipped("saved Phase 1B", f"{mid} summary", "no ablation entry in the Phase 1B summary")
                else:
                    T1.append(unavailable_row(mid, K, abl_status))
    S2 = load_phase1c2(np, p2_dir) if p2_dir else None
    files = phase1d_inputs(exp, fit_dir, p1b_dir, p2_dir)
    hash_rows, hash_counts = verify_hashes(exp, S2, files, p1b_dir, p2_dir, par)
    if S2 is not None:
        reproduce_phase1c2(np, boot, D, picks, ks, S2, par)
    else:
        par.skipped("phase1c2 reproduction", "Phase 1C.2 paired rows", "no phase1c2_* folder")
    res3 = (F["summary"].get("results") or {}).get("R3_K5") or {}
    tr3 = res3.get("transitions") or {}
    R3 = {"correct": res3.get("correct"), "fixes": tr3.get("fixed"), "breaks": tr3.get("broken"),
          "group_ci_pp": res3.get("group_ci_pp")} if res3 else None
    out = {"D": D, "ks": ks, "par": par, "fold_sizes": fold_sizes, "T1": T1, "T4": T4, "R3_K5": R3,
           "fit_dir": fit_dir, "p1b_dir": p1b_dir, "p2_dir": p2_dir, "abl_status": abl_status, "files": files,
           "T8": hash_rows, "hash_counts": hash_counts,
           "availability": availability(S2), "stage": 1}
    if args.validate_historical:
        # the historical gate needs R1 vs A1 and the cross-K row: compute just those paired rows now
        T2h, T3h = [], []
        for K in ks:
            for x, y in (("R1", "A1"),) + tuple((m, "R1") for m in ABLATION_ROWS if K == ABLATION_K):
                if (x, K) in picks and (y, K) in picks:
                    a, b = paired(np, boot, D, picks[(x, K)], picks[(y, K)], x, y, K, "historical")
                    T2h.append(a)
                    T3h.append(b)
        if ("R1", 20) in picks and ("A1", 5) in picks:
            a, _ = paired(np, boot, D, picks[("R1", 20)], picks[("A1", 5)], "R1", "A1", "20 vs 5", "historical")
            T2h.append(a)
        historical_checks(np, D, {**out, "T2": T2h, "T3": T3h}, par)
    if gate(par):
        return out
    # stage 2: new methods (scores frozen before evaluation)
    out["stage"] = 2
    ar = np.arange(n)

    def scored(mid, K, S_):
        o, diag = rounding_diag(np, S_, codes, gold)
        T7.append({"method": mid, "K": K, "n": n, **diag})
        record(mid, K, order=o, pick_codes=codes[ar, o[:, 0]])
    for K in ks:
        Xk = X[K]
        y = gold_index(np, D, K)
        for mid, S_ in (("B1", borda(np, Xk)), ("B2", rrf60(np, Xk, False)), ("B2w", rrf60(np, Xk, True))):
            scored(mid, K, S_)
        S, recs = fold_fusions(np, Xk, outer, nf)
        for rec in recs:
            T6.append({"K": K, "scaling": "label-free: all outer-training rows (F4, F3, F2, F4o, C final)", **rec})
        for mid in ("F4", "F3", "F2", "F4o"):
            scored(mid, K, S[mid])
        Se, recs = fold_fusions(np, Xk, outer, nf, eligible=(y >= 0))
        for rec in recs:
            T6.append({"K": K, "scaling": "label-dependent: outer-training mentions with the reference in the pool (F4e)",
                       **rec})
        scored("F4e", K, Se["F4"])
        for mid, base in (("C4", "F4"), ("C2", "F2")):
            Sc, recs = supervised_tradeoff(np, Xk, y, outer, inner, nf, SETS_F[base])
            scored(mid, K, Sc)
            for rec in recs:
                T5.append({"K": K, "method": mid, "fold": rec["fold"], "selected_alpha": rec["alpha"],
                           "denominator": rec["denominator"],
                           **{f"hits_alpha_{a:.1f}": h for a, h in zip(ALPHAS, rec["hits"])}})
        # internal identities of the scorer
        sc_all = [scales(np, Xk, outer != f)[0] for f in range(nf)]
        d05 = d00 = 0
        for f in range(nf):
            te = outer == f
            d05 += int((order_from_scores(np, fusion(np, Xk, SOURCES, 0.5, sc_all[f])[te]) !=
                        order_from_scores(np, S["F4"][te])).any(axis=1).sum())
            d00 += int((order_from_scores(np, fusion(np, Xk, SOURCES, 0.0, sc_all[f])[te]) !=
                        np.arange(K)[None, :]).any(axis=1).sum())
        par.add("internal", f"K{K} trade-off scorer at alpha 0.5 reproduces F4 (mentions differing)", 0, d05)
        par.add("internal", f"K{K} trade-off scorer at alpha 0 reproduces Drex's order (mentions differing)", 0, d00)
    # comparisons
    have = {(r["method"], r["K"]) for r in T1 if r.get("status") == "available"}
    T2, T3 = [], []
    for x, kx, y_, ky, role in comparison_plan(ks, have):
        Klab = kx if kx == ky else f"{kx} vs {ky}"
        a, b = paired(np, boot, D, picks[(x, kx)], picks[(y_, ky)], x, y_, Klab, role)
        T2.append(a)
        T3.append(b)
    # internal identities
    kind = "internal"
    for r in T1:
        if r.get("status") != "available":
            continue
        par.add(kind, f"{r['method']} K{r['K']}: correct - Drex correct = fixes - breaks",
                r["correct"] - int(drex_right.sum()), r["fixes"] - r["breaks"])
        if r["hit_k_invariant_vs_drex_for_k_ge"] is not None:
            for k in P1C.HIT_KS:
                if k >= r["K"]:
                    par.add(kind, f"{r['method']} K{r['K']}: hit@{k} equals Drex (k >= K)",
                            int(((D["g_rank"] >= 1) & (D["g_rank"] <= k)).sum()), r[f"hit@{k}"])
    for g in T4:
        par.add(kind, f"{g['method']} K{g['K']}: G4 fixes", 0, g["G4_fixes"])
        par.add(kind, f"{g['method']} K{g['K']}: groups partition the mentions", n,
                sum(g[f"{lab}_n"] for lab in GROUP_LABELS))
    for a, b in zip(T2, T3):
        par.add(kind, f"{a['comparison']} K{a['K']}: net = only first - only second", a["net"],
                a["only_first_correct"] - a["only_second_correct"])
        par.add(kind, f"{a['comparison']} K{a['K']}: signed components add to the net", a["net"], b["signed_sum"])
    for (mid, K), pk in picks.items():
        par.add(kind, f"{mid} K{K}: one held-out prediction per mention, inside Drex's top K", n,
                int(sum(1 for i in range(n) if len(pk) == n and pk[i] in set(codes[i, :K]))))
    srv["mentions"] = mention_rows(D, outer, ks, picks, ranks_new)
    out.update({"T1": T1, "T1_folds": T1f, "T2": T2, "T3": T3, "T4": T4, "T5": T5, "T6": T6, "T7": T7, "server": srv,
                "picks": picks})
    return out


def mention_rows(D, outer, ks, picks, ranks_new):
    rows = []
    for i, c in enumerate(D["ids"]):
        row = {"case_id": c, "note_id": D["note"][i], "outer_fold": int(outer[i]), "gold": D["gold"][i],
               "gold_rank": int(D["g_rank"][i])}
        for (mid, K), pk in sorted(picks.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            row[f"{mid}_K{K}_pick"] = pk[i]
            if (mid, K) in ranks_new:
                row[f"{mid}_K{K}_gold_rank"] = int(ranks_new[(mid, K)][i])
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------------------------------------------------
# outputs
# ----------------------------------------------------------------------------------------------------------------------
def provenance(args, R_, np):
    files = dict(R_["files"])
    return {"phase": "1D", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git": P1C.git_info(),
            "scripts_sha256": {f: P1C.sha256(HERE / f) for f in SCRIPTS},
            "inputs_sha256": {k: P1C.sha256(p) for k, p in sorted(files.items())},
            "options": {"ks": R_["ks"], "validate_historical": bool(args.validate_historical), "alphas": list(ALPHAS),
                        "alpha_fixed": ALPHA_FIXED, "rrf_k": RRF_K, "probability_floor": EPS, "sd": "population",
                        "sd_min": SD_MIN, "tie_decimals": TIE_DECIMALS, "bootstrap_draws": R.BOOT, "seed": R.SEED,
                        "main_contrast": f"{MAIN[0]} minus {MAIN[1]}, Hit@1, K = {MAIN[2]}"},
            "folders": {"export": R_["D"]["exp"].name, "fit": R_["fit_dir"].name,
                        "phase1b": R_["p1b_dir"].name if R_["p1b_dir"] else None,
                        "phase1c2": R_["p2_dir"].name if R_["p2_dir"] else None},
            "phase1b_ablation_rows": R_["abl_status"],
            "input_hash_counts": R_["hash_counts"], "python": platform.python_version(), "numpy": np.__version__}


def totals(items):
    return {"passed": sum(x["ok"] is True for x in items), "failed": sum(x["ok"] is False for x in items),
            "skipped": sum(x["ok"] is None for x in items)}


def by_kind(items):
    out = collections.OrderedDict()
    for x in items:
        d = out.setdefault(x["kind"], {"kind": x["kind"], "passed": 0, "failed": 0, "skipped": 0})
        d["passed" if x["ok"] is True else "failed" if x["ok"] is False else "skipped"] += 1
    return list(out.values())


TABLES = (("T1_methods", "T1"), ("T1_per_fold", "T1_folds"), ("T2_paired", "T2"), ("T3_split_by_drex", "T3"),
          ("T4_groups_S4", "T4"), ("T5_alpha_selection", "T5"), ("T6_scales", "T6"), ("T7_rounding", "T7"),
          ("T8_input_hashes", "T8"), ("availability", "availability"))


def fmt_ci(ci):
    try:
        return f"{float(ci[0]):+.2f} to {float(ci[1]):+.2f}"
    except (TypeError, ValueError, IndexError, KeyError):
        return str(ci)


def report_md(R_, prov):
    par = R_["par"]
    T1, T2 = R_["T1"], R_["T2"]
    L = ["# R2-SURF Phase 1D: fixed fusion, one learned trade-off and saved learned rankers (exploratory)", "",
         f"Created {prov['created_utc']}; commit {(prov['git'] or {}).get('commit')}; working tree clean: "
         f"{(prov['git'] or {}).get('working_tree_clean')}. K {R_['ks']}. Folders: {prov['folders']}.", "",
         "Exploratory comparisons on a previously examined cohort (1C.2 and earlier results informed the design). "
         "Intervals are paired note-bootstrap percentiles (5,000 whole-note draws, seed 20261213) conditional on the saved "
         "out-of-fold predictions: they omit retraining, reselection and split variability, and the magnitude and "
         "direction of any coverage error are unknown. An interval that includes zero is inconclusive about direction; "
         "it does not show equivalence, sufficiency or absence of benefit. "
         f"{len(set(R_['D']['group']))} notes; patient overlap unknown.", ""]
    L.append("## Validation ledger\n")
    L.append(P1C.md_table(by_kind(par.items), ["kind", "passed", "failed", "skipped"]))
    L.append("")
    hc = R_["hash_counts"]
    L.append("## Input hashes against the Phase 1C.2 record (T8)\n")
    L.append(f"Expected (recorded by Phase 1C.2) {hc['expected']}; matched {hc['matched']}; mismatched "
             f"{hc['mismatched']}; recorded but file not found {hc['recorded_file_missing']}; read by Phase 1D without "
             f"a recorded hash {hc['read_without_recorded_hash']} (unverified, not counted as verified).\n")
    L.append(P1C.md_table(R_["T8"], ["file", "read_by_phase1d", "status", "note"]))
    L.append("")
    main = next((t for t in T2 if t["role"] == "main exploratory"), None)
    L.append("## Main exploratory contrast (D1): saved R1 minus F4, Hit@1, K = 5\n")
    if main:
        verdict = ("the interval includes zero: inconclusive about direction" if main["interval_includes_zero"] else
                   "the interval excludes zero (exploratory, not independent validation)")
        L.append(f"R1 {main['first_correct']} vs F4 {main['second_correct']}; only R1 right {main['only_first_correct']}, "
                 f"only F4 right {main['only_second_correct']}; net {main['net']:+d} ({main['diff_pp']:+.2f} pp), 95% "
                 f"interval {main['ci_low_pp']:+.2f} to {main['ci_high_pp']:+.2f}; {verdict}.\n")
    else:
        L.append("Not computed (R1 or F4 at K = 5 unavailable).\n")
    r3 = R_.get("R3_K5")
    if r3:
        L.append("## Historical Phase 1 primary claim (kept separate, not re-analysed)\n")
        L.append(f"R3 at K = 5 vs frozen Drex, from the saved fit summary: {r3['correct']} correct, {r3['fixes']} fixes, "
                 f"{r3['breaks']} breaks, note interval {fmt_ci(r3['group_ci_pp'])} pp.\n")
    cols1 = ["family", "method", "output", "status", "correct", "hit@1", "hit@3", "hit@5", "hit@10", "hit@20", "mrr",
             "fixes", "breaks", "preservations", "wrong_to_different_wrong", "net_vs_drex"]
    for K in R_["ks"]:
        L.append(f"## T1 methods, K = {K}\n")
        L.append("Hit@k for k >= K equals Drex for every full ranker (ranks beyond K keep Drex's order). Winner-only "
                 "rules report Hit@1 only.\n")
        L.append(P1C.md_table([r for r in T1 if r["K"] == K], cols1))
        L.append("")
    cols2 = ["role", "comparison", "K", "first_correct", "second_correct", "only_first_correct", "only_second_correct",
             "both_wrong_different_picks", "net", "diff_pp", "ci_low_pp", "ci_high_pp", "notes_first_better", "notes_tied",
             "notes_second_better", "net_without_best_note", "pp_without_best_note"]
    L.append("## T2 paired comparisons\n")
    L.append(P1C.md_table(T2, cols2))
    L.append("\n## T3 split by original Drex correctness\n")
    L.append(P1C.md_table(R_["T3"], ["comparison", "K", "unique_corrections_first", "unique_corrections_second",
                                     "shared_corrections", "unique_preservations_first", "unique_preservations_second",
                                     "shared_preservations", "both_break", "both_break_same_wrong",
                                     "both_break_different_wrong"]))
    L.append("\n## T4 S4 groups (fixed per K before comparing methods; evaluation only)\n")
    L.append("G4 fixes are 0 by construction. G3 fixes (no source prefers the reference) can be non-zero for any "
             "scorer that combines sources; zero R1 G3 fixes is an observed IH-CA value, not an invariant.\n")
    L.append(P1C.md_table(R_["T4"], ["method", "K", "G1_n", "G1_breaks", "G2_n", "G2_fixes", "G3_n", "G3_fixes", "G4_n",
                                     "G4_fixes"]))
    L.append("\n## T5 alpha selection (C4, C2) per K and outer fold: pooled inner validation hits\n")
    L.append(P1C.md_table(R_["T5"], ["K", "method", "fold", "selected_alpha", "denominator"] +
                          [f"hits_alpha_{a:.1f}" for a in ALPHAS]))
    L.append("\n## T6 scales per K and outer fold\n")
    L.append("A nominal 0.5 / 0.5 blend need not give equal influence: sd_D is 1 by construction, sd_T_* depends on "
             "source correlations.\n")
    L.append(P1C.md_table(R_["T6"], ["K", "scaling", "fold", "training_mentions", "training_rows",
                                     "fraction_at_probability_floor", "sd_L", "sd_xd", "sd_rrf", "sd_csv", "sd_fsn",
                                     "sd_syn", "constant_features", "sd_D", "sd_T_F4", "sd_T_F3", "sd_T_F2"]))
    L.append("\n## T7 numerical rounding diagnostic (new methods)\n")
    L.append(f"New-method scores are ordered after rounding to {TIE_DECIMALS} decimals, ties to the earlier Drex rank. "
             "This table counts mentions whose top-1 pick, top-1 correctness or full within-pool order would differ "
             "with unrounded scores (stable order). Saved R1 and Phase 1B orders are used unchanged and are not "
             "listed.\n")
    flagged = [r for r in R_["T7"] if r["top1_differs"]]
    if flagged:
        L.append("**FLAG: rounding changed the top-1 prediction for " +
                 ", ".join(f"{r['method']} K{r['K']} ({r['top1_differs']} mentions, {r['top1_correctness_differs']} "
                           "with changed correctness)" for r in flagged) + ".**\n")
    else:
        L.append("Rounding changed no top-1 prediction.\n")
    L.append(P1C.md_table(R_["T7"], ["method", "K", "n", "top1_differs", "top1_correctness_differs",
                                     "ranking_differs"]))
    L.append("\n## Availability of earlier aggregate fields (recorded, not recomputed)\n")
    L.append(P1C.md_table(R_["availability"], ["item", "source", "available", "rows"]))
    L.append("")
    return "\n".join(L)


def appendix_md(R_, prov):
    L = ["# R2-SURF Phase 1D: validation ledger (all checks)", "",
         f"Created {prov['created_utc']}. Scripts sha256: {prov['scripts_sha256']}", ""]
    L.append(P1C.md_table(R_["par"].items, ["kind", "check", "expected", "actual", "ok", "note"]))
    return "\n".join(L) + "\n"


def write_outputs(R_, out, prov):
    out.mkdir(parents=True, exist_ok=True)
    for name, key in TABLES:
        if R_.get(key):
            P1C.write_csv(out / f"p1d_{name}.csv", R_[key])
    P1C.write_csv(out / "p1d_validation_ledger.csv", R_["par"].items)
    S = {"provenance": prov, "n": R_["D"]["n"], "ks": R_["ks"], "totals": totals(R_["par"].items),
         "by_kind": by_kind(R_["par"].items), "ledger": R_["par"].items, "R3_K5_saved": R_.get("R3_K5"),
         "tables": {key: R_.get(key) for _, key in TABLES}}
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=P1C.jsonable))
    (out / "run_metadata.json").write_text(json.dumps(prov, indent=1, default=P1C.jsonable))
    (out / "report.md").write_text(report_md(R_, prov))
    (out / "report_appendix.md").write_text(appendix_md(R_, prov))
    srv = out / "server_only"
    srv.mkdir(exist_ok=True)
    P1C.write_csv(srv / "p1d_mentions.csv", R_["server"]["mentions"])
    (srv / "README.txt").write_text("Mention-level rows with case and note ids. Keep on the approved server; do not "
                                    "share.\n")


def write_failures(out, failures, totals_=None, prov=None):
    """Sanitised: check names, counts and numerical discrepancies only."""
    out.mkdir(parents=True, exist_ok=True)
    keep = [{k: x.get(k) for k in ("kind", "check", "expected", "actual")} for x in failures]
    S = {"phase": "1D", "status": "stopped before any new method report", "failures": keep, "totals": totals_,
         "scripts_sha256": (prov or {}).get("scripts_sha256"), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                            time.gmtime())}
    (out / "parity_failures.json").write_text(json.dumps(S, indent=1, default=P1C.jsonable))


def resolve_out(args):
    exp = Path(args.export_dir)
    out = Path(args.out_dir) if args.out_dir else exp / f"phase1d_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    if out.exists() and any(out.iterdir()):
        fail("the output folder exists and is not empty")
    return out


def run(args, np):
    out = resolve_out(args)
    try:
        R_ = compute(np, args)
    except Phase1CError as e:
        write_failures(out, [{"kind": "input", "check": str(e)}])
        raise
    par = R_["par"]
    fails = gate(par)
    if fails:
        prov = {"scripts_sha256": {f: P1C.sha256(HERE / f) for f in ("ihca_phase1d.py",)}}
        write_failures(out, fails, totals(par.items), prov)
        for x in fails:
            print(f"  FAILED [{x['kind']}] {x['check']}: expected {x['expected']}, got {x['actual']}")
        fail(f"{len(fails)} check(s) failed at stage {R_['stage']}; details in {out.name}/parity_failures.json; "
             "no report written")
    prov = provenance(args, R_, np)
    write_outputs(R_, out, prov)
    return out, R_


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--fit-dir", default=None, help="default: the only fit_* folder of the export")
    ap.add_argument("--phase1b-dir", default=None, help="default: the only phase1b_* folder (optional K = 5 rows)")
    ap.add_argument("--phase1c2-dir", default=None, help="default: the only phase1c2_* folder (needed for history)")
    ap.add_argument("--ks", default="5,10,20")
    ap.add_argument("--out-dir", default=None, help="default: <export>/phase1d_<UTC> (must not exist or be empty)")
    ap.add_argument("--validate-historical", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    import numpy as np
    t0 = time.time()
    try:
        out, R_ = run(args, np)
    except Phase1CError as e:
        sys.exit(f"STOPPED: {e}")
    t = totals(R_["par"].items)
    print(f"Phase 1D: {R_['D']['n']} mentions, {len(set(R_['D']['group']))} notes, K {R_['ks']}; wrote {out.name} "
          f"({time.time() - t0:.0f}s)")
    print(f"  checks: {t['passed']} passed, {t['failed']} failed, {t['skipped']} skipped")
    for r in by_kind(R_["par"].items):
        print(f"    {r['kind']}: {r['passed']} passed, {r['failed']} failed, {r['skipped']} skipped")
    print(f"  input hashes: {R_['hash_counts']}")
    fl = [f"{r['method']} K{r['K']}: {r['top1_differs']}" for r in R_["T7"] if r["top1_differs"]]
    print("  rounding: " + ("FLAG top-1 changed for " + ", ".join(fl) if fl else "no top-1 prediction changed"))
    m = next((x for x in R_["T2"] if x["role"] == "main exploratory"), None)
    if m:
        print(f"  main (exploratory): R1 - F4 at K 5: net {m['net']:+d}, {m['diff_pp']:+.2f} pp "
              f"[{m['ci_low_pp']:+.2f}, {m['ci_high_pp']:+.2f}]")


if __name__ == "__main__":
    main()
