#!/usr/bin/env python3
"""IH-CA ranker, Experiment 1 of IHCA_experiments.md: can a small learned correction to Drex's top K, using only stored
outputs, raise top-1? Drex only, CPU only, no new model calls. Adapted from the analysis's ihca_ranker.py (see
ihca_ranker_understanding.md for the review and the decisions taken).

  # 1. export: one row per candidate (Drex +-500 top 20 of every mention) + frozen note-grouped folds. Standard library.
  python3 ihca_ranker.py export --win-run RESULTS/gemini500/drex_med_desc_notewin500 \
                                --nonote-run RESULTS/gemini500/drex_med_desc_500 [--out-dir DIR]
  # 2. fit: R0-R3 at K = 3, 5, 10, 20 with nested grouped CV; out-of-fold picks, coefficients, report. Needs NumPy.
  ~/DecisionModels/miniforge3/envs/realdata-drex/bin/python ihca_ranker.py fit --export-dir DIR

Models (each re-scores Drex's top K by log p500 + w . x, argmax; ties to Drex's order):
  R0  Drex (w = 0)
  R1  + 1/sqrt(rank) in the fused list and in csv_dense / snomed_fsn / snomed_syn (500-code lists, 501 = absent)
  R2  + no-note shift: clip(log p0 - log p500, -6, 6)
  R3  + unspecified flag, unspecified x shift, expanded x shift            (primary at K = 5, declared beforehand)
Fit: conditional logit on mentions whose reference is in the top K, L2 toward w = 0, slope on log p500 >= 0.05;
lambda in {1, 0.1, 0.01, 0.001} by inner 4-fold grouped accuracy (ties to the larger); outer 5 folds by note; folds
frozen at export and shared by every model and K. Features other than log p500 are standardized on the training rows
of each fit (decision 1). Newton's method (NumPy only; no SciPy on the server).

Outputs stay on the server (they hold entity and note ids, never text): <export-dir>/candidates.csv, folds.json,
export_meta.json; <export-dir>/fit_<UTC>/oof_mentions.csv, oof_candidates.csv, coefficients.csv, summary.json,
report.md. The console gets counts and rates only.
"""
import argparse
import collections
import csv
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

KMAX = 20
KS = (3, 5, 10, 20)
PRIMARY = ("R3", 5)
N_OUTER, N_INNER = 5, 4
PENALTIES = (1.0, 0.1, 0.01, 0.001)       # largest first: argmax takes the first best, so ties go to more shrinkage
SLOPE_FLOOR = -0.95                       # w[log p500] >= -0.95, i.e. slope on Drex's own log score >= 0.05
EPS = 1e-12
FEATURES = ("log_p500", "rrf", "csv", "fsn", "syn", "no_note_shift", "unspecified", "unspecified_x_shift",
            "changed_x_shift")
MODELS = {"R0": 0, "R1": 5, "R2": 6, "R3": 9}   # number of leading FEATURES used
BANDS = ((0.0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.97), (0.97, 1.01))
BOOT, SEED = 5000, 20261213
# the audited IH-CA baseline (ihca_ranker_understanding.md section 7a): export and fit stop on any difference
EXPECTED = {"mentions": 1095, "notes": 79, "top1": 680, "in_top": {3: 909, 5: 977, 10: 1022, 20: 1044},
            "changed": 686, "nonote_top1": 658}
RAW_SOURCES = {"csv_rank": "csv_dense", "fsn_rank": "snomed_fsn", "syn_rank": "snomed_syn"}
COLUMNS = ("case_id", "note_id", "group_id", "batch_id", "entity_repeat", "entity_repeat_note", "gold",
           "gold_unspecified", "changed", "no_note_pick",
           "gold_rank", "gold_rank_nonote", "drex_p1", "drex_rank", "code", "p500", "p0", "rrf_rank", "csv_rank",
           "fsn_rank", "syn_rank", "unspecified")


def stop(msg):
    sys.exit(f"STOPPED: {msg}")


# ----------------------------------------------------------------------------------------------------------------------
# folds (pure Python, deterministic): scikit-learn GroupKFold's rule, biggest group first to the lightest fold; ties
# between equal-sized groups by group id, ties between equally light folds to the lower fold number
# ----------------------------------------------------------------------------------------------------------------------
def group_folds(sizes, k):
    """{group: fold} for {group: number of mentions}."""
    if len(sizes) < k:
        stop(f"{len(sizes)} groups cannot make {k} folds")
    load, out = [0] * k, {}
    for g in sorted(sizes, key=lambda g: (-sizes[g], str(g))):
        f = min(range(k), key=lambda i: (load[i], i))
        load[f] += sizes[g]
        out[g] = f
    return out


# ----------------------------------------------------------------------------------------------------------------------
# export
# ----------------------------------------------------------------------------------------------------------------------
def cmd_export(args):
    import lh_core
    from decision_eval import load_descriptions, merged_context
    from drex_errors import dotless
    from ihca_audit import load_run, ranking, sha

    W = load_run(args.win_run, args.source, args.order, args.dm)
    N = load_run(args.nonote_run, args.source, args.order, args.dm)
    bw, bn = W["build"], N["build"]
    for key in ("src_sha256", "descriptions_sha256", "option_text", "top", "synonyms"):
        if bw.get(key) != bn.get(key):
            stop(f"the two runs differ in {key}")
    if bw.get("note_mode") != "window" or bn.get("note_mode") is not None:
        stop(f"expected a note-window run and a no-note run, got {bw.get('note_mode')} / {bn.get('note_mode')}")
    for name, R in (("window", W), ("no-note", N)):
        if R["sha_ok"] is False:
            stop(f"{name} run: predictions were not made from its requests.jsonl")
    files = {}
    for key, skey in (("src", "src_sha256"), ("descriptions", "descriptions_sha256"), ("notes", "notes_sha256")):
        path = bw.get(key)
        if not path or not Path(path).is_file() or sha(path) != bw.get(skey):
            stop(f"{key} file of the window run missing or changed since the build ({path})")
        files[key] = path
    data = {str(d["entity_id"]): d for d in json.load(open(files["src"], encoding="utf8"))}
    desc = load_descriptions(files["descriptions"])
    unspec = {}
    for code, text in desc.items():
        unspec.setdefault(dotless(code), "unspecified" in text.lower())
    batch = {}
    with open(files["notes"], encoding="utf8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                batch[str(rec["note_id"])] = str(rec.get("batch_id", ""))

    ents = sorted(W["by_entity"])
    squash = lambda t: " ".join((t or "").lower().split())    # noqa: E731
    text_n = collections.Counter(squash(data[e]["entity_text"]) for e in ents if e in data)
    text_note_n = collections.Counter((str(W["by_entity"][e][0].get("note_id")), squash(data[e]["entity_text"]))
                                      for e in ents if e in data)
    if set(ents) != set(N["by_entity"]):
        stop("the two runs hold different entities")
    rows, per_note, counts = [], collections.Counter(), collections.Counter()
    for e in ents:
        rw, pw = W["by_entity"][e]
        rn, pn = N["by_entity"][e]
        if pw is None or pn is None:
            stop(f"a mention has no ok prediction in one run ({sum(W['by_entity'][x][1] is None for x in ents)} / "
                 f"{sum(N['by_entity'][x][1] is None for x in ents)} missing)")
        if rw["gt_code"] != rn["gt_code"] or rw["codes"] != rn["codes"] or \
                rw["record"]["questions"][lh_core.QUESTION_ID]["criteria"] != rn["record"]["questions"][lh_core.QUESTION_ID]["criteria"]:
            stop("a mention's reference, option list or option text differs between the runs")
        d = data.get(e)
        if d is None or d["ground_truth_codes"][0] != rw["gt_code"] or d["rankings"][args.source][:len(rw["codes"])] != rw["codes"]:
            stop("a mention does not match the entity file")
        order_w, order_n = ranking(rw, pw), ranking(rn, pn)
        if len(order_w) < KMAX:
            stop(f"a list has fewer than {KMAX} options")
        gold = rw["gt_code"]
        changed = int(merged_context(d["entity_text"], d.get("query_text") or "") != d["entity_text"].strip())
        note = str(rw.get("note_id"))
        per_note[note] += 1
        pos_rrf = {c: i for i, c in enumerate(rw["codes"], 1)}
        raw_pos = {k: {c: i for i, c in enumerate(d["rankings"].get(s) or [], 1)} for k, s in RAW_SOURCES.items()}
        g_rank = order_w.index(gold) + 1 if gold in order_w else 0
        g_rank_n = order_n.index(gold) + 1 if gold in order_n else 0
        counts["top1"] += g_rank == 1
        counts["nonote_top1"] += g_rank_n == 1
        counts["changed"] += changed
        for k in KS:
            counts[f"in_top{k}"] += 0 < g_rank <= k
        for r, c in enumerate(order_w[:KMAX], 1):
            if dotless(c) not in unspec:
                stop("a candidate code is missing from the index")
            rows.append({"case_id": e, "note_id": note, "group_id": note, "batch_id": batch.get(note, ""),
                         "entity_repeat": text_n[squash(d["entity_text"])],
                         "entity_repeat_note": text_note_n[(note, squash(d["entity_text"]))],
                         "gold": gold, "gold_unspecified": int(unspec.get(dotless(gold), False)), "changed": changed,
                         "no_note_pick": order_n[0], "gold_rank": g_rank, "gold_rank_nonote": g_rank_n,
                         "drex_p1": repr(pw["probabilities"][order_w[0]]), "drex_rank": r, "code": c,
                         "p500": repr(pw["probabilities"][c]), "p0": repr(pn["probabilities"][c]),
                         "rrf_rank": pos_rrf[c], **{k: raw_pos[k].get(c, 501) if raw_pos[k].get(c, 501) <= 500 else 501
                                                     for k in RAW_SOURCES},
                         "unspecified": int(unspec[dotless(c)])})
    got = {"mentions": len(ents), "notes": len(per_note), "top1": counts["top1"],
           "in_top": {k: counts[f"in_top{k}"] for k in KS}, "changed": counts["changed"], "nonote_top1": counts["nonote_top1"]}
    print(f"export: {json.dumps(got)}")
    if got != EXPECTED and not args.exploratory:
        stop(f"baseline differs from the audited one {json.dumps(EXPECTED)}; nothing was written")

    outer = group_folds(dict(per_note), N_OUTER)
    inner = {}
    for f in range(N_OUTER):
        inner[str(f)] = group_folds({g: n for g, n in per_note.items() if outer[g] != f}, N_INNER)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path(args.out_dir) if args.out_dir else W["run"].parent / f"ihca_ranker_{stamp}"
    if out.exists() and any(out.iterdir()):
        stop(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "candidates.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    lh_core.write_json_atomic(out / "folds.json", {
        "rule": "group = note_id (no patient/admission field; no shared id numbers or copied text, audit 2026-12-14); "
                "GroupKFold rule: largest group to the lightest fold, size ties by group id",
        "outer": outer, "inner": inner,
        "mentions_per_outer_fold": [sum(n for g, n in per_note.items() if outer[g] == f) for f in range(N_OUTER)]})
    lh_core.write_json_atomic(out / "export_meta.json", {
        "created_utc": stamp, "source": args.source, "order": args.order, "dm": args.dm, "kmax": KMAX,
        "win_run": str(W["run"]), "nonote_run": str(N["run"]),
        "win_requests_sha256": sha(W["run"] / "requests.jsonl"), "nonote_requests_sha256": sha(N["run"] / "requests.jsonl"),
        "win_predictions_sha256": sha(W["run"] / f"predictions_{args.dm}.jsonl"),
        "nonote_predictions_sha256": sha(N["run"] / f"predictions_{args.dm}.jsonl"),
        "src_sha256": bw["src_sha256"], "descriptions_sha256": bw["descriptions_sha256"], "notes_sha256": bw["notes_sha256"],
        "changed_rule": "decision_eval.merged_context: query differs from entity after strip, case-insensitive",
        "unspecified_rule": "'unspecified' in the index long description (case-insensitive), as drex_errors.py",
        "baseline": got, "exploratory": bool(args.exploratory)})
    print(f"wrote {out} (candidates.csv: {len(rows)} rows; folds: {[sum(n for g, n in per_note.items() if outer[g] == f) for f in range(N_OUTER)]} "
          f"mentions per outer fold)")


# ----------------------------------------------------------------------------------------------------------------------
# fit
# ----------------------------------------------------------------------------------------------------------------------
def fit_logit(np, X, off, y, lam, floor=SLOPE_FLOOR, tol=1e-7, max_iter=200):
    """Conditional logit: argmin_w mean_i -log softmax(off_i + X_i w)[y_i] + lam/2 |w|^2, w[0] >= floor. Projected
    Newton with backtracking (convex, a handful of parameters). X [n, K, d] holds only mentions with y >= 0."""
    n, k, d = X.shape
    rows = np.arange(n)

    def value(w):
        z = off + X @ w
        m = z.max(axis=1, keepdims=True)
        lse = (m[:, 0] + np.log(np.exp(z - m).sum(axis=1)))
        return (lse - z[rows, y]).mean() + 0.5 * lam * (w @ w), z, lse

    w = np.zeros(d)
    f, z, lse = value(w)
    info = {"iterations": 0, "converged": False, "at_floor": False}
    for it in range(1, max_iter + 1):
        p = np.exp(z - lse[:, None])
        xbar = np.einsum("ik,ikd->id", p, X)
        g = (xbar - X[rows, y]).mean(axis=0) + lam * w
        H = (np.einsum("ik,ikd,ike->de", p, X, X) - xbar.T @ xbar) / n + lam * np.eye(d)
        at = w[0] <= floor + 1e-12 and g[0] > 0
        free = np.ones(d, bool)
        if at:
            free[0] = False
        pg = np.where(free, g, 0.0)
        info.update(iterations=it - 1, grad_norm=float(np.abs(pg).max()), at_floor=bool(at))
        if np.abs(pg).max() < tol:
            info["converged"] = True
            break
        step = np.zeros(d)
        step[free] = -np.linalg.solve(H[np.ix_(free, free)], g[free])
        t, slope = 1.0, g @ step
        while True:
            cand = w + t * step
            cand[0] = max(cand[0], floor)
            fc, zc, lc = value(cand)
            if fc <= f + 1e-4 * t * slope or t < 1e-12:
                break
            t /= 2
        if fc > f + 1e-15:          # no progress possible (numerical floor reached)
            break
        w, f, z, lse = cand, fc, zc, lc
    else:
        info["iterations"] = max_iter
    info["loss"] = float(f)
    return w, info


def standardize(np, X, rows_mask):
    """(mean, sd) of every feature over the candidate rows of the selected mentions; log p500 (column 0) untouched."""
    flat = X[rows_mask].reshape(-1, X.shape[2])
    mu, sd = flat.mean(axis=0), flat.std(axis=0)
    mu[0], sd[0] = 0.0, 1.0
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def run_model(np, X, off, y, case_group, folds, d, standardized, changed):
    """Nested grouped CV for one model (first d features) at one K. Returns OOF picks [n], OOF scores [n, K], the outer
    fold of every mention, and one record per outer fold."""
    n, k = off.shape
    pick, scores, info = np.zeros(n, int), off.copy(), []
    outer = np.array([folds["outer"][g] for g in case_group])
    if d == 0:
        return pick, scores, outer, info
    Xd = X[:, :, :d]

    def fit_on(train_mask, lam):
        sel = train_mask & (y >= 0)          # eligible training mentions; standardization uses their candidate rows only
        if not sel.any():
            stop("no training mention has its reference in the top K")
        mu, sd = standardize(np, Xd, sel) if standardized else (np.zeros(d), np.ones(d))
        w, inf = fit_logit(np, (Xd[sel] - mu) / sd, off[sel], y[sel], lam)
        return w, mu, sd, inf

    def score(w, mu, sd, mask):
        return off[mask] + ((Xd[mask] - mu) / sd) @ w

    def logloss(sc, yy):
        ok = yy >= 0
        if not ok.any():
            return float("nan")
        sc, yy = sc[ok], yy[ok]
        m = sc.max(axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(sc - m).sum(axis=1))
        return float((lse - sc[np.arange(len(yy)), yy]).mean())

    for f in range(N_OUTER):
        te, tr = outer == f, outer != f
        inner = np.array([folds["inner"][str(f)].get(g, -1) for g in case_group])
        wins, losses, not_conv = [], [], 0
        for lam in PENALTIES:
            right, ll, m_ll = 0, 0.0, 0
            for j in range(N_INNER):
                w, mu, sd, inf = fit_on(tr & (inner != j), lam)
                not_conv += not inf["converged"]
                val = tr & (inner == j)
                sc = score(w, mu, sd, val)
                right += int((sc.argmax(axis=1) == y[val]).sum())       # pooled over the inner validation folds
                e = int((y[val] >= 0).sum())
                if e:
                    ll += logloss(sc, y[val]) * e
                    m_ll += e
            wins.append(right)
            losses.append(ll / m_ll if m_ll else float("nan"))
        lam = PENALTIES[int(np.argmax(wins))]          # accuracy only; ties to the larger penalty (listed first)
        w, mu, sd, inf = fit_on(tr, lam)
        s = score(w, mu, sd, te)
        scores[te], pick[te] = s, s.argmax(axis=1)
        tr_pick = score(w, mu, sd, tr).argmax(axis=1)
        raw = w / sd                       # coefficients on the unstandardized features (column 0 is never scaled)
        rec = {"fold": f, "penalty": lam, "inner_correct": dict(zip(map(str, PENALTIES), wins)),
               "inner_logloss": dict(zip(map(str, PENALTIES), losses)), "inner_fits_not_converged": not_conv,
               "train_mentions": int(tr.sum()), "train_eligible": int((tr & (y >= 0)).sum()),
               "train_correct": int((tr_pick == y[tr]).sum()), "train_drex_correct": int((y[tr] == 0).sum()),
               "test_mentions": int(te.sum()), "test_correct": int((pick[te] == y[te]).sum()),
               "test_drex_correct": int((y[te] == 0).sum()),
               "w_std": w.tolist(), "w_raw": raw.tolist(), "mean": mu.tolist(), "sd": sd.tolist(), **inf}
        if d >= 6:
            rec["effective"] = effective(np, raw.tolist(), d, Xd, changed, tr)
        info.append(rec)
    return pick, scores, outer, info


def effective(np, c, d, Xd, changed, rows):
    """The score's dependence on log p500 and log p0 implied by raw coefficients c (scaling undone; the centring cancels
    within a mention). With s = clip(log p0 - log p500, -6, 6): while the shift is not clipped, log p500 enters with
    slope 1 + c0 - b and log p0 with slope b, b = c_shift + c_unspec_x_shift * u + c_expanded_x_shift * e; where the
    shift is clipped, log p500 enters with 1 + c0 and log p0 not at all. For each (candidate unspecified u, mention
    expanded e) combination: its number of training candidate rows, the share clipped, the slopes, and whether the
    log p500 slope is negative."""
    shift = Xd[:, :, 5]
    un = Xd[:, :, 6] if d >= 9 else None
    out = []
    for u in (0, 1):
        for e in (0, 1):
            if d < 9 and (u, e) != (0, 0):
                continue
            mask = np.ones(shift.shape, bool) & rows[:, None]
            if d >= 9:
                mask &= (un == u) & (changed[:, None] == e)
            nrows = int(mask.sum())
            b = c[5] + (c[7] * u + c[8] * e if d >= 9 else 0.0)
            out.append({"unspecified": u if d >= 9 else "any", "expanded": e if d >= 9 else "any", "train_rows": nrows,
                        "share_clipped": float((np.abs(shift[mask]) >= 6).mean()) if nrows else None,
                        "slope_log_p500_unclipped": 1 + c[0] - b, "slope_log_p0_unclipped": b,
                        "slope_log_p500_clipped": 1 + c[0],
                        "negative_log_p500": bool(nrows and (1 + c[0] - b < 0 or 1 + c[0] < 0))})
    return out


def cmd_fit(args):
    import numpy as np
    from drex_errors import chapter

    exp = Path(args.export_dir)
    meta = json.loads((exp / "export_meta.json").read_text())
    folds = json.loads((exp / "folds.json").read_text())
    cases = collections.defaultdict(list)
    with open(exp / "candidates.csv", encoding="utf8", newline="") as fh:
        for r in csv.DictReader(fh):
            cases[r["case_id"]].append(r)
    ids = sorted(cases)
    for c in ids:
        cases[c].sort(key=lambda r: int(r["drex_rank"]))
        if [int(r["drex_rank"]) for r in cases[c]] != list(range(1, KMAX + 1)):
            stop("candidates.csv: a mention lacks ranks 1..20")
    first = [cases[c][0] for c in ids]
    n = len(ids)
    gold = np.array([r["gold"] for r in first])
    group = [r["group_id"] for r in first]
    batch = np.array([r["batch_id"] for r in first])
    repeat = np.array([int(r["entity_repeat"]) for r in first])
    repeat_note = np.array([int(r["entity_repeat_note"]) for r in first])
    changed = np.array([int(r["changed"]) for r in first])
    g_unspec = np.array([int(r["gold_unspecified"]) for r in first])
    g_rank = np.array([int(r["gold_rank"]) for r in first])            # 0 = not among the 255 options
    p1 = np.array([float(r["drex_p1"]) for r in first])
    nonote = np.array([r["no_note_pick"] for r in first])
    codes20 = np.array([[r["code"] for r in cases[c]] for c in ids])
    num = {k: np.array([[float(r[k]) for r in cases[c]] for c in ids]) for k in
           ("p500", "p0", "rrf_rank", "csv_rank", "fsn_rank", "syn_rank", "unspecified")}
    if not args.exploratory:
        base = {"mentions": n, "notes": len(set(group)), "top1": int((g_rank == 1).sum()),
                "in_top": {k: int(((g_rank >= 1) & (g_rank <= k)).sum()) for k in KS},
                "changed": int(changed.sum()), "nonote_top1": int((nonote == gold).sum())}
        if base != EXPECTED:
            stop(f"baseline {base} differs from the audited one")
    cat = lambda a, b: np.array([x[:3] == y_[:3] for x, y_ in zip(a, b)])          # noqa: E731
    chap = lambda a, b: np.array([chapter(x) is not None and chapter(x) == chapter(y_) for x, y_ in zip(a, b)])  # noqa: E731
    drex_pick = codes20[:, 0]
    base_right = drex_pick == gold
    bar = math.ceil(base_right.sum() + 0.02 * n - 1e-9)     # +2 points: 702 on IH-CA (680 + 22)
    groups_u, gid = np.unique(np.array(group), return_inverse=True)
    sizes = np.bincount(gid)
    rng = np.random.default_rng(SEED)
    boot = rng.multinomial(len(groups_u), np.ones(len(groups_u)) / len(groups_u), size=BOOT)

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = exp / f"fit_{stamp}"
    out.mkdir()
    ks = [int(k) for k in args.ks.split(",")]
    summary = {"export": meta, "settings": {"standardized": not args.no_standardize, "penalties": PENALTIES,
               "outer_folds": N_OUTER, "inner_folds": N_INNER, "slope_floor": 1 + SLOPE_FLOOR, "bootstrap": BOOT,
               "seed": SEED, "primary": list(PRIMARY), "features": FEATURES}, "results": {}}
    mfh = open(out / "oof_mentions.csv", "w", newline="", encoding="utf8")
    cfh = open(out / "oof_candidates.csv", "w", newline="", encoding="utf8")
    kfh = open(out / "coefficients.csv", "w", newline="", encoding="utf8")
    mw, cw, kw = csv.writer(mfh), csv.writer(cfh), csv.writer(kfh)
    mw.writerow(["model", "K", "case_id", "note_id", "batch_id", "fold", "gold", "drex_pick", "new_pick", "gold_rank_before",
                 "gold_rank_after", "drex_p1", "changed", "gold_unspecified", "entity_repeat", "entity_repeat_note"])
    cw.writerow(["model", "K", "case_id", "drex_rank", "code", "score", "new_rank"])
    kw.writerow(["model", "K", "fold", "penalty", "feature", "w_std", "w_raw", "iterations", "converged", "at_floor"])
    for K in ks:
        X_codes = codes20[:, :K]
        y = np.array([list(row).index(g) if g in row else -1 for row, g in zip(X_codes, gold)])
        p500, p0 = num["p500"][:, :K], num["p0"][:, :K]
        off = np.log(np.maximum(p500, EPS))
        shift = np.clip(np.log(np.maximum(p0, EPS)) - off, -6, 6)
        un = num["unspecified"][:, :K]
        X = np.stack([off] + [1 / np.sqrt(num[k][:, :K]) for k in ("rrf_rank", "csv_rank", "fsn_rank", "syn_rank")]
                     + [shift, un, un * shift, changed[:, None] * shift], axis=2)
        for model, d in MODELS.items():
            t0 = time.time()
            pick, scores, fold_of, finfo = run_model(np, X, off, y, group, folds, d, not args.no_standardize, changed)
            new = X_codes[np.arange(n), pick]
            right = new == gold
            # the reference's rank after reranking: its place in the new top K, or its old rank below K, or 0 (absent)
            order = np.argsort(-scores, axis=1, kind="stable")
            new_rank = np.where(y >= 0, np.array([list(o).index(t) + 1 if t >= 0 else 0 for o, t in zip(order, y)]), g_rank)
            delta = right.astype(int) - base_right.astype(int)
            net_g = np.bincount(gid, weights=delta)
            draws = 100 * (boot @ net_g) / (boot @ sizes)
            best = int(np.argmax(net_g))

            def trans(mask):
                a, b = base_right & mask, right & mask
                fix, brk = int((mask & ~base_right & right).sum()), int((mask & base_right & ~right).sum())
                return {"n": int(mask.sum()), "drex_correct": int(a.sum()), "new_correct": int(b.sum()), "fixed": fix,
                        "broken": brk, "net": fix - brk,
                        "wrong_to_wrong": int((mask & ~base_right & ~right & (new != drex_pick)).sum())}
            res = {"correct": int(right.sum()), "accuracy": float(right.mean()),
                   "delta_pp": float(100 * delta.mean()), "bar": bar, "meets_bar": bool(right.sum() >= bar),
                   **{f"hit@{k}": int(((new_rank >= 1) & (new_rank <= k)).sum()) for k in (1, 2, 3, 5, 10, 20)},
                   "rank2_errors_corrected": int(((g_rank == 2) & right).sum()),
                   "rank2_errors": int((g_rank == 2).sum()),
                   "correct_rank1_displaced": int((base_right & ~right).sum()),
                   "net_by_reference_rank": {lab: int(delta[(g_rank >= lo) & (g_rank <= hi)].sum()) if lo else
                                             int(delta[g_rank == 0].sum())
                                             for lab, lo, hi in (("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4),
                                                                 ("5", 5, 5), ("6-10", 6, 10), ("11-20", 11, 20),
                                                                 ("21-255", 21, 255), ("not in list", 0, 0))},
                   "mrr": float(np.where(new_rank > 0, 1 / np.maximum(new_rank, 1), 0).mean()),
                   "category@1": int(cat(new, gold).sum()), "chapter@1": int(chap(new, gold).sum()),
                   "transitions": trans(np.ones(n, bool)),
                   "group_ci_pp": np.percentile(draws, [2.5, 97.5]).tolist(),
                   "groups_positive": int((net_g > 0).sum()), "groups_negative": int((net_g < 0).sum()),
                   "net_without_best_group": int(net_g.sum() - net_g[best]),
                   "delta_pp_without_best_group": float(100 * (net_g.sum() - net_g[best]) / (n - sizes[best])),
                   "fixes_drex_pick_same_category": int(((delta == 1) & cat(drex_pick, gold)).sum()),
                   "fixes_drex_pick_other_category": int(((delta == 1) & ~cat(drex_pick, gold)).sum()),
                   "breaks_new_pick_same_category": int(((delta == -1) & cat(new, gold)).sum()),
                   "breaks_new_pick_other_category": int(((delta == -1) & ~cat(new, gold)).sum()),
                   "net_by_promoted_drex_rank": {str(r + 1): int(delta[pick == r].sum()) for r in range(1, K)},
                   "by_reference": {"unspecified": trans(g_unspec == 1), "specific": trans(g_unspec == 0)},
                   "by_expansion": {"expanded": trans(changed == 1), "unchanged": trans(changed == 0)},
                   "by_drex_confidence": {f"[{lo},{min(hi, 1)})": trans((p1 >= lo) & (p1 < hi)) for lo, hi in BANDS},
                   "by_batch": {(str(b) or "(none)"): trans(batch == b) for b in sorted(set(batch))},
                   "by_entity_occurrence": {"unique in dataset": trans(repeat == 1), "repeated in dataset": trans(repeat > 1),
                                            "repeated within its note": trans(repeat_note > 1)},
                   "by_fold": {str(f): trans(fold_of == f) for f in range(N_OUTER)},
                   "folds": finfo, "seconds": round(time.time() - t0, 1)}
            if finfo:
                W_ = np.array([f["w_std"] for f in finfo])
                R_ = np.array([f["w_raw"] for f in finfo])
                res["coefficients"] = {FEATURES[j]: {
                    "std_mean": float(W_[:, j].mean()), "std_sd": float(W_[:, j].std()),
                    "std_min": float(W_[:, j].min()), "std_max": float(W_[:, j].max()),
                    "same_sign_folds": int(max((W_[:, j] > 0).sum(), (W_[:, j] < 0).sum())),
                    "raw_mean": float(R_[:, j].mean())} for j in range(d)}
                res["penalties_by_fold"] = [f["penalty"] for f in finfo]
                res["train_vs_oof"] = [{"fold": f["fold"], "train_acc": f["train_correct"] / f["train_mentions"],
                                        "train_drex_acc": f["train_drex_correct"] / f["train_mentions"],
                                        "oof_acc": f["test_correct"] / f["test_mentions"],
                                        "oof_drex_acc": f["test_drex_correct"] / f["test_mentions"]} for f in finfo]
                res["negative_log_p500_folds"] = [f["fold"] for f in finfo if any(x["negative_log_p500"]
                                                                                   for x in f.get("effective", []))]
                res["optimizer"] = {"final_fits_converged": sum(f["converged"] for f in finfo),
                                    "final_fits": len(finfo),
                                    "inner_fits_not_converged": sum(f["inner_fits_not_converged"] for f in finfo),
                                    "max_grad_norm": max(f.get("grad_norm", 0) for f in finfo)}
                if res["optimizer"]["final_fits_converged"] < len(finfo) or res["optimizer"]["inner_fits_not_converged"]:
                    print(f"WARNING: {model} K {K}: {len(finfo) - res['optimizer']['final_fits_converged']} final and "
                          f"{res['optimizer']['inner_fits_not_converged']} inner fits did not converge (see summary.json)")
                for f in finfo:
                    for j in range(d):
                        kw.writerow([model, K, f["fold"], f["penalty"], FEATURES[j], repr(f["w_std"][j]),
                                     repr(f["w_raw"][j]), f["iterations"], f["converged"], f["at_floor"]])
            summary["results"][f"{model}_K{K}"] = res
            for i in range(n):
                mw.writerow([model, K, ids[i], group[i], batch[i], int(fold_of[i]), gold[i], drex_pick[i], new[i],
                             int(g_rank[i]), int(new_rank[i]), repr(float(p1[i])), int(changed[i]), int(g_unspec[i]),
                             int(repeat[i]), int(repeat_note[i])])
                rk = {int(t): r + 1 for r, t in enumerate(order[i])}
                for j in range(K):
                    cw.writerow([model, K, ids[i], j + 1, X_codes[i, j], repr(float(scores[i, j])), rk[j]])
            print(f"K {K:>2} {model}: correct {res['correct']} ({res['accuracy']:.4f}, {res['delta_pp']:+.2f} pp) fixed "
                  f"{res['transitions']['fixed']} broken {res['transitions']['broken']} net {res['transitions']['net']:+d} "
                  f"w2w {res['transitions']['wrong_to_wrong']} | CI [{res['group_ci_pp'][0]:+.2f}, {res['group_ci_pp'][1]:+.2f}] "
                  f"| without best note {res['net_without_best_group']:+d} | {res['seconds']}s", flush=True)
    mfh.close(); cfh.close(); kfh.close()
    summary["diagnostics_K5"] = diagnostics(np, codes20[:, :5], gold, nonote, changed, g_unspec, num, cat)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "report.md").write_text(report(summary, ks))
    print(f"wrote {out}")
    pr = summary["results"].get(f"{PRIMARY[0]}_K{PRIMARY[1]}")
    if pr:
        print(f"PRIMARY {PRIMARY[0]} at K {PRIMARY[1]}: {pr['correct']} correct (bar {pr['bar']}: {'met' if pr['meets_bar'] else 'not met'}), "
              f"net {pr['transitions']['net']:+d}, group CI {pr['group_ci_pp'][0]:+.2f} to {pr['group_ci_pp'][1]:+.2f} pp")


def diagnostics(np, codes, gold, nonote, changed, g_unspec, num, cat):
    """The analysis script's descriptive diagnostics on Drex's top 5 (no fitting)."""
    n = len(gold)
    drex = codes[:, 0]
    right, nn_right = drex == gold, nonote == gold
    hits = codes == gold[:, None]
    y = np.where(hits.any(1), hits.argmax(1), -1)
    same = cat(drex, gold)
    un5 = num["unspecified"][:, :5]

    def tr(old, new, mask):
        a, b = (old == gold) & mask, (new == gold) & mask
        return {"n": int(mask.sum()), "old_correct": int(a.sum()), "new_correct": int(b.sum()),
                "fixes": int((mask & (old != gold) & (new == gold)).sum()),
                "breaks": int((mask & (old == gold) & (new != gold)).sum())}
    out = {"no_note_to_window": {k: tr(nonote, drex, m) for k, m in
                                 {"all": np.ones(n, bool), "reference_unspecified": g_unspec == 1,
                                  "reference_specific": g_unspec == 0, "expanded": changed == 1,
                                  "unchanged": changed == 0}.items()}}
    broke = nn_right & ~right
    out["context_audit"] = {"either_right": int((nn_right | right).sum()),
                            "no_note_right_window_wrong_reference_unspecified": int((broke & (g_unspec == 1)).sum()),
                            "of_those_window_pick_specific": int((broke & (g_unspec == 1) & (un5[:, 0] == 0)).sum()),
                            "of_those_same_category": int((broke & (g_unspec == 1) & (un5[:, 0] == 0) & same).sum())}
    out["source_support"] = {}
    for key in ("rrf_rank", "csv_rank", "fsn_rank", "syn_rank"):
        r = num[key][:, :5]
        best = r.argmin(axis=1)
        p = np.where(r.min(axis=1) < 501, codes[np.arange(n), best], drex)
        out["source_support"][key] = {"best_in_five": tr(drex, p, np.ones(n, bool)),
                                      "rank1_in_five": int((r.min(axis=1) == 1).sum())}
    out["miss_structure"] = {name: {"same_category": int((m & same).sum()), "other_category": int((m & ~same).sum())}
                             for name, m in {"rank2": y == 1, "rank3": y == 2, "rank4_5": y >= 3, "outside5": y < 0}.items()}
    return out


def report(s, ks):
    R = s["results"]
    L = ["# IH-CA ranker, Experiment 1: results", "",
         f"Export {s['export']['created_utc']}; window run `{Path(s['export']['win_run']).name}`, no-note run "
         f"`{Path(s['export']['nonote_run']).name}`, source {s['export']['source']}, original order, Drex. All "
         f"{s['export']['baseline']['mentions']} mentions in every denominator; out-of-fold picks; 5 outer folds by note "
         f"(identical for every model and K), lambda by inner 4-fold accuracy; features standardized on training rows: "
         f"{s['settings']['standardized']}.",
         "",
         "Groups are notes (79). The data have no patient or admission field, and no two notes share an id number or "
         "copied text, but patient-level independence cannot be verified: if two notes belong to one patient, the "
         "out-of-fold estimates may be optimistic.", ""]
    p = R.get(f"{PRIMARY[0]}_K{PRIMARY[1]}")
    b = s["export"]["baseline"]
    if p:
        t = p["transitions"]
        L += ["## Primary comparison (declared before results): R3 at K = 5", "",
              f"- correct {p['correct']} of {b['mentions']} ({p['accuracy']:.4f}); Drex {b['top1']}; bar (+2 points) "
              f"{p['bar']}: **{'met' if p['meets_bar'] else 'not met'}**",
              f"- fixed {t['fixed']}, broken {t['broken']}, net {t['net']:+d}, wrong-to-wrong {t['wrong_to_wrong']}",
              f"- paired group bootstrap 95% interval {p['group_ci_pp'][0]:+.2f} to {p['group_ci_pp'][1]:+.2f} points "
              f"(fixed out-of-fold picks; no refit uncertainty)",
              f"- notes with net gain {p['groups_positive']}, with net loss {p['groups_negative']}; net without the most "
              f"favourable note {p['net_without_best_group']:+d} ({p['delta_pp_without_best_group']:+.2f} points)", ""]
    L += ["## All models and K (K other than 5 and models other than R3 are sensitivity/explanatory)", "",
          "| model | K | correct | Δ points | fixed | broken | net | w→w | hit@2 | hit@3 | hit@5 | hit@10 | hit@20 | MRR | cat@1 | chap@1 | group CI | net w/o best note | λ by fold |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for K in ks:
        for m in MODELS:
            r = R[f"{m}_K{K}"]
            t = r["transitions"]
            L.append(f"| {m} | {K} | {r['correct']} | {r['delta_pp']:+.2f} | {t['fixed']} | {t['broken']} | {t['net']:+d} | "
                     f"{t['wrong_to_wrong']} | {r['hit@2']} | {r['hit@3']} | {r['hit@5']} | {r['hit@10']} | {r['hit@20']} | "
                     f"{r['mrr']:.4f} | {r['category@1']} | {r['chapter@1']} | {r['group_ci_pp'][0]:+.2f} to "
                     f"{r['group_ci_pp'][1]:+.2f} | {r['net_without_best_group']:+d} | {r.get('penalties_by_fold', '—')} |")
    L += ["", "For a top-K reranker, hit@k for k ≥ K equals Drex's by construction.", ""]
    for K in ks:
        for m in ("R1", "R2", "R3"):
            r = R[f"{m}_K{K}"]
            L += [f"## {m}, K = {K}", ""]
            L.append(f"- fixes where Drex's wrong pick was in the reference's category {r['fixes_drex_pick_same_category']}, "
                     f"in another category {r['fixes_drex_pick_other_category']}; breaks to a code in the reference's "
                     f"category {r['breaks_new_pick_same_category']}, elsewhere {r['breaks_new_pick_other_category']}")
            L.append(f"- rank-2 errors corrected {r['rank2_errors_corrected']} of {r['rank2_errors']}; correct rank-1 "
                     f"predictions displaced {r['correct_rank1_displaced']}")
            L.append(f"- net by the reference's original Drex rank: {r['net_by_reference_rank']}")
            L.append(f"- net by the Drex rank of the promoted code: {r['net_by_promoted_drex_rank']}")
            for title, key in (("reference", "by_reference"), ("expansion", "by_expansion"),
                               ("Drex confidence", "by_drex_confidence"), ("batch", "by_batch"),
                               ("entity occurrence", "by_entity_occurrence"), ("outer fold", "by_fold")):
                L.append(f"- by {title}: " + "; ".join(
                    f"{k} n {v['n']}: {v['drex_correct']} → {v['new_correct']} (+{v['fixed']} −{v['broken']})"
                    for k, v in r[key].items()))
            L.append("- folds: " + "; ".join(
                f"fold {f['fold']} λ {f['penalty']} ({'converged' if f['converged'] else 'NOT converged'}; inner fits not "
                f"converged {f['inner_fits_not_converged']}; inner correct {f['inner_correct']}; inner log-loss "
                + json.dumps({k: round(v, 4) for k, v in f['inner_logloss'].items()}) + ")" for f in r["folds"]))
            L.append("- training vs out-of-fold accuracy (Drex on the same mentions): " + "; ".join(
                f"fold {t['fold']} train {t['train_acc']:.3f} ({t['train_drex_acc']:.3f}), out-of-fold {t['oof_acc']:.3f} "
                f"({t['oof_drex_acc']:.3f})" for t in r["train_vs_oof"]))
            L.append("- coefficients (standardized; mean, SD, folds with the majority sign): " + "; ".join(
                f"{k} {v['std_mean']:+.3f} ± {v['std_sd']:.3f} ({v['same_sign_folds']}/5)" for k, v in r["coefficients"].items()))
            if m != "R1":
                L.append(f"- folds where the effective slope on log p500 is negative for some applicable "
                         f"(unspecified, expanded) combination: {r['negative_log_p500_folds'] or 'none'}")
                for f in r["folds"]:
                    L.append(f"  - fold {f['fold']}: " + "; ".join(
                        f"u={x['unspecified']} e={x['expanded']} rows {x['train_rows']} clipped "
                        f"{(x['share_clipped'] or 0):.3f}: log p500 {x['slope_log_p500_unclipped']:+.3f} (clipped "
                        f"{x['slope_log_p500_clipped']:+.3f}), log p0 {x['slope_log_p0_unclipped']:+.3f}"
                        for x in f["effective"]))
            L.append("")
    L += ["## Diagnostics on Drex's top 5 (no fitting)", "", "```", json.dumps(s["diagnostics_K5"], indent=1), "```", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--win-run", required=True)
    e.add_argument("--nonote-run", required=True)
    e.add_argument("--source", default="rrf_csv+fsn+syn")
    e.add_argument("--order", default="original")
    e.add_argument("--dm", default="DREX")
    e.add_argument("--out-dir", default=None, help="default: <results>/<dataset>/ihca_ranker_<UTC time>")
    e.add_argument("--exploratory", action="store_true", help="made-up data: do not stop on the IH-CA baseline counts")
    f = sub.add_parser("fit")
    f.add_argument("--export-dir", required=True)
    f.add_argument("--ks", default=",".join(map(str, KS)))
    f.add_argument("--no-standardize", action="store_true", help="the reference script's unscaled features (parity checks)")
    f.add_argument("--exploratory", action="store_true", help="made-up data: do not stop on the IH-CA baseline counts")
    args = ap.parse_args()
    if args.cmd == "fit":
        bad = [k for k in args.ks.split(",") if not k.isdigit() or not 2 <= int(k) <= KMAX]
        if bad:
            stop(f"--ks values must be 2..{KMAX}: {bad}")
    {"export": cmd_export, "fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
