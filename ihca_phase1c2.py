#!/usr/bin/env python3
"""R2-SURF Phase 1C.2: original-file validation, uncertainty and residual errors on the frozen IH-CA ranker export.

Retrospective and read-only. Runs every Phase 1C.1 analysis (A-I, controls, bootstrap) and check through the unchanged
ihca_phase1c.py on the same frozen inputs, then adds the Phase 1C.2 work:
  1 original-file audit (--original-checks): hashes, joins, notes, RRF request order, Drex order and probabilities from
    the saved predictions, candidate ranks, list lengths, duplicates, case/dot normalisation, unrestricted own first
    picks measured from the lists and reconciled with the top-20 export;
  2 the gold-outside-K group (G4) at K = 20 by Drex rank 21-255 / absent, with source rank bins, the full fused list
    and presence across sources;
  3 21 paired note-bootstrap comparisons (FSN+SYN agreement, S3 and S4 consensus vs Drex; R1 vs each; R1 across K);
  4 the disagreement-matched control identity (expected breaks = observed breaks);
  5 Pearson and Spearman correlation of Drex p1 with p1 - p2 over unique mentions;
  6 R1 fixes and breaks by source preference (FSN x SYN states), groups vs R1 at every K;
  7 the G2 errors at K = 20 split A (R1 fixed) / B (left wrong) / C (B with >= 2 unfused sources favouring gold) / D,
    and the R1 score differences decomposed with each mention's saved outer-fold coefficients;
  8 tables for the Phase 1C.1 correction log.
No model is fitted, no inference is run, no prediction, threshold or feature is changed. The answer key is used only to
score fixed predictions and to form groups. Writes only to a new folder <export>/phase1c2_<UTC>/.

  ~/DecisionModels/miniforge3/envs/realdata-drex/bin/python ihca_phase1c2.py \
      --export-dir RESULTS/gemini500/ihca_ranker_<export time> [--fit-dir ...] [--phase1b-dir ...] \
      [--phase1c1-dir <export>/phase1c_<time>] [--ks 5,10,20] [--validate-historical] [--original-checks]

Check kinds. Phase 1C.1 kinds (export_meta, phase1, phase1b, internal, historical IH-CA, original) come from
ihca_phase1c.compute and are reported as the old set. New kinds: 'phase1c1 reproduction' (this run's 1C.1 tables and
checks against the prior 1C.1 summary.json, found by provenance), 'original audit', '1C.2 internal', 'score
reconstruction', 'historical IH-CA (1C.2)' (with --validate-historical) and 'derived expectation' (values derived in
earlier reports; a mismatch is reported, never a stop). Any other failure stops the run: parity_failures.json and
server_only/ are written, no report.

Shareable outputs (CSVs, summary.json, report*.md) hold counts, rates and codes only: no case or note ids, no text.
Mention-level rows go to server_only/ and stay on the server. The console prints counts.
"""
import argparse
import collections
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ihca_phase1c as P1C  # noqa: E402  (importing it reads no data)
import ihca_ranker as R  # noqa: E402
from ihca_phase1c import (LABEL, MISSING, RAW_LIST, SET_LABEL, SETS, SOURCES, UNFUSED, VALID_MAX,  # noqa: E402
                          Phase1CError, fail, ratio, rnd)

EPS = R.EPS
R1_FEATURES = R.FEATURES[:R.MODELS["R1"]]                    # log_p500, rrf, csv, fsn, syn
SCORE_TOL = 1e-9                                              # saved scores are repr() floats; float64 work
ADVISORY = {"derived expectation"}
OLD_KINDS_NOTE = "Phase 1C.1 checks (ihca_phase1c.compute)"
G4_BINS = (("1", 1, 1), ("2-5", 2, 5), ("6-10", 6, 10), ("11-20", 11, 20), ("21-50", 21, 50), ("51-100", 51, 100),
           ("101-255", 101, 255), ("256-500", 256, 500))
NORM_CATS = ("exact", "case only", "dot only", "case and dot", "absent")
G4_COLS = [b[0] for b in G4_BINS] + ["beyond 500", "absent", "list unavailable"]
DREX_RANK_BINS = (("2", 2, 2), ("3", 3, 3), ("4-5", 4, 5), ("6-10", 6, 10), ("11-20", 11, 20))
R1_RANK_BINS = (("1", 1, 1),) + DREX_RANK_BINS
FAR_DREX_BINS = (("21-50", 21, 50), ("51-100", 51, 100), ("101-255", 101, 255))
LIST_KEYS = ("rrf", "rrf_full", "csv", "fsn", "syn")
LIST_LABEL = {"rrf": "RRF (shown 255)", "rrf_full": "RRF (full fused list)", "csv": "CSV", "fsn": "FSN", "syn": "SYN"}
NOMINAL = {"rrf": 255, "rrf_full": None, "csv": 500, "fsn": 500, "syn": 500}
STATES = ("prefers target", "prefers another code", "abstains")
POPS = ("A", "B", "C", "D")
POP_DEF = {"A": "G2 fixed by R1", "B": "G2 still wrong after R1",
           "C": "B with >= 2 unfused sources ranking gold above Drex's pick (rank-501 convention)",
           "D": "rest of B"}
# values derived in earlier reports or by the research agent; compared with --validate-historical only, never inputs
DERIVED = {
    "unrestricted_own_top1": {"csv": 332, "rrf": 576, "fsn": 549, "syn": 602},
    "visible_inside_top20": {"csv": 332, "rrf": 575, "fsn": 543, "syn": 595},
    "r1_fixes_source_prefers_gold_K20": {"csv": 15, "rrf": 58, "fsn": 67, "syn": 81},
    "g2_populations_K20": {"A": 85, "B": 83, "C": 65, "D": 18},
}


# ----------------------------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------------------------
def stats(np, x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {"n": 0, "mean": None, "median": None, "q1": None, "q3": None, "min": None, "max": None}
    q = np.percentile(x, [0, 25, 50, 75, 100])
    return {"n": int(len(x)), "mean": rnd(x.mean()), "median": rnd(q[2]), "q1": rnd(q[1]), "q3": rnd(q[3]),
            "min": rnd(q[0]), "max": rnd(q[4])}


def bin_label(r, bins):
    for lab, lo, hi in bins:
        if lo <= r <= hi:
            return lab
    return None


def band_label(np, x, bands):
    return next(lab for lab, lo, hi, last in bands if P1C.band_of(np.array([x]), lo, hi, last)[0])


def g4_bin(pos):
    """Rank bin of a code in an original list (pos None = absent)."""
    if pos is None:
        return "absent"
    return bin_label(pos, G4_BINS) or "beyond 500"


def last_pos(lst):
    """Historical convention of the export: exact match, the last occurrence wins."""
    return {x: j for j, x in enumerate(lst, 1)}


def first_pos(lst):
    out = {}
    for j, x in enumerate(lst, 1):
        out.setdefault(x, j)
    return out


def norm_category(code, sets):
    """'exact', 'case only', 'dot only', 'case and dot' (needs both, or whitespace) or 'absent' for a code against the
    (exact, upper-case, dotless, fully normalised) sets of a list. The first matching category wins."""
    exact, upper, nodot, full = sets
    if code in exact:
        return "exact"
    if code.upper() in upper:
        return "case only"
    if code.replace(".", "") in nodot:
        return "dot only"
    if P1C.norm_code(code) in full:
        return "case and dot"
    return "absent"


def norm_sets(lst):
    return (set(lst), {x.upper() for x in lst}, {x.replace(".", "") for x in lst}, {P1C.norm_code(x) for x in lst})


def avg_ranks(np, x):
    """1-based ranks with ties given their average rank; also (tie groups, values in tie groups)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(n, dtype=float)
    groups = tied = 0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        if j > i:
            groups += 1
            tied += j - i + 1
        i = j + 1
    return ranks, groups, tied


def pearson(np, x, y):
    """None when either input is constant (correlation undefined)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2:
        return None
    xc, yc = x - x.mean(), y - y.mean()
    sx, sy = float(xc @ xc), float(yc @ yc)
    if sx == 0 or sy == 0:
        return None
    return float((xc @ yc) / math.sqrt(sx * sy))


def spearman(np, x, y):
    rx, _, _ = avg_ranks(np, x)
    ry, _, _ = avg_ranks(np, y)
    return pearson(np, rx, ry)


def consensus_right(np, pc, drex, gold, srcs):
    """Consensus of a source set (a unique leading code with >= 2 votes; abstentions do not vote; ties fall back) or
    Drex. Returns (correct, consensus code or '')."""
    n = len(gold)
    cons = np.array([P1C.classify_votes([pc[s][i] for s in srcs if pc[s][i]], len(srcs))[2] for i in range(n)],
                    dtype=object)
    return np.where(cons != "", cons == gold, drex == gold), cons


def state(pc, target):
    """Per mention: 'prefers target', 'abstains' or 'prefers another code'."""
    return ["abstains" if not c else ("prefers target" if c == t else "prefers another code") for c, t in zip(pc, target)]


def dist(np, values, labels):
    c = collections.Counter(values)
    return {lab: int(c.get(lab, 0)) for lab in labels}


# ----------------------------------------------------------------------------------------------------------------------
# original files (read-only)
# ----------------------------------------------------------------------------------------------------------------------
def load_originals(D):
    """Everything 1C.2 needs from the original window run and entity file, after the stored hashes are checked. Keeps
    codes and probabilities only (option text is never kept). Returns ({case_id: record}, run-level info)."""
    from ihca_audit import load_run, ranking, sha     # lazy: reads original files
    import lh_core
    meta = D["meta"]
    for k in ("win_run", "source", "order", "dm", "win_requests_sha256", "win_predictions_sha256", "src_sha256"):
        if k not in meta:
            fail(f"export_meta.json lacks {k}; the original files cannot be identified")
    W = load_run(meta["win_run"], meta["source"], meta["order"], meta["dm"])
    src = W["build"].get("src")
    if not src or not Path(src).is_file():
        fail("the entity file named by the window run's build_meta.json is missing")
    hashes = {"requests.jsonl": (meta["win_requests_sha256"], sha(W["run"] / "requests.jsonl")),
              f"predictions_{meta['dm']}.jsonl": (meta["win_predictions_sha256"],
                                                  sha(W["run"] / f"predictions_{meta['dm']}.jsonl")),
              "entity file": (meta["src_sha256"], sha(src))}
    bad = [k for k, (a, b) in hashes.items() if a != b]
    if bad:
        fail(f"original files changed since the Phase 1 export: {bad}")
    ents = collections.defaultdict(list)
    with open(src, encoding="utf8") as fh:
        records = json.load(fh)
    for d in records:
        ents[str(d["entity_id"])].append(d)
    OR = {}
    for c in D["ids"]:
        r, p = W["by_entity"].get(c, (None, None))
        dd = ents.get(c) or []
        d = dd[-1] if dd else None                       # the last record wins, as dict() in Phase 1 / 1B
        crit = None
        q = ((r or {}).get("record") or {}).get("questions") or {}
        if lh_core.QUESTION_ID in q and "criteria" in q[lh_core.QUESTION_ID]:
            crit = list(q[lh_core.QUESTION_ID]["criteria"])
        rk = (d or {}).get("rankings") or {}
        complete = crit is not None and p is not None and all(x in (p.get("probabilities") or {}) for x in crit)
        OR[c] = {"in_requests": r is not None, "has_ok": p is not None, "in_entities": d is not None,
                 "entity_records": len(dd), "shown": list(r["codes"]) if r else [], "criteria": crit,
                 "probs": dict(p["probabilities"]) if p and "probabilities" in p else None,
                 "gt": (r or {}).get("gt_code"), "note": (r or {}).get("note_id"),
                 "truth": (d or {}).get("ground_truth_codes"),
                 "raw": {s: list(rk.get(RAW_LIST[s]) or []) for s in UNFUSED},
                 "raw_key": {s: RAW_LIST[s] in rk for s in UNFUSED},
                 "full": list(rk[meta["source"]]) if meta["source"] in rk else None,
                 "drex_order": ranking(r, p) if complete else None}
    info = {"hashes": hashes, "request_entities": set(W["by_entity"]), "errors": dict(W["err"]),
            "multi_ok": W["multi_ok"], "sha_ok": W["sha_ok"], "n_requests": len(W["reqs"]),
            "duplicate_entity_ids_in_export": sum(1 for c in D["ids"] if len(ents.get(c) or []) > 1),
            "files_sha256": {k: v[1] for k, v in hashes.items()}}
    return OR, info


def original_audit(np, D, OR, info, own_rows, P, ks, par):
    """Counts only. Historical exact matching and last-occurrence duplicates are kept for every rank comparison."""
    kind = "original audit"
    ids, gold, codes, g_rank, kmax, n = D["ids"], D["gold"], D["codes"], D["g_rank"], D["kmax"], D["n"]
    for k, (a, b) in info["hashes"].items():
        par.add(kind, f"{k} sha256 equals export_meta.json", a, b)
    if info["sha_ok"] is None:
        par.skipped(kind, "predictions were made from these requests (.meta.json)", "no predictions .meta.json")
    else:
        par.add(kind, "predictions were made from these requests (.meta.json)", True, info["sha_ok"])
    par.add(kind, "export mentions missing from the requests (source, order)", 0,
            sum(not OR[c]["in_requests"] for c in ids))
    par.add(kind, "requests (source, order) not in the export", 0, len(info["request_entities"] - set(ids)))
    par.add(kind, "export mentions without an ok prediction", 0, sum(not OR[c]["has_ok"] for c in ids))
    par.add(kind, "export mentions missing from the entity file", 0, sum(not OR[c]["in_entities"] for c in ids))
    par.add(kind, "export mentions with more than one entity record", 0, info["duplicate_entity_ids_in_export"])
    par.add(kind, "reference differs from the request's gt_code", 0, sum(OR[c]["gt"] != gold[i] for i, c in enumerate(ids)))
    if any(OR[c]["truth"] for c in ids):
        par.add(kind, "reference differs from the entity file's first ground-truth code", 0,
                sum(not OR[c]["truth"] or OR[c]["truth"][0] != gold[i] for i, c in enumerate(ids)))
    else:
        par.skipped(kind, "reference vs entity file ground truth", "no ground_truth_codes field")
    if any(OR[c]["note"] is not None for c in ids):
        par.add(kind, "note id differs from the request's note_id", 0,
                sum(str(OR[c]["note"]) != D["note"][i] for i, c in enumerate(ids)))
    else:
        par.skipped(kind, "note id vs request", "no note_id field in the requests")
    par.add(kind, "group id differs from note id (grouping key)", 0, D["group_differs_from_note"])
    shown_len = [len(OR[c]["shown"]) for c in ids]
    par.add(kind, "shown option lists longer than 255", 0, sum(x > P1C.MAX_OPTIONS for x in shown_len))
    par.add(kind, "requests without the option record shown to Drex", 0, sum(OR[c]["criteria"] is None for c in ids))
    par.add(kind, "RRF request order: option list differs from the order shown to Drex", 0,
            sum(OR[c]["criteria"] is not None and OR[c]["criteria"] != OR[c]["shown"] for c in ids))
    have_full = [c for c in ids if OR[c]["full"] is not None]
    if have_full:
        par.add(kind, "RRF request order: shown list is not the start of the full fused list", 0,
                sum(OR[c]["full"][:len(OR[c]["shown"])] != OR[c]["shown"] for c in have_full))
    else:
        par.skipped(kind, "shown list vs full fused list", "no full fused list in the entity file")
    par.add(kind, "mentions whose shown options lack a saved probability (no Drex order)", 0,
            sum(OR[c]["drex_order"] is None for c in ids))
    bad_top = bad_p = bad_g = 0
    for i, c in enumerate(ids):
        order, pr = OR[c]["drex_order"], OR[c]["probs"]
        if order is None:
            continue
        bad_top += int(list(order[:kmax]) != list(codes[i]))
        bad_p += int(any(float(pr.get(x, -1)) != float(D["p"][i, j]) for j, x in enumerate(codes[i])))
        gr = order.index(gold[i]) + 1 if gold[i] in order else 0
        bad_g += int(gr != g_rank[i])
    par.add(kind, "Drex top 20 from the saved probabilities (ties to the earlier shown option) differs from the "
            "export", 0, bad_top)
    par.add(kind, "saved probabilities differ from the export's p500", 0, bad_p)
    par.add(kind, "reference's Drex rank over the 255 options differs from the export", 0, bad_g)
    # lists, duplicates, normalisation, rank parity
    get = {"rrf": lambda c: OR[c]["shown"], "rrf_full": lambda c: OR[c]["full"],
           **{s: (lambda c, s=s: OR[c]["raw"][s]) for s in UNFUSED}}
    list_rows, norm_rows = [], []
    for key in LIST_KEYS:
        lens, empty, unavailable = [], 0, 0
        dup_m = dup_e = dup_cand = dup_gold = cand_dup = 0
        cand_norm, gold_norm = collections.Counter(), collections.Counter()
        mism = 0
        for i, c in enumerate(ids):
            lst = get[key](c)
            if lst is None:
                unavailable += 1
                continue
            lens.append(len(lst))
            empty += int(not lst)
            cnt = collections.Counter(lst)
            dups = {x for x, v in cnt.items() if v > 1}
            dup_m += int(bool(dups))
            dup_e += sum(cnt[x] - 1 for x in dups)
            dup_cand += int(bool(dups & set(codes[i])))
            dup_gold += int(gold[i] in dups)
            cand_dup += sum(1 for x in codes[i] if x in dups)     # first and last occurrence differ
            lp = last_pos(lst)
            ns = norm_sets(lst)
            for x in codes[i]:
                cand_norm[norm_category(x, ns)] += 1
            gold_norm[norm_category(gold[i], ns)] += 1
            if key == "rrf_full":
                continue
            s = key
            for j, x in enumerate(codes[i]):
                r = lp.get(x, MISSING)
                r = r if r <= VALID_MAX[s] else (MISSING if s != "rrf" else r)
                mism += int(r != D["ranks"][s][i, j])
        nom = NOMINAL[key]
        row = {"list": LIST_LABEL[key], "mentions": n, "list_unavailable": unavailable, "empty": empty,
               **{f"length_{k}": v for k, v in stats(np, lens).items() if k in ("min", "median", "max")},
               "shorter_than_nominal": None if nom is None else sum(x < nom for x in lens),
               "longer_than_nominal": None if nom is None else sum(x > nom for x in lens),
               "mentions_with_duplicate_codes": dup_m, "duplicate_entries": dup_e,
               "mentions_duplicate_touching_top20": dup_cand, "top20_candidate_codes_duplicated": cand_dup,
               "mentions_reference_duplicated": dup_gold}
        if key in UNFUSED:
            row["missing_list_key"] = sum(not OR[c]["raw_key"][key] for c in ids)
            for K in ks:
                row[f"abstains_K{K}"] = int((P[K]["code"][key] == "").sum())
        list_rows.append(row)
        for what, cnt_ in (("top-20 candidate codes", cand_norm), ("reference codes", gold_norm)):
            norm_rows.append({"list": LIST_LABEL[key], "codes": what, "total": sum(cnt_.values()),
                              **{k: int(cnt_.get(k, 0)) for k in NORM_CATS}})
        if key != "rrf_full":
            par.add(kind, f"{LIST_LABEL[key]}: export rank differs from the original list (exact, last occurrence)", 0,
                    mism)
    # unrestricted own first pick, measured from the lists, and the gap to the top-20 export
    own = {r["source"]: r for r in own_rows}
    own_r, gap_r, srv = [], [], []
    for s in SOURCES:
        lists = [get[s](c) for c in ids]
        first = np.array([lst[0] if lst else "" for lst in lists], dtype=object)
        measured = first == gold
        normed = np.array([bool(f) and P1C.norm_code(f) == P1C.norm_code(g) for f, g in zip(first, gold)])
        gi = np.where((g_rank >= 1) & (g_rank <= kmax), g_rank - 1, 0)
        visible = (g_rank >= 1) & (g_rank <= kmax) & (D["ranks"][s][np.arange(n), gi] == 1)
        cat = []
        for i in range(n):
            if measured[i] and not visible[i]:
                if g_rank[i] > kmax:
                    cat.append("gold at Drex rank 21-255")
                elif g_rank[i] == 0:
                    cat.append("gold absent from Drex's 255 options")
                elif first_pos(lists[i]).get(gold[i]) == 1 and D["ranks"][s][i, gi[i]] != 1:
                    cat.append("duplicate: first occurrence 1, export keeps a later one")
                else:
                    cat.append("other (unexplained)")
                srv.append({"case_id": ids[i], "source": LABEL[s], "gold": gold[i], "drex_gold_rank": int(g_rank[i]),
                            "category": cat[-1]})
            else:
                cat.append("")
        cc = collections.Counter(x for x in cat if x)
        vis_not_meas = int((visible & ~measured).sum())
        m, v = int(measured.sum()), int(visible.sum())
        own_r.append({"source": LABEL[s], "n": n, "empty_lists": sum(not lst for lst in lists),
                      "unrestricted_first_correct_exact": m, "unrestricted_first_accuracy": rnd(m / n, 4),
                      "unrestricted_first_correct_normalised": int(normed.sum()),
                      "first_matches_gold_only_after_normalisation": int((normed & ~measured).sum()),
                      "visible_inside_top20_correct": v, "gap_measured_minus_visible": m - v,
                      "phase1b_reconstructed": own[LABEL[s]]["phase1b_reconstructed_correct"]})
        gap_r.append({"source": LABEL[s], "measured": m, "visible_inside_top20": v, "gap": m - v,
                      **{k: int(cc.get(k, 0)) for k in ("gold at Drex rank 21-255", "gold absent from Drex's 255 options",
                                                        "duplicate: first occurrence 1, export keeps a later one",
                                                        "other (unexplained)")},
                      "visible_but_not_measured": vis_not_meas})
        par.add(kind, f"{LABEL[s]} visible-inside-top-20 count equals the 1C.1 table", own[LABEL[s]][
            "own_top1_inside_top20_and_correct"], v)
        par.add(kind, f"{LABEL[s]} visible own first pick that the list does not confirm", 0, vis_not_meas)
        par.add(kind, f"{LABEL[s]} own first-pick gap explained by named causes", m - v, sum(
            cc.get(k, 0) for k in cc if k != "other (unexplained)") - vis_not_meas)
        if s == "rrf" and have_full:
            par.add(kind, "RRF first pick: shown list and full fused list agree", 0,
                    sum(OR[c]["full"][:1] != OR[c]["shown"][:1] for c in have_full))
    return {"list_audit": list_rows, "normalisation": norm_rows, "own_first_measured": own_r,
            "own_first_gap": gap_r}, srv


def g4_analysis(np, D, OR, K, par):
    """The mentions whose reference is outside Drex's top K (K = 20 here), by Drex rank 21-255 / absent from the 255
    options; per original list the reference's rank bin (historical convention), presence across sources and, for the
    absent ones, truncation of the full fused list at 255."""
    kind = "original audit"
    ids, gold, g_rank = D["ids"], D["gold"], D["g_rank"]
    subs = (("Drex rank 21-255", g_rank > K), ("absent from Drex's 255 options", g_rank == 0))
    get = {"rrf": lambda c: OR[c]["shown"], "rrf_full": lambda c: OR[c]["full"],
           **{s: (lambda c, s=s: OR[c]["raw"][s]) for s in UNFUSED}}
    rank_rows, pres_rows, far_rows, srv = [], [], [], []
    for sub, mask in subs:
        idx = np.nonzero(mask)[0]
        m = len(idx)
        # position of the reference per list: None = list unavailable, 0 = absent (historical convention otherwise)
        pos = {key: [] for key in LIST_KEYS}
        for i in idx:
            for key in LIST_KEYS:
                lst = get[key](ids[i])
                pos[key].append(None if lst is None else last_pos(lst).get(gold[i], 0))
        for key in LIST_KEYS:
            bins = collections.Counter("list unavailable" if p is None else g4_bin(p or None) for p in pos[key])
            present = sum(1 for p in pos[key] if p and p <= 500)
            rank_rows.append({"subgroup": sub, "list": LIST_LABEL[key], "n": m, **{b: int(bins.get(b, 0)) for b in G4_COLS},
                              "present_rank_le_500": present, "present_pct": rnd(ratio(100 * present, m), 1)})

        def has(key, j):
            p = pos[key][j]
            return bool(p) and p <= 500
        any_u = [any(has(s, j) for s in UNFUSED) for j in range(m)]
        all_u = [all(has(s, j) for s in UNFUSED) for j in range(m)]
        full_known = [pos["rrf_full"][j] is not None for j in range(m)]
        row = {"subgroup": sub, "n": m, "in_any_unfused": sum(any_u), "in_all_unfused": sum(all_u),
               "in_no_unfused": m - sum(any_u),
               "in_all_four_rrf_shown": sum(1 for j in range(m) if all_u[j] and has("rrf", j)),
               "in_all_four_rrf_full": sum(1 for j in range(m) if all_u[j] and has("rrf_full", j)),
               "rrf_full_unknown": m - sum(full_known)}
        for k in ("in_any_unfused", "in_all_unfused", "in_no_unfused", "in_all_four_rrf_shown", "in_all_four_rrf_full"):
            row[f"{k}_pct"] = rnd(ratio(100 * row[k], m), 1)
        if sub.startswith("absent"):
            fp = [pos["rrf_full"][j] for j in range(m) if full_known[j]]
            inside = sum(1 for p in fp if p and p <= P1C.MAX_OPTIONS)
            row.update({"truncated_at_255": sum(1 for p in fp if p and p > P1C.MAX_OPTIONS),
                        "missing_from_full_fused_list": sum(1 for p in fp if not p),
                        "full_list_unknown": m - len(fp), "in_full_list_within_255": inside})
            par.add(kind, "absent-from-255 references found in the shown list", 0, sum(1 for p in pos["rrf"] if p))
            par.add(kind, "absent-from-255 references inside the first 255 of the full fused list", 0, inside)
        else:
            par.add(kind, "Drex rank 21-255 references present in the shown list", m, sum(1 for p in pos["rrf"] if p))
            fr = collections.Counter(bin_label(int(g_rank[i]), FAR_DREX_BINS) for i in idx)
            far_rows.append({"subgroup": sub, "n": m, **{b[0]: int(fr.get(b[0], 0)) for b in FAR_DREX_BINS}})
        pres_rows.append(row)
        for j, i in enumerate(idx):
            srv.append({"case_id": ids[i], "subgroup": sub, "gold": gold[i], "drex_gold_rank": int(g_rank[i]),
                        **{f"rank_{key}": ("NA" if pos[key][j] is None else (pos[key][j] or "absent"))
                           for key in LIST_KEYS}})
    return {"g4_rank_bins": rank_rows, "g4_presence": pres_rows, "g4_drex_rank": far_rows}, srv


# ----------------------------------------------------------------------------------------------------------------------
# paired comparisons, controls, correlations
# ----------------------------------------------------------------------------------------------------------------------
def method_right(np, D, P, F, K):
    gold, drex = D["gold"], D["codes"][:, 0]
    right = drex == gold
    _, fs = P1C.fsn_syn_policy(np, P[K]["code"], drex, gold, K)
    s3, _ = consensus_right(np, P[K]["code"], drex, gold, UNFUSED)
    s4, _ = consensus_right(np, P[K]["code"], drex, gold, SOURCES)
    out = {"Drex": right, "FSN+SYN agreement": fs, "S3 consensus": s3, "S4 consensus": s4}
    if ("R1", K) in F["picks"]:
        out["R1"] = F["picks"][("R1", K)] == gold
    return out


def compare(boot, a, b, first, second, K):
    st = boot.stats(a.astype(int) - b.astype(int))
    n = len(a)
    fx, br = int((a & ~b).sum()), int((~a & b).sum())
    return {"comparison": f"{first} vs {second}", "K": K, "first": first, "second": second, "n": n,
            "first_correct": int(a.sum()), "first_accuracy": rnd(a.mean(), 4), "second_correct": int(b.sum()),
            "second_accuracy": rnd(b.mean(), 4), "fixes_vs_second": fx, "breaks_vs_second": br, "net": st["net"],
            "diff_pp": st["point_pp"], "ci_low_pp": st["ci_low_pp"], "ci_high_pp": st["ci_high_pp"],
            "net_without_best_note": st["net_without_best_note"], "pp_without_best_note": st["pp_without_best_note"],
            "notes_positive": st["notes_positive"], "notes_negative": st["notes_negative"]}


PAIRS = (("FSN+SYN agreement", "Drex"), ("S3 consensus", "Drex"), ("S4 consensus", "Drex"),
         ("R1", "FSN+SYN agreement"), ("R1", "S3 consensus"), ("R1", "S4 consensus"))
R1_K_PAIRS = ((10, 5), (20, 5), (20, 10))


def comparisons(np, D, P, F, T, ks, par):
    boot = P1C.Boot(np, D["group"])
    kind = "1C.2 internal"
    rows, MR = [], {}
    for K in ks:
        MR[K] = method_right(np, D, P, F, K)
        fs_total = next(r for r in T["D_fsn_syn"] if r["K"] == K and r["configuration"].startswith("policy total"))
        par.add(kind, f"K{K} FSN+SYN agreement correct equals the 1C.1 policy table", fs_total["policy_correct"],
                int(MR[K]["FSN+SYN agreement"].sum()))
        for st in SETS:
            tot = next(r for r in T["D_agreement"] if r["K"] == K and r["set"] == st and r["category"] == "all")
            par.add(kind, f"K{K} {st} consensus correct equals the 1C.1 agreement table",
                    tot["policy_correct_consensus_else_drex"], int(MR[K][f"{st} consensus"].sum()))
        for a, b in PAIRS:
            if a in MR[K] and b in MR[K]:
                rows.append(compare(boot, MR[K][a], MR[K][b], a, b, K))
    for k2, k1 in R1_K_PAIRS:
        if k1 in MR and k2 in MR and "R1" in MR[k1] and "R1" in MR[k2]:
            rows.append(compare(boot, MR[k2]["R1"], MR[k1]["R1"], f"R1 K{k2}", f"R1 K{k1}", f"{k2} vs {k1}"))
    for r in rows:
        par.add(kind, f"{r['comparison']} K{r['K']}: net = fixes - breaks", r["fixes_vs_second"] - r["breaks_vs_second"],
                r["net"])
        par.add(kind, f"{r['comparison']} K{r['K']}: net = difference of correct counts",
                r["first_correct"] - r["second_correct"], r["net"])
    with_r1 = [K for K in ks if ("R1", K) in F["picks"]]
    expect = sum(1 for a, b in PAIRS if a != "R1") * len(ks) + sum(1 for a, b in PAIRS if a == "R1") * len(with_r1) + \
        sum(1 for k2, k1 in R1_K_PAIRS if k1 in with_r1 and k2 in with_r1)
    par.add(kind, "number of requested paired comparisons computed", expect, len(rows))
    return rows, MR


def controls_check(np, D, P, T, ks, par):
    kind = "1C.2 internal"
    right, g_rank, drex = D["drex_right"], D["g_rank"], D["codes"][:, 0]
    rows = []
    for r in T["controls"]:
        K, src = r["K"], r["source"]
        use = "fixes and breaks"
        if r["control"].startswith("disagreement-matched"):
            s = next(k for k, v in LABEL.items() if v == src)
            pc = P[K]["code"][s]
            dis = (pc != "") & (pc != drex)
            reach = ~right & (g_rank >= 2) & (g_rank <= K)
            par.add(kind, f"K{K} {src} disagreement-matched: expected breaks = observed breaks", r["observed_breaks"],
                    r["expected_breaks"])
            par.add(kind, f"K{K} {src} disagreement-matched: expected fixes = reachable errors with disagreement / (K-1)",
                    rnd(int((reach & dis).sum()) / (K - 1), 4), r["expected_fixes"])
            use = "fixes only (expected breaks equal observed breaks by construction)"
        rows.append({**r, "interpretable_for": use})
    return rows


def correlations(np, D):
    p1 = D["p"][:, 0]
    margin = D["p"][:, 0] - D["p"][:, 1]
    rows = []
    for name, m in (("all mentions", np.ones(D["n"], bool)), ("Drex correct", D["drex_right"]),
                    ("Drex wrong", ~D["drex_right"])):
        x, y = p1[m], margin[m]
        _, gx, tx = avg_ranks(np, x)
        _, gy, ty = avg_ranks(np, y)
        pr, sp = pearson(np, x, y), spearman(np, x, y)
        rows.append({"population": name, "n_unique_mentions": int(m.sum()), "pearson": rnd(pr, 4),
                     "spearman_average_ranks": rnd(sp, 4), "p1_tie_groups": gx, "p1_tied_values": tx,
                     "margin_tie_groups": gy, "margin_tied_values": ty,
                     "note": "undefined (constant input)" if pr is None else ""})
    return rows


# ----------------------------------------------------------------------------------------------------------------------
# R1 fixes, breaks and groups
# ----------------------------------------------------------------------------------------------------------------------
def fsn_syn_table(K, pop, target_name, f_state, s_state):
    rows = []
    for a in STATES:
        for b in STATES:
            rows.append({"K": K, "population": pop, "target": target_name, "FSN": a, "SYN": b,
                         "n": sum(1 for x, y in zip(f_state, s_state) if x == a and y == b)})
    pt = "prefers target"
    both = sum(1 for x, y in zip(f_state, s_state) if x == pt and y == pt)
    only_f = [(x, y) for x, y in zip(f_state, s_state) if x == pt and y != pt]
    only_s = [(x, y) for x, y in zip(f_state, s_state) if x != pt and y == pt]
    neither = [(x, y) for x, y in zip(f_state, s_state) if x != pt and y != pt]
    summ = {"K": K, "population": pop, "target": target_name, "n": len(f_state), "both_prefer_target": both,
            "only_FSN": len(only_f), "only_FSN_with_SYN_abstaining": sum(y == "abstains" for _, y in only_f),
            "only_SYN": len(only_s), "only_SYN_with_FSN_abstaining": sum(x == "abstains" for x, _ in only_s),
            "neither": len(neither), "neither_FSN_abstains": sum(x == "abstains" for x, _ in neither),
            "neither_SYN_abstains": sum(y == "abstains" for _, y in neither),
            "neither_both_abstain": sum(x == "abstains" and y == "abstains" for x, y in neither)}
    return rows, summ


def fixes_breaks(np, D, P, F, ks, par):
    kind = "1C.2 internal"
    gold, drex, right = D["gold"], D["codes"][:, 0], D["drex_right"]
    pref_rows, overlap_rows, fs_rows, fs_summ, grp_rows = [], [], [], [], []
    for K in ks:
        if ("R1", K) not in F["picks"]:
            continue
        r1 = F["picks"][("R1", K)]
        r1r = r1 == gold
        fixes, breaks = ~right & r1r, right & ~r1r
        pc = P[K]["code"]
        par.add(kind, f"K{K} Drex correct - R1 breaks + R1 fixes = R1 correct", int(r1r.sum()),
                int(right.sum()) - int(breaks.sum()) + int(fixes.sum()))
        for pop, mask in (("R1 fixes", fixes), ("R1 breaks", breaks)):
            target = gold                                     # for breaks gold is Drex's original (correct) code
            row = {"K": K, "population": pop, "n": int(mask.sum())}
            for s in SOURCES:
                row[f"{LABEL[s]}_prefers_gold"] = int((mask & (pc[s] == target)).sum())
                row[f"{LABEL[s]}_abstains"] = int((mask & (pc[s] == "")).sum())
            if pop == "R1 breaks":
                for s in SOURCES:
                    row[f"{LABEL[s]}_prefers_R1_new_code"] = int((mask & (pc[s] == r1)).sum())
            pref_rows.append(row)
            idx = np.nonzero(mask)[0]
            for set_name, srcs in SETS.items():
                k = [sum(int(pc[s][i] == gold[i]) for s in srcs) for i in idx]
                c = collections.Counter(k)
                overlap_rows.append({"K": K, "population": pop, "set": SET_LABEL[set_name], "n": len(idx),
                                     **{f"sources_preferring_gold_{j}": int(c.get(j, 0)) for j in range(len(srcs) + 1)}})
            pats = collections.Counter("+".join(LABEL[s] for s in SOURCES if pc[s][i] == gold[i]) or "none" for i in idx)
            for pat, v in sorted(pats.items(), key=lambda kv: (-kv[1], kv[0])):
                overlap_rows.append({"K": K, "population": pop, "set": "exact pattern (RRF, CSV, FSN, SYN)",
                                     "n": len(idx), "pattern": pat, "count": v})
        fi, bi = np.nonzero(fixes)[0], np.nonzero(breaks)[0]
        for pop, idx, target, tname in (("R1 fixes", fi, gold, "gold"), ("R1 breaks", bi, gold, "Drex's original correct code"),
                                        ("R1 breaks", bi, r1, "R1's new wrong code")):
            a, b = fsn_syn_table(K, pop, tname, state(pc["fsn"][idx], target[idx]), state(pc["syn"][idx], target[idx]))
            fs_rows += a
            fs_summ.append(b)
        for set_name, srcs in SETS.items():
            groups = P1C.four_groups(np, pc, drex, gold, D["g_rank"], K, srcs)
            for name, g in zip(P1C.GROUP_NAMES, groups):
                grp_rows.append({"K": K, "set": SET_LABEL[set_name], "group": name, "n": int(g.sum()),
                                 "r1_correct": int((g & r1r).sum()),
                                 "r1_fixes": int((g & fixes).sum()), "r1_breaks": int((g & breaks).sum()),
                                 "r1_kept_drex_wrong": int((g & ~right & (r1 == drex)).sum()),
                                 "r1_switched_to_another_wrong": int((g & ~right & ~r1r & (r1 != drex)).sum())})
            gs = [r for r in grp_rows if r["K"] == K and r["set"] == SET_LABEL[set_name]]
            par.add(kind, f"K{K} {SET_LABEL[set_name]}: G2 + G3 fixes = R1 fixes", int(fixes.sum()),
                    gs[1]["r1_fixes"] + gs[2]["r1_fixes"])
            par.add(kind, f"K{K} {SET_LABEL[set_name]}: G1 breaks = R1 breaks", int(breaks.sum()), gs[0]["r1_breaks"])
            par.add(kind, f"K{K} {SET_LABEL[set_name]}: G4 fixes", 0, gs[3]["r1_fixes"])
    return {"r1_fix_break_preferences": pref_rows, "r1_fix_break_overlap": overlap_rows,
            "r1_fsn_syn_states": fs_rows, "r1_fsn_syn_summary": fs_summ, "groups_vs_r1": grp_rows}


# ----------------------------------------------------------------------------------------------------------------------
# remaining G2 errors and the score decomposition
# ----------------------------------------------------------------------------------------------------------------------
def load_r1_scores(np, D, F, K):
    """Saved R1 out-of-fold scores and new ranks at K (Drex order), the fold of every mention and the coefficients.
    Returns (dict, missing fields)."""
    fit_dir = F["dir"]
    idx = {c: i for i, c in enumerate(D["ids"])}
    n = D["n"]
    missing = []
    scores = np.full((n, K), np.nan)
    nrank = np.zeros((n, K), dtype=int)
    oc = fit_dir / "oof_candidates.csv"
    have_score = False
    if oc.is_file():
        with open(oc, encoding="utf8", newline="") as fh:
            rd = csv.DictReader(fh)
            have_score = "score" in (rd.fieldnames or [])
            for r in rd:
                if r["model"] != "R1" or int(r["K"]) != K:
                    continue
                i, j = idx[r["case_id"]], int(r["drex_rank"]) - 1
                nrank[i, j] = int(r["new_rank"])
                if have_score:
                    scores[i, j] = float(r["score"])
    if not have_score:
        missing.append("oof_candidates.csv score column")
    fold = np.full(n, -1)
    with open(fit_dir / "oof_mentions.csv", encoding="utf8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["model"] == "R1" and int(r["K"]) == K and "fold" in r:
                fold[idx[r["case_id"]]] = int(r["fold"])
    if (fold < 0).any():
        missing.append("oof_mentions.csv fold")
    coef = {}
    cf = fit_dir / "coefficients.csv"
    if cf.is_file():
        with open(cf, encoding="utf8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["model"] == "R1" and int(r["K"]) == K:
                    coef.setdefault(int(r["fold"]), {})[r["feature"]] = (float(r["w_std"]), float(r["w_raw"]))
    else:
        missing.append("coefficients.csv")
    folds = ((F["summary"].get("results") or {}).get(f"R1_K{K}") or {}).get("folds") or []
    summ = {}
    for f in folds:
        if all(k in f for k in ("w_std", "w_raw", "mean", "sd")):
            summ[int(f["fold"])] = f
    if not summ:
        missing.append("summary.json R1 fold records (w_std, w_raw, mean, sd)")
    return {"scores": scores, "new_rank": nrank, "fold": fold, "coef": coef, "summ": summ,
            "have_score": have_score}, missing


def features(np, D, K):
    """R1's unscaled features over Drex's top K: [n, K, 5] = log max(p500, EPS), 1/sqrt(rank) for RRF, CSV, FSN, SYN."""
    off = np.log(np.maximum(D["p"][:, :K], EPS))
    return np.stack([off] + [1 / np.sqrt(D["ranks"][s][:, :K].astype(float)) for s in ("rrf", "csv", "fsn", "syn")],
                    axis=2)


def score_reconstruction(np, D, F, S, K, par):
    """Checks the saved scores against the saved per-fold coefficients. Returns raw coefficients per mention [n, 5] (the
    first entry is 1 + w on log p500) or None."""
    kind = "score reconstruction"
    n = D["n"]
    outer = D["folds"].get("outer") or {}
    par.add(kind, f"R1 K{K}: mention fold differs from folds.json", 0,
            sum(int(S["fold"][i] != outer.get(D["group"][i], -2)) for i in range(n)))
    if S["coef"] and S["summ"]:
        diff = 0
        for f, d in S["coef"].items():
            sf = S["summ"].get(f)
            for j, feat in enumerate(R1_FEATURES):
                if sf is None or feat not in d or d[feat][1] != float(sf["w_raw"][j]) or d[feat][0] != float(sf["w_std"][j]):
                    diff += 1
        par.add(kind, f"R1 K{K}: coefficients.csv differs from the summary fold records", 0, diff)
    if not S["summ"] and not S["coef"]:
        par.skipped(kind, f"R1 K{K} coefficients", "no saved coefficients")
        return None
    W = np.zeros((n, len(R1_FEATURES)))
    for i in range(n):
        f = int(S["fold"][i])
        if f in S["summ"]:
            raw = [float(x) for x in S["summ"][f]["w_raw"]][:len(R1_FEATURES)]
        else:
            raw = [S["coef"][f][feat][1] for feat in R1_FEATURES]
        W[i] = raw
    W[:, 0] += 1.0                                     # the direct log p500 coefficient is 1 + its learned correction
    if not S["have_score"]:
        par.skipped(kind, f"R1 K{K} saved scores", "no score column")
        return W
    X = features(np, D, K)
    if S["summ"]:
        full = np.zeros((n, K))
        for i in range(n):
            sf = S["summ"][int(S["fold"][i])]
            w, mu, sd = (np.array(sf[k], dtype=float)[:len(R1_FEATURES)] for k in ("w_std", "mean", "sd"))
            full[i] = X[i, :, 0] + ((X[i] - mu) / sd) @ w
        err = float(np.nanmax(np.abs(full - S["scores"])))
        par.add(kind, f"R1 K{K}: |recomputed score - saved score| <= {SCORE_TOL} (max)", True, err <= SCORE_TOL)
        S["max_full_score_error"] = err
    picks = np.argmax(S["scores"], axis=1)
    par.add(kind, f"R1 K{K}: saved pick is not the first maximum of the saved scores", 0,
            int((D["codes"][np.arange(n), picks] != F["picks"][("R1", K)]).sum()))
    return W


def decompose(np, X, W, i, a, b):
    """Contributions of Drex, RRF, CSV, FSN, SYN to score(candidate a) - score(candidate b) of mention i."""
    return W[i] * (X[i, a] - X[i, b])


def g2_analysis(np, D, P, F, K, par):
    """The S4 group 2 at K split into A / B / C / D (see POP_DEF) with every requested measure; scores from the saved
    R1 out-of-fold run. Returns (tables, server rows)."""
    kind = "score reconstruction"
    gold, drex, g_rank, n = D["gold"], D["codes"][:, 0], D["g_rank"], D["n"]
    pc = P[K]["code"]
    g = P1C.four_groups(np, pc, drex, gold, g_rank, K, SOURCES)
    r1 = F["picks"][("R1", K)]
    r1r = r1 == gold
    gi = np.where((g_rank >= 1) & (g_rank <= K), g_rank - 1, 0)
    ar = np.arange(n)
    rg = {s: D["ranks"][s][ar, gi] for s in SOURCES}
    rp = {s: D["ranks"][s][:, 0] for s in SOURCES}
    delta = {s: 1 / np.sqrt(rg[s]) - 1 / np.sqrt(rp[s]) for s in SOURCES}
    fav = {s: delta[s] > 0 for s in SOURCES}
    k_fav_u = sum(fav[s].astype(int) for s in UNFUSED)
    pops = {"A": g[1] & r1r, "B": g[1] & ~r1r}
    pops["C"] = pops["B"] & (k_fav_u >= 2)
    pops["D"] = pops["B"] & ~pops["C"]
    p_gold = D["p"][ar, gi]
    logd = np.log(np.maximum(p_gold, EPS)) - np.log(np.maximum(D["p"][:, 0], EPS))
    n_pref = {st: sum((pc[s] == gold).astype(int) for s in srcs) for st, srcs in SETS.items()}
    n_fav = {st: sum(fav[s].astype(int) for s in srcs) for st, srcs in SETS.items()}
    margin = D["p"][:, 0] - D["p"][:, 1]
    cb, mb = P1C.conf_bands(), P1C.margin_bins()
    r1_rank = F["new_rank"][("R1", K)]
    S, missing = load_r1_scores(np, D, F, K)
    W = score_reconstruction(np, D, F, S, K, par) if not ("oof_mentions.csv fold" in missing) else None
    if "oof_mentions.csv fold" in missing:
        par.skipped(kind, f"R1 K{K} score reconstruction", "no fold column in oof_mentions.csv")
    X = features(np, D, K)
    r1j = np.array([list(D["codes"][i, :K]).index(r1[i]) for i in range(n)])
    sc = S["scores"]
    nr = S["new_rank"]
    tabs = {k: [] for k in ("g2_populations", "g2_distributions", "g2_support", "g2_partition", "g2_decomposition")}
    srv = []
    decomp_err = 0.0
    n_decomp = 0
    for pop in POPS:
        m = pops[pop]
        idx = np.nonzero(m)[0]
        row = {"population": pop, "definition": POP_DEF[pop], "n": len(idx)}
        for name, x in (("drex_p1", D["p"][idx, 0]), ("p1_minus_p2", margin[idx]), ("p_gold", p_gold[idx]),
                        ("drex_rank_gold", g_rank[idx]), ("r1_rank_gold", r1_rank[idx]),
                        ("drex_log_gold_minus_pick", logd[idx])):
            st = stats(np, x)
            row.update({f"{name}_mean": st["mean"], f"{name}_median": st["median"], f"{name}_q1": st["q1"],
                        f"{name}_q3": st["q3"], f"{name}_min": st["min"], f"{name}_max": st["max"]})
        row["drex_log_ties_gold_equals_pick"] = int((p_gold[idx] == D["p"][idx, 0]).sum())
        if S["have_score"]:
            d_pick = sc[idx, gi[idx]] - sc[idx, 0]
            d_win = sc[idx, gi[idx]] - sc[idx, r1j[idx]]
            for name, x in (("r1_score_gold_minus_drex_pick", d_pick), ("r1_score_gold_minus_r1_winner", d_win)):
                st = stats(np, x)
                row.update({f"{name}_mean": st["mean"], f"{name}_median": st["median"], f"{name}_q1": st["q1"],
                            f"{name}_q3": st["q3"]})
            row["r1_ties_gold_equals_drex_pick"] = int((d_pick == 0).sum())
            row["r1_ties_gold_equals_winner_not_gold"] = int(((d_win == 0) & (r1[idx] != gold[idx])).sum())
        tabs["g2_populations"].append(row)
        # distributions
        for meas, vals, labels in (
                ("Drex confidence band", [band_label(np, D["p1"][i], cb) for i in idx], [b[0] for b in cb]),
                ("margin bin", [band_label(np, margin[i], mb) for i in idx], [b[0] for b in mb]),
                ("Drex rank of gold", [bin_label(int(g_rank[i]), DREX_RANK_BINS) for i in idx], [b[0] for b in DREX_RANK_BINS]),
                ("R1 rank of gold", [bin_label(int(r1_rank[i]), R1_RANK_BINS) for i in idx], [b[0] for b in R1_RANK_BINS]),
                ("S3 sources preferring gold first", list(n_pref["S3"][idx]), [0, 1, 2, 3]),
                ("S4 sources preferring gold first", list(n_pref["S4"][idx]), [0, 1, 2, 3, 4]),
                ("S3 sources favouring gold over Drex's pick (rank-501)", list(n_fav["S3"][idx]), [0, 1, 2, 3]),
                ("S4 sources favouring gold over Drex's pick (rank-501)", list(n_fav["S4"][idx]), [0, 1, 2, 3, 4])):
            tabs["g2_distributions"].append({"population": pop, "measure": meas, "n": len(idx),
                                             **{str(k): v for k, v in dist(np, vals, labels).items()}})
        # per-source support, both conventions, missingness apart
        for s in SOURCES:
            pg, pp = rg[s][idx] <= VALID_MAX[s], rp[s][idx] <= VALID_MAX[s]
            both, neither = pg & pp, ~pg & ~pp
            d = delta[s][idx]
            sb, s5 = stats(np, d[both]), stats(np, d[~neither])
            tabs["g2_support"].append({
                "population": pop, "source": LABEL[s], "n": len(idx), "both_present": int(both.sum()),
                "only_gold_missing": int((~pg & pp).sum()), "only_pick_missing": int((pg & ~pp).sum()),
                "both_missing": int(neither.sum()), "both_present_mean_delta": sb["mean"],
                "both_present_median_delta": sb["median"], "both_present_gold_above_pick": int((d[both] > 0).sum()),
                "rank501_compared": int((~neither).sum()), "rank501_mean_delta": s5["mean"],
                "rank501_median_delta": s5["median"], "rank501_gold_above_pick": int((d[~neither] > 0).sum()),
                "prefers_gold_first": int((pc[s][idx] == gold[idx]).sum())})
        # partition of the misses
        if pop != "A":
            keep = idx[r1[idx] == drex[idx]]
            sw = idx[r1[idx] != drex[idx]]
            prom = sw[nr[sw, gi[sw]] < nr[sw, 0]]
            prow = {"population": pop, "n": len(idx), "r1_kept_drex_wrong_code": len(keep),
                    "r1_switched_to_another_wrong_code": len(sw),
                    "switched_gold_promoted_above_drex_pick_third_code_won": len(prom),
                    "switched_gold_not_above_drex_pick": len(sw) - len(prom)}
            if S["have_score"]:
                prow["score_ties_gold_drex_pick"] = int((sc[idx, gi[idx]] == sc[idx, 0]).sum())
                prow["score_ties_gold_winner"] = int((sc[idx, gi[idx]] == sc[idx, r1j[idx]]).sum())
                prow["score_ties_winner_drex_pick_on_switch"] = int((sc[sw, r1j[sw]] == sc[sw, 0]).sum())
            tabs["g2_partition"].append(prow)
        # decomposition
        if W is not None and S["have_score"] and len(idx):
            for what, other in (("gold minus Drex pick", np.zeros(n, dtype=int)), ("gold minus R1 winner", r1j)):
                C = np.array([decompose(np, X, W, i, gi[i], other[i]) for i in idx])
                saved = sc[idx, gi[idx]] - sc[idx, other[idx]]
                err = np.abs(C.sum(axis=1) - saved)
                decomp_err = max(decomp_err, float(err.max()))
                n_decomp += len(idx)
                drow = {"population": pop, "difference": what, "n": len(idx)}
                for j, lab in enumerate(("Drex", "RRF", "CSV", "FSN", "SYN")):
                    st = stats(np, C[:, j])
                    drow.update({f"{lab}_mean": st["mean"], f"{lab}_median": st["median"],
                                 f"{lab}_share_positive": rnd((C[:, j] > 0).mean(), 4)})
                ret = C[:, 1:].sum(axis=1)
                drow.update({"retrieval_total_mean": stats(np, ret)["mean"], "retrieval_total_median": stats(np, ret)["median"],
                             "total_mean": stats(np, saved)["mean"], "total_median": stats(np, saved)["median"],
                             "retrieval_outweighs_drex": int((ret > -C[:, 0]).sum())})
                tabs["g2_decomposition"].append(drow)
        for i in idx:
            row_s = {"case_id": D["ids"][i], "population": pop + ("C" if pop == "B" and pops["C"][i] else ""),
                     "gold": gold[i], "drex_pick": drex[i], "r1_pick": r1[i], "drex_gold_rank": int(g_rank[i]),
                     "r1_gold_rank": int(r1_rank[i]), "p1": repr(float(D["p"][i, 0])), "p_gold": repr(float(p_gold[i]))}
            if W is not None and S["have_score"]:
                for what, j2 in (("pick", 0), ("winner", r1j[i])):
                    c = decompose(np, X, W, i, gi[i], j2)
                    for j, lab in enumerate(("drex", "rrf", "csv", "fsn", "syn")):
                        row_s[f"{what}_{lab}"] = repr(float(c[j]))
                    row_s[f"{what}_saved_diff"] = repr(float(sc[i, gi[i]] - sc[i, j2]))
            srv.append(row_s)
    if W is not None and S["have_score"]:
        par.add(kind, f"R1 K{K} G2: |sum of contributions - saved score difference| <= {SCORE_TOL} (max over "
                f"{n_decomp} differences)", True, decomp_err <= SCORE_TOL)
    meta = {"K": K, "missing_fields": missing, "max_decomposition_error": decomp_err,
            "max_full_score_error": S.get("max_full_score_error"), "tolerance": SCORE_TOL,
            "sizes": {p: int(pops[p].sum()) for p in POPS}}
    par.add("1C.2 internal", f"K{K}: A + B = G2", int(g[1].sum()), meta["sizes"]["A"] + meta["sizes"]["B"])
    par.add("1C.2 internal", f"K{K}: C + D = B", meta["sizes"]["B"], meta["sizes"]["C"] + meta["sizes"]["D"])
    return tabs, srv, meta, pops


# ----------------------------------------------------------------------------------------------------------------------
# Phase 1C.1 correction-log tables
# ----------------------------------------------------------------------------------------------------------------------
def correction_tables(np, D, T, MR, P, ks, par):
    out = {}
    out["corr1_positive_net_bands"] = [
        {k: r[k] for k in ("K", "source", "confidence_band", "n", "drex_correct", "OS", "OD", "net")}
        for r in T["B_confidence"] if r["net"] > 0]
    rows = []
    for K in ks:
        sub = [r for r in T["I_unfused_counts"] if r["K"] == K and r["subset"] == "reachable errors R1 corrected"
               and r["unfused_sources_available"] != "RRF"]
        if not sub:
            continue
        h = next(r for r in T["H_ranking"] if r["method"] == "R1" and r["K"] == K)
        by_k = collections.Counter()
        fewer = collections.Counter()
        for r in sub:
            by_k[r["unfused_sources_favouring_gold"]] += r["n"]
            if r["unfused_sources_available"] < 3:
                fewer[r["unfused_sources_favouring_gold"]] += r["n"]
        row = {"K": K, "R1_fixes": h["fixes"], **{f"favouring_{k}": int(by_k.get(k, 0)) for k in range(4)},
               **{f"favouring_{k}_with_fewer_than_3_sources_present": int(fewer.get(k, 0)) for k in range(4)},
               "denominator": sum(by_k.values())}
        rows.append(row)
        par.add("1C.2 internal", f"K{K}: unfused-favouring distribution of R1 fixes sums to R1 fixes", h["fixes"],
                row["denominator"])
    out["corr2_r1_fixes_unfused_support"] = rows
    rows = [{"method": "Drex", **{f"K{K}": int(D["drex_right"].sum()) for K in ks}}]
    for m in ("R1", "R2", "R3"):
        rows.append({"method": m, **{f"K{K}": next((r["correct"] for r in T["H_ranking"]
                                                    if r["method"] == m and r["K"] == K), None) for K in ks}})
    for s in SOURCES:
        rows.append({"method": f"{LABEL[s]} first choice, Drex on abstention",
                     **{f"K{K}": next(r["fallback_correct"] for r in T["A_complementarity"] if r["K"] == K
                                      and r["source"] == LABEL[s]) for K in ks}})
    for name in ("FSN+SYN agreement", "S3 consensus", "S4 consensus"):
        rows.append({"method": f"{name}, else Drex", **{f"K{K}": int(MR[K][name].sum()) for K in ks}})
    out["corr3_correct_by_K"] = rows
    rows = []
    gold, drex = D["gold"], D["codes"][:, 0]
    right = drex == gold
    n = D["n"]
    for K in ks:
        for r in T["A_complementarity"]:
            if r["K"] != K:
                continue
            corr = r["BC"] + r["OS"]
            rows.append({"K": K, "method": r["source"], "votes": r["available"], "correct_votes": corr, "n": n,
                         "conditional_accuracy": rnd(ratio(corr, r["available"]), 4),
                         "accuracy_abstentions_wrong": rnd(corr / n, 4), "drex_correct_on_abstentions": r["NP_plus"],
                         "fallback_correct": corr + r["NP_plus"], "fallback_accuracy": rnd((corr + r["NP_plus"]) / n, 4)})
            par.add("1C.2 internal", f"K{K} {r['source']}: fallback correct = correct votes + Drex-correct abstentions",
                    r["fallback_correct"], corr + r["NP_plus"])
    for K in ks:
        P_ = P[K]["code"]
        f, s = P_["fsn"], P_["syn"]
        agree = (f != "") & (s != "") & (f == s)
        for name, votes, code in (("FSN+SYN agreement", agree, f),
                                  ("S3 consensus", None, UNFUSED), ("S4 consensus", None, SOURCES)):
            if votes is None:
                _, cons = consensus_right(np, P_, drex, gold, code)
                votes, code = cons != "", cons
            corr = int((votes & (code == gold)).sum())
            abst_ok = int((~votes & right).sum())
            rows.append({"K": K, "method": name, "votes": int(votes.sum()), "correct_votes": corr, "n": n,
                         "conditional_accuracy": rnd(ratio(corr, int(votes.sum())), 4),
                         "accuracy_abstentions_wrong": rnd(corr / n, 4), "drex_correct_on_abstentions": abst_ok,
                         "fallback_correct": corr + abst_ok, "fallback_accuracy": rnd((corr + abst_ok) / n, 4)})
            par.add("1C.2 internal", f"K{K} {name}: fallback correct = policy correct", int(MR[K][name].sum()),
                    corr + abst_ok)
    out["corr6_three_measures"] = rows
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Phase 1C.1 reproduction (prior run found by provenance)
# ----------------------------------------------------------------------------------------------------------------------
def find_prior(exp, explicit, inputs, ks, historical):
    """The prior Phase 1C.1 run whose provenance names the same inputs (sha256), K and historical-profile setting."""
    cands = [Path(explicit)] if explicit else sorted(p for p in Path(exp).glob("phase1c_*") if p.is_dir())
    matches, notes = [], []
    for p in cands:
        f = p / "summary.json"
        if not f.is_file():
            notes.append(f"{p.name}: no summary.json")
            continue
        S = json.loads(f.read_text())
        prov = S.get("provenance") or {}
        opt = prov.get("options") or {}
        why = []
        if sorted((prov.get("inputs_sha256") or {}).values()) != sorted(inputs.values()):
            why.append("different input hashes")
        if opt.get("ks") != ks:
            why.append(f"ks {opt.get('ks')}")
        if bool(opt.get("validate_historical")) != bool(historical):
            why.append(f"validate_historical {opt.get('validate_historical')}")
        if why:
            notes.append(f"{p.name}: " + ", ".join(why))
        else:
            matches.append((p, S))
    if explicit and not matches:
        fail(f"--phase1c1-dir does not match this run by provenance ({'; '.join(notes)})")
    if len(matches) > 1:
        fail(f"{len(matches)} Phase 1C.1 runs match by provenance; give --phase1c1-dir")
    return (matches[0] if matches else (None, None)), notes


def normal(x):
    return json.loads(json.dumps(x, default=P1C.jsonable))


def reproduce_prior(T_old, old_items, prior_dir, S, original_checks, par):
    kind = "phase1c1 reproduction"
    prov = S.get("provenance") or {}
    par.add(kind, "ihca_phase1c.py sha256 equals the prior run's", prov.get("script_sha256"),
            P1C.sha256(HERE / "ihca_phase1c.py"))
    prior_T = S.get("tables") or {}
    new_T = normal(T_old)
    for name, rows in prior_T.items():
        got = new_T.get(name)
        if name == "A_own_top1" and got is not None:
            strip = lambda rr: [{k: v for k, v in r.items() if not k.startswith("unrestricted_")} for r in rr]  # noqa: E731
            rows, got = strip(rows), strip(got)
        if got is None:
            par.add(kind, f"table {name}: present in this run", True, False)
            continue
        diff = sum(1 for a, b in zip(rows, got) if a != b) + abs(len(rows) - len(got))
        par.add(kind, f"table {name}: rows differing from the prior run ({len(rows)} rows)", 0, diff)
    prior_items = S.get("parity") or []
    new_by = {(x["kind"], x["check"]): x for x in normal(old_items)}
    passed = [x for x in prior_items if x.get("ok")]
    same = sum(1 for x in passed if (x["kind"], x["check"]) in new_by and new_by[(x["kind"], x["check"])]["ok"]
               and new_by[(x["kind"], x["check"])]["expected"] == x["expected"]
               and new_by[(x["kind"], x["check"])]["actual"] == x["actual"])
    par.add(kind, f"prior passed checks reproduced with the same values ({len(passed)})", len(passed), same)
    skipped = [x for x in prior_items if x.get("ok") is None]
    now = [new_by.get((x["kind"], x["check"]), {}).get("ok") for x in skipped]
    if original_checks:
        par.add(kind, f"prior skipped checks now resolved and passed ({len(skipped)})", len(skipped),
                sum(1 for v in now if v is True))
    else:
        par.add(kind, f"prior skipped checks still skipped without --original-checks ({len(skipped)})", len(skipped),
                sum(1 for v in now if v is None))
    return {"prior_dir": prior_dir.name, "prior_passed": len(passed), "prior_skipped": len(skipped),
            "prior_failed": sum(1 for x in prior_items if x.get("ok") is False),
            "prior_commit": (prov.get("git") or {}).get("commit"),
            "prior_created_utc": prov.get("created_utc")}


# ----------------------------------------------------------------------------------------------------------------------
# historical (1C.2) and derived expectations
# ----------------------------------------------------------------------------------------------------------------------
def historical_1c2(D, T2, meta_g2, own_rows, kmax, par):
    h = P1C.HISTORICAL_IHCA
    kind = "historical IH-CA (1C.2)"
    hits = h["drex_cumulative_hits"]
    g4 = {r["subgroup"]: r["n"] for r in T2.get("g4_presence", [])}
    exp21 = hits[255] - hits[kmax]
    exp0 = h["mentions"] - hits[255]
    got21 = int(((D["g_rank"] > kmax)).sum())
    got0 = int((D["g_rank"] == 0).sum())
    par.add(kind, f"G4 at K{kmax}: references at Drex rank 21-255 ({hits[255]} - {hits[kmax]})", exp21, got21)
    par.add(kind, f"G4 at K{kmax}: references absent from the 255 options ({h['mentions']} - {hits[255]})", exp0, got0)
    if g4:
        par.add(kind, "G4 table sizes (21-255, absent)", [exp21, exp0],
                [g4.get("Drex rank 21-255"), g4.get("absent from Drex's 255 options")])
    if meta_g2:
        K = meta_g2["K"]
        g2 = h["four_groups_S4"].get(K, [None] * 4)[1]
        if g2 is not None:
            par.add(kind, f"G2 at K{K} = A + B", g2, meta_g2["sizes"]["A"] + meta_g2["sizes"]["B"])
    kind = "derived expectation"
    for r in T2.get("own_first_measured", []):
        s = next(k for k, v in LABEL.items() if v == r["source"])
        par.add(kind, f"{r['source']} unrestricted own first pick (derived {DERIVED['unrestricted_own_top1'][s]})",
                DERIVED["unrestricted_own_top1"][s], r["unrestricted_first_correct_exact"])
    for r in own_rows:
        s = next(k for k, v in LABEL.items() if v == r["source"])
        par.add(kind, f"{r['source']} correct own first pick visible inside Drex top 20",
                DERIVED["visible_inside_top20"][s], r["own_top1_inside_top20_and_correct"])
    pref = next((r for r in T2.get("r1_fix_break_preferences", []) if r["K"] == 20 and r["population"] == "R1 fixes"), None)
    if pref:
        for s, v in DERIVED["r1_fixes_source_prefers_gold_K20"].items():
            par.add(kind, f"K20 R1 fixes where {LABEL[s]} prefers gold", v, pref[f"{LABEL[s]}_prefers_gold"])
    if meta_g2 and meta_g2["K"] == 20:
        for p, v in DERIVED["g2_populations_K20"].items():
            par.add(kind, f"K20 population {p} size", v, meta_g2["sizes"][p])


# ----------------------------------------------------------------------------------------------------------------------
# main computation
# ----------------------------------------------------------------------------------------------------------------------
def compute(np, args):
    ks = sorted({int(k) for k in str(args.ks).split(",") if k.strip()})
    ns = argparse.Namespace(export_dir=args.export_dir, fit_dir=args.fit_dir, phase1b_dir=args.phase1b_dir,
                            ks=",".join(map(str, ks)), validate_historical=args.validate_historical,
                            original_checks=args.original_checks, out_dir=None)
    R_ = P1C.compute(np, ns)                          # every Phase 1C.1 analysis and check, unchanged
    par = R_["parity"]
    n_old = len(par.items)
    D, F, P, T = R_["D"], R_["F"], R_["P"], R_["tables"]
    T_old = dict(T)
    prov1 = P1C.provenance(ns, R_, np)
    T2, srv = {}, {}
    # prior 1C.1 run
    (prior_dir, prior_S), prior_notes = find_prior(D["exp"], args.phase1c1_dir, prov1["inputs_sha256"], ks,
                                                   args.validate_historical)
    prior = None
    if prior_dir is None:
        par.skipped("phase1c1 reproduction", "prior Phase 1C.1 run", "no matching phase1c_* folder: "
                    + ("; ".join(prior_notes) or "none found"))
    else:
        prior = reproduce_prior(T_old, par.items[:n_old], prior_dir, prior_S, args.original_checks, par)
    # 1 original files
    orig_info = None
    if args.original_checks:
        OR, info = load_originals(D)
        t, s1 = original_audit(np, D, OR, info, T["A_own_top1"], P, ks, par)
        T2.update(t)
        srv["own_first_gaps"] = s1
        t, s2 = g4_analysis(np, D, OR, D["kmax"], par)
        T2.update(t)
        srv["g4_mentions"] = s2
        orig_info = {"errors_in_predictions": info["errors"], "multiple_ok_rows": info["multi_ok"],
                     "requests_for_source_order": info["n_requests"], "files_sha256": info["files_sha256"]}
    else:
        par.skipped("original audit", "original-file audit and G4 analysis", "needs --original-checks")
    # 3 comparisons
    rows, MR = comparisons(np, D, P, F, T, ks, par)
    T2["paired_comparisons"] = rows
    # 4 controls
    T2["controls_interpretation"] = controls_check(np, D, P, T, ks, par)
    # 5 correlation
    T2["confidence_margin_correlation"] = correlations(np, D)
    # 6 fixes / breaks
    T2.update(fixes_breaks(np, D, P, F, ks, par))
    # 7 G2 at the largest K with saved R1 picks (K = 20 on IH-CA)
    meta_g2, pops = None, None
    Kg = max([K for K in ks if ("R1", K) in F["picks"]] or [0])
    if Kg:
        t, s3, meta_g2, pops = g2_analysis(np, D, P, F, Kg, par)
        T2.update(t)
        srv["g2_mentions"] = s3
    # 8 correction log
    T2.update(correction_tables(np, D, T, MR, P, ks, par))
    if args.validate_historical:
        historical_1c2(D, T2, meta_g2, T["A_own_top1"], D["kmax"], par)
    R_.update({"n_old": n_old, "tables2": T2, "server2": srv, "prior": prior, "prior_notes": prior_notes,
               "orig_info": orig_info, "meta_g2": meta_g2, "ks": ks, "prov1": prov1, "T_old": T_old})
    return R_


def blocking(par):
    return [x for x in par.failures if x["kind"] not in ADVISORY]


# ----------------------------------------------------------------------------------------------------------------------
# reports and outputs
# ----------------------------------------------------------------------------------------------------------------------
def counts_by_kind(items):
    kinds = []
    for x in items:
        if x["kind"] not in kinds:
            kinds.append(x["kind"])
    return [{"kind": k, "passed": sum(1 for x in items if x["kind"] == k and x["ok"]),
             "failed": sum(1 for x in items if x["kind"] == k and x["ok"] is False),
             "skipped": sum(1 for x in items if x["kind"] == k and x["ok"] is None)} for k in kinds]


def totals(items):
    return {"passed": sum(1 for x in items if x["ok"]), "failed": sum(1 for x in items if x["ok"] is False),
            "skipped": sum(1 for x in items if x["ok"] is None)}


def cols_of(rows):
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    return cols


def report_md(R_, prov):
    T2, par, D = R_["tables2"], R_["parity"], R_["D"]
    old, new = par.items[:R_["n_old"]], par.items[R_["n_old"]:]
    to, tn = totals(old), totals(new)
    md = P1C.md_table
    L = ["# R2-SURF Phase 1C.2: original-file validation, uncertainty and residual errors (retrospective)", "",
         f"Export `{prov['export']}`, fit `{prov['fit_dir']}`, Phase 1B `{prov['phase1b_dir']}`, prior Phase 1C.1 "
         f"`{(R_['prior'] or {}).get('prior_dir', 'not found')}`; commit `{prov['git']['commit']}` (working tree clean: "
         f"{prov['git']['working_tree_clean']}); K {R_['ks']}; {D['n']} mentions, {len(set(D['group']))} notes; options "
         f"{prov['options']}; Python {prov['python']}, NumPy {prov['numpy']}.", "",
         "**Status of the numbers.** Measured: counts from the frozen export, the saved out-of-fold picks and scores, and "
         "(with --original-checks) the original lists. Derived: arithmetic on measured counts. Oracle bounds use the answer "
         "key. Explanations are hypotheses. Same cohort as Phase 1; no refitting, so intervals omit refitting "
         "uncertainty.", "",
         "## Validation ledger", "",
         f"Phase 1C.1 checks (old): {to['passed']} passed, {to['failed']} failed, {to['skipped']} skipped. New Phase 1C.2 "
         f"checks: {tn['passed']} passed, {tn['failed']} failed, {tn['skipped']} skipped (of which advisory "
         f"'derived expectation' failures: {sum(1 for x in new if x['kind'] in ADVISORY and x['ok'] is False)}).", "",
         "Old checks by kind:", "", md(counts_by_kind(old), ["kind", "passed", "failed", "skipped"]), "",
         "New checks by kind:", "", md(counts_by_kind(new), ["kind", "passed", "failed", "skipped"]), "",
         "Skipped checks and derived-expectation mismatches:", "",
         md([x for x in par.items if x["ok"] is None or (x["kind"] in ADVISORY and x["ok"] is False)],
            ["kind", "check", "expected", "actual", "note"]), "",
         f"Prior Phase 1C.1 run: {R_['prior'] or 'not found'}; candidates considered: {R_['prior_notes'] or 'none'}.", "",
         "Every check is listed in report_appendix.md. The regenerated Phase 1C.1 report is report_phase1c1.md.", ""]
    sec = [("1. Original-list audit (exact matching, last occurrence, as the export)", ["list_audit", "normalisation"]),
           ("1b. Unrestricted own first pick, measured from the lists, and its gap to the top-20 export",
            ["own_first_measured", "own_first_gap"]),
           ("2. Gold outside Drex's top 20 (G4)", ["g4_presence", "g4_rank_bins", "g4_drex_rank"]),
           ("3. Paired comparisons (5,000 note resamples, seed 20261213, ratio of sums; fixed predictions)",
            ["paired_comparisons"]),
           ("4. Controls and what they can be read for", ["controls_interpretation"]),
           ("5. Drex confidence and margin (unique mentions)", ["confidence_margin_correlation"]),
           ("6. R1 fixes and breaks", ["r1_fix_break_preferences", "r1_fix_break_overlap", "r1_fsn_syn_summary",
                                       "r1_fsn_syn_states", "groups_vs_r1"]),
           ("7. G2 at the largest K: A fixed / B left wrong / C (>= 2 unfused favour gold) / D",
            ["g2_populations", "g2_distributions", "g2_support", "g2_partition", "g2_decomposition"]),
           ("8. Tables for the Phase 1C.1 correction log", ["corr1_positive_net_bands", "corr2_r1_fixes_unfused_support",
                                                            "corr3_correct_by_K", "corr6_three_measures"])]
    for title, names in sec:
        L += [f"## {title}", ""]
        for nm in names:
            rows = T2.get(nm)
            if not rows:
                L += [f"{nm}: not computed (see skipped checks).", ""]
                continue
            L += [f"### {nm}", "", md(rows, cols_of(rows)), ""]
        if title.startswith("7") and R_["meta_g2"]:
            L += [f"Score reconstruction: {R_['meta_g2']}", ""]
    L += ["## Notes", "",
          "- Populations A-D: " + "; ".join(f"{k} = {v}" for k, v in POP_DEF.items()) + ".",
          "- Support difference delta = 1/sqrt(rank gold) - 1/sqrt(rank Drex pick); rank-501 convention keeps missing "
          "codes at 501 and leaves both-missing apart.",
          "- Score contributions use each mention's saved outer-fold raw coefficients (Drex: 1 + learned correction on "
          "log p500, floor 1e-12); positive values favour gold. Means are descriptive.",
          "- Correlation: Pearson on values; Spearman = Pearson on average ranks (ties get the mean rank).", ""]
    return "\n".join(L)


def appendix_md(R_, prov):
    par = R_["parity"]
    items = [dict(x, set=("old (1C.1)" if j < R_["n_old"] else "new (1C.2)")) for j, x in enumerate(par.items)]
    L = ["# R2-SURF Phase 1C.2: appendix", "", f"Export `{prov['export']}`, commit `{prov['git']['commit']}`, created "
         f"{prov['created_utc']}.", "", "## All checks", "",
         P1C.md_table(items, ["set", "kind", "check", "expected", "actual", "ok", "note"]), ""]
    return "\n".join(L)


def provenance(args, R_, np):
    prov = dict(R_["prov1"])
    prov["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    F = R_["F"]
    extra = {}
    for f in ("coefficients.csv",):
        if (F["dir"] / f).is_file():
            extra[f"{F['dir'].name}/{f}"] = P1C.sha256(F["dir"] / f)
    if R_["prior"]:
        p = R_["D"]["exp"] / R_["prior"]["prior_dir"] / "summary.json"
        extra[f"{R_['prior']['prior_dir']}/summary.json"] = P1C.sha256(p)
    prov.update({"phase": "1C.2", "command": [Path(sys.executable).name] + sys.argv[:1] + sys.argv[1:],
                 "scripts_sha256": {f: P1C.sha256(HERE / f)
                                    for f in ("ihca_phase1c2.py", "ihca_phase1c.py", "ihca_ranker.py", "ihca_audit.py")},
                 "extra_inputs_sha256": extra, "original_files": R_["orig_info"],
                 "options": {**prov["options"], "phase1c1_dir": (R_["prior"] or {}).get("prior_dir"),
                             "score_tolerance": SCORE_TOL},
                 "python": platform.python_version(), "numpy": np.__version__})
    return prov


def write_server(srv_dir, R_):
    srv_dir.mkdir(exist_ok=True)
    P1C.write_csv(srv_dir / "p1c_mentions.csv", P1C.mention_audit_rows(R_))
    for name, rows in R_["server2"].items():
        if rows:
            P1C.write_csv(srv_dir / f"p1c2_{name}.csv", rows)
    (srv_dir / "README.txt").write_text("Mention-level rows with case and note ids. Keep on the approved server; do not "
                                        "share.\n")


def write_outputs(R_, out, prov):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in R_["T_old"].items():
        if rows:
            P1C.write_csv(out / f"p1c_{name}.csv", rows)
    for name, rows in R_["tables2"].items():
        if rows:
            P1C.write_csv(out / f"p1c2_{name}.csv", rows)
    write_server(out / "server_only", R_)
    par = R_["parity"]
    S = {"provenance": prov, "n": R_["D"]["n"], "ks": R_["ks"], "n_old_checks": R_["n_old"],
         "old_totals": totals(par.items[:R_["n_old"]]), "new_totals": totals(par.items[R_["n_old"]:]),
         "prior": R_["prior"], "meta_g2": R_["meta_g2"], "parity": par.items, "tables_phase1c1": R_["T_old"],
         "tables": R_["tables2"]}
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=P1C.jsonable))
    (out / "report.md").write_text(report_md(R_, prov))
    (out / "report_appendix.md").write_text(appendix_md(R_, prov))
    old = dict(R_, parity=P1C.Parity(), tables=R_["T_old"])
    old["parity"].items = par.items[:R_["n_old"]]
    (out / "report_phase1c1.md").write_text(P1C.report_md(old, prov))
    (out / "report_phase1c1_appendix.md").write_text(P1C.appendix_md(old, prov))


def resolve_out(args):
    exp = Path(args.export_dir)
    out = Path(args.out_dir) if args.out_dir else exp / f"phase1c2_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    if out.exists() and any(out.iterdir()):
        fail("the output folder exists and is not empty")
    return out


def run(args, np):
    out = resolve_out(args)
    R_ = compute(np, args)
    prov = provenance(args, R_, np)
    par = R_["parity"]
    stops = blocking(par)
    if stops:
        out.mkdir(parents=True, exist_ok=True)
        (out / "parity_failures.json").write_text(json.dumps(
            {"provenance": prov, "failures": stops, "old_totals": totals(par.items[:R_["n_old"]]),
             "new_totals": totals(par.items[R_["n_old"]:]), "all_checks": par.items}, indent=1, default=P1C.jsonable))
        write_server(out / "server_only", R_)
        for x in stops:
            print(f"  FAILED [{x['kind']}] {x['check']}: expected {x['expected']}, got {x['actual']}")
        fail(f"{len(stops)} check(s) failed; details in {out.name}/parity_failures.json; no report written")
    write_outputs(R_, out, prov)
    return out, R_


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--fit-dir", default=None, help="default: the only fit_* folder of the export")
    ap.add_argument("--phase1b-dir", default=None, help="default: the only phase1b_* folder of the export")
    ap.add_argument("--phase1c1-dir", default=None,
                    help="the prior Phase 1C.1 run (default: the only phase1c_* folder matching by provenance)")
    ap.add_argument("--ks", default="5,10,20")
    ap.add_argument("--out-dir", default=None, help="default: <export>/phase1c2_<UTC> (must not exist or be empty)")
    ap.add_argument("--validate-historical", action="store_true")
    ap.add_argument("--original-checks", action="store_true",
                    help="read the original request, prediction and entity files (read-only)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    import numpy as np
    t0 = time.time()
    try:
        out, R_ = run(args, np)
    except Phase1CError as e:
        sys.exit(f"STOPPED: {e}")
    par = R_["parity"]
    to, tn = totals(par.items[:R_["n_old"]]), totals(par.items[R_["n_old"]:])
    print(f"Phase 1C.2: {R_['D']['n']} mentions, {len(set(R_['D']['group']))} notes, K {R_['ks']}; wrote {out.name} "
          f"({time.time() - t0:.0f}s)")
    print(f"  old (1C.1) checks: {to['passed']} passed, {to['failed']} failed, {to['skipped']} skipped")
    print(f"  new (1C.2) checks: {tn['passed']} passed, {tn['failed']} failed, {tn['skipped']} skipped")
    for r in counts_by_kind(par.items[R_["n_old"]:]):
        print(f"    {r['kind']}: {r['passed']} passed, {r['failed']} failed, {r['skipped']} skipped")
    for x in par.items:
        if x["kind"] in ADVISORY and x["ok"] is False:
            print(f"  derived expectation differs: {x['check']}: expected {x['expected']}, measured {x['actual']}")
    if R_["meta_g2"]:
        print(f"  G2 populations at K {R_['meta_g2']['K']}: {R_['meta_g2']['sizes']}; max decomposition error "
              f"{R_['meta_g2']['max_decomposition_error']:.3g}")


if __name__ == "__main__":
    main()
