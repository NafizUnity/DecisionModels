#!/usr/bin/env python3
"""R2-SURF Phase 1C: retrieval complementarity diagnostics on the frozen IH-CA ranker export (Experiment 1).

Model-free and read-only. Reads the Phase 1 export (candidates.csv, export_meta.json, folds.json), the Phase 1 fit
(oof_mentions.csv, oof_candidates.csv, summary.json) and the Phase 1B outputs (residual_mentions.csv, summary.json).
Writes only to a new folder <export-dir>/phase1c_<UTC>/ (or --out-dir, which must not exist or must be empty). No
model is fitted, no inference is run and no earlier output is changed.

  ~/DecisionModels/miniforge3/envs/realdata-drex/bin/python ihca_phase1c.py \
      --export-dir RESULTS/gemini500/ihca_ranker_<export time> \
      [--fit-dir <export>/fit_<time>] [--phase1b-dir <export>/phase1b_<time>] [--ks 5,10,20] \
      [--validate-historical] [--original-checks]

Definitions (r2surf_phase1c_understanding.md, as approved):
  pool       Drex's top K (its order over the 255 shown options, ties to the earlier shown option). K never cuts a
             source list: every candidate keeps its original rank in csv_dense / snomed_fsn / snomed_syn (1-500,
             501 = missing) and in the fused RRF list (1-255).
  preference the pool candidate with the smallest valid rank in a source, ties to the earlier Drex rank; a source
             whose pool candidates are all 501 abstains. RRF always prefers (checked).
  cells      BC both correct, OD only Drex correct, OS only source correct, BW both wrong (same / different code),
             NP+ abstention with Drex correct, NP- abstention with Drex wrong: six disjoint cells over all mentions.
             The Phase 1 fallback policy (Drex on abstention) is derived: BC_fb = BC + NP+, BW_same_fb = BW_same + NP-.
  oracles    first-choice oracle: a hit if the reference is among the distinct proposed codes (Drex's first pick and
             the available first choices of the named sources). Candidate oracle: reference at Drex rank 1..K. Only
             the candidate oracle bounds a ranker that may pick any pool candidate.
Analyses: A complementarity, B by Drex confidence, C by probability margin, D source agreement (CSV/FSN/SYN primary,
+RRF for history), E reference location, F oracle bounds and a four-group breakdown against saved R1 picks,
G changing K, H ranking metrics from saved out-of-fold picks (no refit), I graded retrieval support; deterministic
controls; paired note bootstrap (5,000 draws, seed 20261213, ratio of sums, the same draws for every comparison).

Shareable outputs (aggregate CSVs, summary.json, report.md, report_appendix.md) hold counts and rates only: no case
or note ids, no text. Mention-level audit rows go to server_only/ and stay on the server. The console prints counts.
Parity kinds: export_meta and phase1 / phase1b (against the saved files), internal (identities inside this run: the
four groups partition the mentions, R1 fixes = fixes in groups 2 + 3, R1 breaks = breaks in group 1, no R1 fix in
group 4, R0 = Drex), historical IH-CA (--validate-historical only) and original (--original-checks only; otherwise
recorded as skipped). On any failure the script prints the failed checks, writes parity_failures.json (and
server_only/ details) and stops without a report.
--original-checks (off by default) reads the original entity and request files read-only: duplicate codes in the raw
lists, codes matching only after case/dot normalisation, unrestricted source top-1 and raw support for references
outside Drex's top 20. It never changes the candidate pool.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ihca_ranker as R  # noqa: E402  (constants only; importing it reads no data)

SOURCES = ("rrf", "csv", "fsn", "syn")
UNFUSED = ("csv", "fsn", "syn")
SETS = {"S3": UNFUSED, "S4": SOURCES}
SET_LABEL = {"S3": "CSV+FSN+SYN", "S4": "RRF+CSV+FSN+SYN"}
LABEL = {"rrf": "RRF", "csv": "CSV", "fsn": "FSN", "syn": "SYN"}
RAW_LIST = {"csv": "csv_dense", "fsn": "snomed_fsn", "syn": "snomed_syn"}
MISSING = 501
VALID_MAX = {"rrf": 255, "csv": 500, "fsn": 500, "syn": 500}
MAX_OPTIONS = 255
MODELS = ("R0", "R1", "R2", "R3")
HIT_KS = (1, 3, 5, 10, 20)
MARGIN_BINS = ((0.0, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.40), (0.40, 0.60), (0.60, 1.0))
REF_GROUPS = (("2", 2, 2), ("3", 3, 3), ("4-5", 4, 5), ("6-10", 6, 10), ("11-20", 11, 20),
              ("21-255", 21, MAX_OPTIONS), ("absent", 0, 0))
K_PAIRS = ((5, 20), (5, 10), (10, 20))
SPARSE_N = 30
FLOAT_TOL = 1e-9

# Historical IH-CA values (ihca_ranker_phase1_report.md, ihca_ranker_phase1b_report.md, Phase 1 / 1B summaries).
# Used ONLY with --validate-historical, after every calculation, to compare; never as an input or a default.
HISTORICAL_IHCA = {
    "mentions": 1095, "notes": 79, "candidate_rows": 21900,
    "drex_correct": 680, "drex_errors": 415,
    "drex_cumulative_hits": {1: 680, 2: 851, 3: 909, 5: 977, 10: 1022, 20: 1044, 255: 1072},
    "fallback_correct_K5": {"csv": 464, "rrf": 653, "fsn": 666, "syn": 691},
    "syn_fallback_cells_K5": {"BC": 568, "OD": 112, "OS": 123, "BW": 292},
    "source_fixes": {5: {"csv": 60, "rrf": 93, "fsn": 120, "syn": 123}, 20: {"csv": 41, "rrf": 87, "fsn": 113, "syn": 133}},
    "any_of_four_fixes": {5: 160, 20: 168}, "all_four_fixes": {5: 32, 20: 14},
    "drex_or_any_of_four": {5: 840, 10: 852, 20: 848},
    "drex_mrr_4dp": 0.7389,
    # derived: group 2 = (Drex or any of four) - 680, group 4 = 1095 - reference in pool, group 3 = 415 - g2 - g4
    "four_groups_S4": {5: [680, 160, 137, 118], 10: [680, 172, 170, 73], 20: [680, 168, 196, 51]},
    "R1": {5: {"correct": 728, "fixes": 77, "breaks": 29},
           10: {"correct": 728, "fixes": 82, "breaks": 34},
           20: {"correct": 737, "fixes": 85, "breaks": 28, "hit@3": 945, "hit@5": 996, "hit@10": 1032, "hit@20": 1044,
                "mrr_4dp": 0.7762}},
    "R3_K5": {"correct": 728, "fixes": 79, "breaks": 31},
    # derived from the Phase 1B per-fold source_own_top1_accuracy x fold sizes (219 per fold); pending direct
    # verification against the original files (--original-checks). Never used as a measured value.
    "unrestricted_own_top1_derived": {"csv": 332, "rrf": 576, "fsn": 549, "syn": 602},
}


class Phase1CError(Exception):
    """A stop: invalid input, a broken invariant or a failed parity check."""


def fail(msg):
    raise Phase1CError(msg)


def ratio(a, b):
    return None if not b else a / b


def rnd(x, d=6):
    return None if x is None else round(float(x), d)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def as_int(v, what):
    s = str(v).strip()
    try:
        x = int(s)
    except (TypeError, ValueError):
        fail(f"{what}: not an integer ({v!r})")
    return x


def as_float(v, what):
    try:
        x = float(v)
    except (TypeError, ValueError):
        fail(f"{what}: not a number ({v!r})")
    if not math.isfinite(x):
        fail(f"{what}: not finite")
    return x


def read_csv(path):
    with open(path, encoding="utf8", newline="") as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
        return rows, list(rd.fieldnames or [])


# ----------------------------------------------------------------------------------------------------------------------
# loading and validation
# ----------------------------------------------------------------------------------------------------------------------
def load_export(np, exp):
    """The frozen export as arrays, after every structural check. Mentions are sorted by case id (as Phase 1/1B)."""
    exp = Path(exp)
    for f in ("candidates.csv", "export_meta.json", "folds.json"):
        if not (exp / f).is_file():
            fail(f"{f} not found in the export folder")
    meta = json.loads((exp / "export_meta.json").read_text())
    folds = json.loads((exp / "folds.json").read_text())
    kmax = int(meta.get("kmax", R.KMAX))
    rows, header = read_csv(exp / "candidates.csv")
    missing = [c for c in R.COLUMNS if c not in header]
    if missing:
        fail(f"candidates.csv lacks columns {missing}")
    cases = collections.defaultdict(list)
    for r in rows:
        if not r["case_id"]:
            fail("candidates.csv: a row has no case_id")
        cases[r["case_id"]].append(r)
    ids = sorted(cases)
    if not ids:
        fail("candidates.csv has no mentions")
    codes, prob, gold, g_rank, p1, group, note = [], [], [], [], [], [], []
    ranks = {s: [] for s in SOURCES}
    dup_valid = {s: 0 for s in SOURCES}
    for i, c in enumerate(ids):
        rs = cases[c]
        where = f"mention #{i}"
        drk = sorted(as_int(r["drex_rank"], f"{where} drex_rank") for r in rs)
        if drk != list(range(1, kmax + 1)):
            fail(f"{where}: Drex ranks are not exactly 1..{kmax} ({len(rs)} rows)")
        rs.sort(key=lambda r: int(r["drex_rank"]))
        first = rs[0]
        for key in ("note_id", "group_id", "gold", "gold_rank", "drex_p1"):
            if any(r[key] != first[key] for r in rs):
                fail(f"{where}: {key} differs between its candidate rows")
        cc = [r["code"] for r in rs]
        if any(not x for x in cc) or len(set(cc)) != kmax:
            fail(f"{where}: empty or duplicate candidate code")
        pp = [as_float(r["p500"], f"{where} p500") for r in rs]
        if any(x < 0 or x > 1 for x in pp):
            fail(f"{where}: a probability outside [0, 1]")
        if any(pp[j] < pp[j + 1] for j in range(kmax - 1)):
            fail(f"{where}: probabilities are not in Drex's order")
        if abs(as_float(first["drex_p1"], f"{where} drex_p1") - pp[0]) > 1e-12:
            fail(f"{where}: drex_p1 differs from the rank-1 probability")
        g = first["gold"]
        if not g:
            fail(f"{where}: empty reference")
        gr = as_int(first["gold_rank"], f"{where} gold_rank")
        if not 0 <= gr <= MAX_OPTIONS:
            fail(f"{where}: gold_rank {gr} outside 0..{MAX_OPTIONS}")
        if 1 <= gr <= kmax:
            if cc[gr - 1] != g:
                fail(f"{where}: gold_rank does not point at the reference")
        elif g in cc:
            fail(f"{where}: the reference is in the top {kmax} but gold_rank is {gr}")
        for s in SOURCES:
            rr = [as_int(r[f"{s}_rank"], f"{where} {s}_rank") for r in rs]
            hi = VALID_MAX[s] if s == "rrf" else MISSING
            if any(x < 1 or x > hi for x in rr):
                fail(f"{where}: {s}_rank outside 1..{hi}")
            valid = [x for x in rr if x <= VALID_MAX[s]]
            if len(valid) != len(set(valid)):
                dup_valid[s] += 1
            ranks[s].append(rr)
        codes.append(cc)
        prob.append(pp)
        gold.append(g)
        g_rank.append(gr)
        p1.append(pp[0])
        group.append(first["group_id"])
        note.append(first["note_id"])
    outer = folds.get("outer") or {}
    if any(g not in outer for g in set(group)):
        fail("folds.json: a note group of the export has no outer fold")
    if "mentions_per_outer_fold" in folds:
        cnt = collections.Counter(outer[g] for g in group)
        got = [cnt.get(f, 0) for f in range(len(folds["mentions_per_outer_fold"]))]
        if got != list(folds["mentions_per_outer_fold"]):
            fail("folds.json: mentions per outer fold differ from the export")
    return {"exp": exp, "meta": meta, "folds": folds, "kmax": kmax, "ids": ids, "n": len(ids),
            "candidate_rows": len(rows), "codes": np.array(codes, dtype=object), "p": np.array(prob, dtype=float),
            "gold": np.array(gold, dtype=object), "g_rank": np.array(g_rank, dtype=int), "p1": np.array(p1),
            "group": group, "note": note, "ranks": {s: np.array(v, dtype=int) for s, v in ranks.items()},
            "duplicate_valid_ranks": dup_valid,
            "group_differs_from_note": sum(a != b for a, b in zip(group, note))}


def load_fit(np, D, fit_dir):
    """Saved out-of-fold picks per (model, K) with every consistency check against the export."""
    fit_dir = Path(fit_dir)
    om = fit_dir / "oof_mentions.csv"
    sm = fit_dir / "summary.json"
    for f in (om, sm):
        if not f.is_file():
            fail(f"{f.name} not found in the fit folder")
    rows, header = read_csv(om)
    need = ("model", "K", "case_id", "gold", "drex_pick", "new_pick", "gold_rank_before", "gold_rank_after")
    if any(c not in header for c in need):
        fail("oof_mentions.csv lacks expected columns")
    idx = {c: i for i, c in enumerate(D["ids"])}
    by = collections.defaultdict(dict)
    for r in rows:
        key = (r["model"], as_int(r["K"], "oof K"))
        if r["case_id"] not in idx:
            fail("oof_mentions.csv: a mention not in the export")
        if r["case_id"] in by[key]:
            fail("oof_mentions.csv: a duplicate (model, K, mention) row")
        by[key][r["case_id"]] = r
    n, codes, gold, g_rank = D["n"], D["codes"], D["gold"], D["g_rank"]
    picks, new_rank = {}, {}
    for key, rr in by.items():
        model, K = key
        if len(rr) != n:
            fail(f"oof_mentions.csv: {model} K {K} covers {len(rr)} of {n} mentions")
        pick = np.empty(n, dtype=object)
        nr = np.zeros(n, dtype=int)
        for c, r in rr.items():
            i = idx[c]
            if r["gold"] != gold[i] or r["drex_pick"] != codes[i, 0]:
                fail(f"oof_mentions.csv: {model} K {K}: reference or Drex pick differs from the export")
            if as_int(r["gold_rank_before"], "gold_rank_before") != g_rank[i]:
                fail(f"oof_mentions.csv: {model} K {K}: gold_rank_before differs from the export")
            if r["new_pick"] not in list(codes[i, :K]):
                fail(f"oof_mentions.csv: {model} K {K}: a pick outside Drex's top K")
            a = as_int(r["gold_rank_after"], "gold_rank_after")
            if 1 <= g_rank[i] <= K:
                if not 1 <= a <= K:
                    fail(f"oof_mentions.csv: {model} K {K}: reference in the pool but ranked outside it")
            elif a != g_rank[i]:
                fail(f"oof_mentions.csv: {model} K {K}: Drex's order beyond K not preserved")
            if (r["new_pick"] == gold[i]) != (a == 1):
                fail(f"oof_mentions.csv: {model} K {K}: pick and reference rank disagree")
            pick[i], nr[i] = r["new_pick"], a
        picks[key], new_rank[key] = pick, nr
    oc = fit_dir / "oof_candidates.csv"
    cand_checked = []
    if oc.is_file():
        rows, header = read_csv(oc)
        if any(c not in header for c in ("model", "K", "case_id", "drex_rank", "code", "new_rank")):
            fail("oof_candidates.csv lacks expected columns")
        grp = collections.defaultdict(list)
        for r in rows:
            grp[(r["model"], as_int(r["K"], "K"), r["case_id"])].append(r)
        for key in picks:
            model, K = key
            for c, i in idx.items():
                rr = grp.get((model, K, c))
                if not rr:
                    fail(f"oof_candidates.csv: {model} K {K} lacks a mention")
                rr.sort(key=lambda r: int(r["drex_rank"]))
                if [int(r["drex_rank"]) for r in rr] != list(range(1, K + 1)) or \
                        [r["code"] for r in rr] != list(codes[i, :K]):
                    fail(f"oof_candidates.csv: {model} K {K}: candidates differ from Drex's top K")
                nrk = [int(r["new_rank"]) for r in rr]
                if sorted(nrk) != list(range(1, K + 1)):
                    fail(f"oof_candidates.csv: {model} K {K}: new ranks are not a permutation")
                if rr[nrk.index(1)]["code"] != picks[key][i]:
                    fail(f"oof_candidates.csv: {model} K {K}: new rank 1 differs from the saved pick")
                if 1 <= g_rank[i] <= K and nrk[g_rank[i] - 1] != new_rank[key][i]:
                    fail(f"oof_candidates.csv: {model} K {K}: the reference's new rank differs")
            cand_checked.append(f"{model} K{K}")
    return {"picks": picks, "new_rank": new_rank, "summary": json.loads(sm.read_text()), "dir": fit_dir,
            "oof_candidates_checked": sorted(cand_checked), "has_oof_candidates": oc.is_file()}


def load_phase1b(D, p1b_dir):
    p1b_dir = Path(p1b_dir)
    rm, sm = p1b_dir / "residual_mentions.csv", p1b_dir / "summary.json"
    for f in (rm, sm):
        if not f.is_file():
            fail(f"{f.name} not found in the Phase 1B folder")
    rows, header = read_csv(rm)
    need = ["case_id", "gold", "Drex_pick"] + [f"pref{p}_{s}" for p in (5, 20) for s in SOURCES]
    if any(c not in header for c in need):
        fail("residual_mentions.csv lacks expected columns")
    idx = {c: i for i, c in enumerate(D["ids"])}
    pref = {}
    for r in rows:
        if r["case_id"] not in idx or r["case_id"] in pref:
            fail("residual_mentions.csv: unknown or duplicate mention")
        pref[r["case_id"]] = r
    if len(pref) != D["n"]:
        fail(f"residual_mentions.csv covers {len(pref)} of {D['n']} mentions")
    return {"rows": pref, "summary": json.loads(sm.read_text()), "dir": p1b_dir}


# ----------------------------------------------------------------------------------------------------------------------
# preferences and complementarity
# ----------------------------------------------------------------------------------------------------------------------
def preferences(np, ranks, K):
    """{source: 0-based Drex position of the preferred pool candidate, -1 = abstention}; ties to the earlier Drex rank.
    Also the number of mentions whose best valid rank is shared by two pool candidates (duplicate valid ranks)."""
    pos, tied = {}, {}
    for s in SOURCES:
        r = ranks[s][:, :K]
        best = r.min(axis=1)
        arg = r.argmin(axis=1)                      # first occurrence = earliest Drex rank
        avail = best <= VALID_MAX[s]
        if s == "rrf" and not avail.all():
            fail("RRF has no valid rank inside a shortlist")
        pos[s] = np.where(avail, arg, -1)
        tied[s] = int((avail & ((r == best[:, None]).sum(axis=1) > 1)).sum())
    return pos, tied


def pref_codes(np, codes, pos):
    return {s: np.array([codes[i, j] if j >= 0 else "" for i, j in enumerate(p)], dtype=object) for s, p in pos.items()}


def cell_masks(drex, gold, pc):
    """The six disjoint outcomes (BW split in two) for one source's preferences pc ('' = abstention)."""
    right = drex == gold
    avail = pc != ""
    hit = avail & (pc == gold)
    same = avail & (pc == drex)
    return {"BC": right & hit, "OD": right & avail & ~hit, "OS": ~right & hit,
            "BW_same": ~right & avail & ~hit & same, "BW_diff": ~right & avail & ~hit & ~same,
            "NP_plus": right & ~avail, "NP_minus": ~right & ~avail}


def complement_row(cm, right, g_rank, K, mask):
    c = {k: int((v & mask).sum()) for k, v in cm.items()}
    n = int(mask.sum())
    if sum(c.values()) != n:
        fail("complementarity cells do not sum to n")
    dc = int((right & mask).sum())
    avail = n - c["NP_plus"] - c["NP_minus"]
    reach = int((mask & ~right & (g_rank >= 2) & (g_rank <= K)).sum())
    if c["OS"] > reach:
        fail("a source fixed an error whose reference is outside the pool")
    net = c["OS"] - c["OD"]
    agree = c["BC"] + c["BW_same"]
    return {"n": n, "drex_correct": dc, "drex_errors": n - dc, **c, "BW": c["BW_same"] + c["BW_diff"],
            "available": avail, "availability": ratio(avail, n),
            "accuracy_when_available": ratio(c["BC"] + c["OS"], avail),
            "drex_accuracy_same_mentions": ratio(c["BC"] + c["OD"], avail),
            "BC_fallback": c["BC"] + c["NP_plus"], "BW_same_fallback": c["BW_same"] + c["NP_minus"],
            "fallback_correct": c["BC"] + c["NP_plus"] + c["OS"],
            "fallback_accuracy": ratio(c["BC"] + c["NP_plus"] + c["OS"], n),
            "fixes": c["OS"], "breaks": c["OD"], "net": net, "fallback_gain_pp": ratio(100 * net, n),
            "agreements_when_available": agree, "agreement_rate_when_available": ratio(agree, avail),
            "fallback_agreement_rate": ratio(agree + c["NP_plus"] + c["NP_minus"], n),
            "disagreements": c["OD"] + c["OS"] + c["BW_diff"], "fixes_per_break": ratio(c["OS"], c["OD"]),
            "reachable_errors": reach, "os_per_drex_error": ratio(c["OS"], n - dc),
            "os_per_reachable_error": ratio(c["OS"], reach), "od_per_drex_correct": ratio(c["OD"], dc),
            "sparse": int(n < SPARSE_N)}


def band_of(x, lo, hi, last):
    return (x >= lo) & ((x <= hi) if last else (x < hi))


def conf_bands():
    out = []
    for j, (lo, hi) in enumerate(R.BANDS):
        last = j == len(R.BANDS) - 1
        out.append((f"[{lo:.2f},{min(hi, 1):.2f}{']' if last else ')'}", lo, min(hi, 1.0), last))
    return out


def margin_bins():
    return [(f"[{lo:.2f},{hi:.2f}{']' if j == len(MARGIN_BINS) - 1 else ')'}", lo, hi, j == len(MARGIN_BINS) - 1)
            for j, (lo, hi) in enumerate(MARGIN_BINS)]


def quantile_bins(np, x, qs):
    """Label-free bins from quantiles of x (default linear interpolation). Repeated edges are merged, so tied values
    always share a bin; a value equal to an inner edge goes to the upper bin; the last bin is closed."""
    edges = np.unique(np.quantile(x, qs))
    if len(edges) == 1:
        return np.zeros(len(x), dtype=int), [(float(edges[0]), float(edges[0]))], len(qs) - 1
    idx = np.searchsorted(edges[1:-1], x, side="right")
    return idx, [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])], (len(qs) - 1) - (len(edges) - 1)


# ----------------------------------------------------------------------------------------------------------------------
# agreement
# ----------------------------------------------------------------------------------------------------------------------
def classify_votes(votes, n_sources):
    """(pattern, category, consensus code or '') for the available votes of a source set. Abstentions are not votes;
    consensus needs a unique highest count of at least two votes; ties are never broken."""
    v = len(votes)
    a = n_sources - v
    tail = f" +{a} abstain" if a else ""
    if v == 0:
        return "0 votes" + tail, "no votes", ""
    cnt = collections.Counter(votes)
    counts = sorted(cnt.values(), reverse=True)
    pattern = "-".join(map(str, counts)) + tail
    if v == 1:
        return pattern, "single voter", ""
    top = counts[0]
    if top < 2:
        return pattern, "no agreement", ""
    if len(counts) > 1 and counts[1] == top:
        return pattern, "tie", ""
    code = next(c for c, k in cnt.items() if k == top)
    if top == v:
        return pattern, "unanimous", code
    if 2 * top > v:
        return pattern, "strict majority", code
    return pattern, "unique plurality", code


def legacy_agreement(pc, drex, gold):
    """Phase 1B's four-source agreement exactly as ihca_phase1b.py computed it (Counter.most_common, insertion order
    rrf, csv, fsn, syn), for comparison only. In a 2-2 split its 'majority' is RRF's code."""
    out = {}
    for i in range(len(gold)):
        votes = collections.Counter(c for c in (pc[s][i] for s in SOURCES) if c)
        top = votes.most_common(1)[0] if votes else (None, 0)
        lab = {4: "4 of 4 agree", 3: "3 of 4 agree", 2: "2 of 4 agree (best)"}.get(top[1], "no two agree")
        a = out.setdefault(lab, {"n": 0, "correct": 0, "errors": 0, "errors_majority_is_reference": 0,
                                 "majority_equals_pick": 0})
        right = drex[i] == gold[i]
        a["n"] += 1
        a["correct"] += int(right)
        a["majority_equals_pick"] += int(top[0] == drex[i])
        if not right:
            a["errors"] += 1
            a["errors_majority_is_reference"] += int(top[0] == gold[i])
    return out


LEGACY_FROM_TOP = {4: "4 of 4 agree", 3: "3 of 4 agree", 2: "2 of 4 agree (best)"}


def agreement_tables(np, pc, drex, gold, K):
    rows, per_mention = [], {}
    right = drex == gold
    n = len(gold)
    for set_name, srcs in SETS.items():
        cls = [classify_votes([pc[s][i] for s in srcs if pc[s][i]], len(srcs)) for i in range(n)]
        per_mention[set_name] = cls
        cons = np.array([c[2] for c in cls], dtype=object)
        defined = cons != ""
        cons_right = defined & (cons == gold)
        differs = defined & (cons != drex)
        fixes = ~right & cons_right
        breaks = right & defined & ~cons_right

        def agg(mask, cat, pat, voters):
            m = int(mask.sum())
            return {"K": K, "set": set_name, "sources": SET_LABEL[set_name], "category": cat, "pattern": pat,
                    "voters": voters, "n": m, "drex_correct": int((right & mask).sum()),
                    "drex_errors": int((~right & mask).sum()), "consensus_defined": int((defined & mask).sum()),
                    "consensus_correct": int((cons_right & mask).sum()),
                    "consensus_accuracy": ratio(int((cons_right & mask).sum()), int((defined & mask).sum())),
                    "drex_accuracy": ratio(int((right & mask).sum()), m),
                    "consensus_differs_from_drex": int((differs & mask).sum()), "fixes": int((fixes & mask).sum()),
                    "breaks": int((breaks & mask).sum()), "net": int((fixes & mask).sum()) - int((breaks & mask).sum()),
                    "sparse": int(m < SPARSE_N)}
        pats = sorted({(c[1], c[0]) for c in cls})
        pat_arr = np.array([c[0] for c in cls], dtype=object)
        cat_arr = np.array([c[1] for c in cls], dtype=object)
        for cat, pat in pats:
            voters = sum(int(x) for x in pat.split(" ")[0].split("-")) if cat != "no votes" else 0
            rows.append(agg(pat_arr == pat, cat, pat, voters))
        for cat in sorted(set(cat_arr)):
            rows.append(agg(cat_arr == cat, cat, "all", None))
        tot = agg(np.ones(n, bool), "all", "all", None)
        tot["coverage"] = ratio(int(defined.sum()), n)
        tot["policy_correct_consensus_else_drex"] = int((np.where(defined, cons_right, right)).sum())
        rows.append(tot)
    return rows, per_mention


def legacy_merge(per_mention_s4):
    """Group sizes of Phase 1B's labels rebuilt from the new four-source patterns (comparison only)."""
    out = collections.Counter()
    for pat, cat, _ in per_mention_s4:
        top = 0 if cat == "no votes" else int(pat.split(" ")[0].split("-")[0])
        out[LEGACY_FROM_TOP.get(top, "no two agree")] += 1
    return dict(out)


FSN_SYN_CONFIGS = ("agree with Drex", "agree against Drex", "disagree, only FSN matches Drex",
                   "disagree, only SYN matches Drex", "disagree, neither matches Drex", "FSN abstains", "SYN abstains",
                   "both abstain")


def fsn_syn_policy(np, pc, drex, gold, K):
    f, s = pc["fsn"], pc["syn"]
    right = drex == gold
    fa, sa = f != "", s != ""
    both = fa & sa
    agree = both & (f == s)
    conf = {"agree with Drex": agree & (f == drex), "agree against Drex": agree & (f != drex),
            "disagree, only FSN matches Drex": both & (f != s) & (f == drex),
            "disagree, only SYN matches Drex": both & (f != s) & (s == drex),
            "disagree, neither matches Drex": both & (f != s) & (f != drex) & (s != drex),
            "FSN abstains": ~fa & sa, "SYN abstains": fa & ~sa, "both abstain": ~fa & ~sa}
    total = sum(int(v.sum()) for v in conf.values())
    if total != len(gold):
        fail("FSN+SYN configurations do not partition the mentions")
    policy = np.where(agree, f, drex)
    p_right = policy == gold
    rows = []
    for name in FSN_SYN_CONFIGS:
        m = conf[name]
        rows.append({"K": K, "configuration": name, "n": int(m.sum()), "drex_correct": int((right & m).sum()),
                     "fsn_correct": int((m & fa & (f == gold)).sum()), "syn_correct": int((m & sa & (s == gold)).sum()),
                     "pair_code_correct": int((m & agree & (f == gold)).sum()),
                     "policy_correct": int((p_right & m).sum()), "fixes": int((m & ~right & p_right).sum()),
                     "breaks": int((m & right & ~p_right).sum()), "sparse": int(m.sum() < SPARSE_N)})
    fx, br = int((~right & p_right).sum()), int((right & ~p_right).sum())
    rows.append({"K": K, "configuration": "policy total (common code if both vote and agree, else Drex)",
                 "n": len(gold), "drex_correct": int(right.sum()), "policy_correct": int(p_right.sum()),
                 "fixes": fx, "breaks": br, "net": fx - br, "gain_pp": ratio(100 * (fx - br), len(gold))})
    return rows, p_right


# ----------------------------------------------------------------------------------------------------------------------
# reference location, oracles, K change
# ----------------------------------------------------------------------------------------------------------------------
def reference_location(np, pc, drex, gold, g_rank, K):
    right = drex == gold
    rows = []
    for set_name, srcs in SETS.items():
        pref_gold = {s: pc[s] == gold for s in srcs}
        voters = sum((pc[s] != "").astype(int) for s in srcs)
        n_pref = sum(pref_gold[s].astype(int) for s in srcs)
        for lab, lo, hi in REF_GROUPS:
            g = ~right & ((g_rank == 0) if lo == 0 else ((g_rank >= lo) & (g_rank <= hi)))
            in_pool = lo != 0 and hi <= K
            row = {"K": K, "set": set_name, "sources": SET_LABEL[set_name], "gold_rank_group": lab,
                   "drex_errors": int(g.sum()), "status": "in pool" if in_pool else "outside pool"}
            for s in SOURCES:
                row[f"{s}_prefers_gold"] = int((g & pref_gold[s]).sum()) if (in_pool and s in srcs) else None
            if in_pool:
                row.update({"any_prefers_gold": int((g & (n_pref >= 1)).sum()),
                            "at_least_two_prefer_gold": int((g & (n_pref >= 2)).sum()),
                            "all_named_prefer_gold": int((g & (n_pref == len(srcs))).sum()),
                            "all_available_prefer_gold": int((g & (voters >= 1) & (n_pref == voters)).sum()),
                            "reachable_no_source_prefers_gold": int((g & (n_pref == 0)).sum())})
                for v in range(len(srcs) + 1):
                    row[f"voters_{v}"] = int((g & (voters == v)).sum())
            rows.append(row)
    return rows


def oracle_specs():
    out = [("Drex", (), True)]
    out += [(f"Drex + {LABEL[s]}", (s,), True) for s in ("csv", "rrf", "fsn", "syn")]
    out += [("Drex + FSN or SYN", ("fsn", "syn"), True), ("Drex + any unfused (CSV/FSN/SYN)", UNFUSED, True),
            ("Drex + any of four", SOURCES, True)]
    out += [(f"{LABEL[s]} alone", (s,), False) for s in ("csv", "rrf", "fsn", "syn")]
    out += [("FSN or SYN alone", ("fsn", "syn"), False), ("any unfused alone", UNFUSED, False),
            ("any of four alone", SOURCES, False)]
    return out


def oracles(np, pc, drex, gold, g_rank, K):
    right = drex == gold
    n = len(gold)
    rows, hits = [], {}
    for name, srcs, with_drex in oracle_specs():
        hit = right.copy() if with_drex else np.zeros(n, bool)
        props = np.zeros(n, dtype=float)
        for i in range(n):
            s_ = {pc[s][i] for s in srcs if pc[s][i]}
            if with_drex:
                s_.add(drex[i])
            props[i] = len(s_)
        for s in srcs:
            hit = hit | (pc[s] == gold)
        hits[name] = hit
        rows.append({"K": K, "oracle": name, "kind": "first-choice", "correct": int(hit.sum()), "n": n,
                     "accuracy": ratio(int(hit.sum()), n), "change_vs_drex": int(hit.sum()) - int(right.sum()),
                     "change_vs_drex_pp": ratio(100 * (int(hit.sum()) - int(right.sum())), n),
                     "mean_distinct_proposals": rnd(props.mean(), 4)})
    cand = (g_rank >= 1) & (g_rank <= K)
    hits["candidate oracle"] = cand
    rows.append({"K": K, "oracle": f"candidate oracle (gold rank 1..{K})", "kind": "candidate",
                 "correct": int(cand.sum()), "n": n, "accuracy": ratio(int(cand.sum()), n),
                 "change_vs_drex": int(cand.sum()) - int(right.sum()),
                 "change_vs_drex_pp": ratio(100 * (int(cand.sum()) - int(right.sum())), n),
                 "mean_distinct_proposals": K})
    return rows, hits


def four_groups(np, pc, drex, gold, g_rank, K, srcs):
    right = drex == gold
    anyp = np.zeros(len(gold), bool)
    for s in srcs:
        anyp |= pc[s] == gold
    g1 = right
    g2 = ~right & anyp
    g3 = ~right & ~anyp & (g_rank >= 2) & (g_rank <= K)
    g4 = (g_rank == 0) | (g_rank > K)
    if (g1.astype(int) + g2 + g3 + g4 != 1).any():
        fail("the four oracle groups are not a partition")
    return [g1, g2, g3, g4]


GROUP_NAMES = ("1 Drex correct", "2 Drex wrong, a source prefers gold", "3 Drex wrong, gold in pool, no source prefers it",
               "4 gold outside the pool (incl. absent)")


def group_rows(np, groups, K, set_name, r1_pick, gold):
    rows = []
    for name, m in zip(GROUP_NAMES, groups):
        row = {"K": K, "set": set_name, "sources": SET_LABEL[set_name], "group": name, "n": int(m.sum())}
        if r1_pick is None:
            row.update({"r1_correct": None, "r1_fixes": None, "r1_breaks": None, "r1_status": "R1 not saved at this K"})
        else:
            r1r = r1_pick == gold
            row["r1_correct"] = int((m & r1r).sum())
            row["r1_fixes"] = int((m & r1r).sum()) if not name.startswith("1") else 0
            row["r1_breaks"] = int((m & ~r1r).sum()) if name.startswith("1") else 0
            row["r1_status"] = "saved out-of-fold picks"
            if name.startswith("4") and row["r1_correct"]:
                fail("R1 is right on a mention whose reference is outside its pool")
        rows.append(row)
    return rows


def check_k_invariants(pos1, pos2, K1, K2, gained, g_rank):
    """Properties of fixed source rankings when the pool grows from K1 to K2 (0-based Drex positions)."""
    if ((pos1 >= 0) & (pos2 < 0)).any():
        fail(f"K {K1}->{K2}: an available preference became an abstention")
    changed = pos1 != pos2
    if (changed & (pos2 < K1)).any():
        fail(f"K {K1}->{K2}: a changed preference is not at an added rank")
    if (gained & ~((g_rank > K1) & (g_rank <= K2))).any():
        fail(f"K {K1}->{K2}: a newly recoverable error has its reference outside the added ranks")


def state_of(pc, gold):
    return ["A" if not c else ("C" if c == g else "W") for c, g in zip(pc, gold)]


def five_numbers(np, x):
    if len(x) == 0:
        return {"n": 0, "min": None, "q1": None, "median": None, "q3": None, "max": None}
    q = np.percentile(x, [0, 25, 50, 75, 100])
    return {"n": int(len(x)), "min": rnd(q[0], 4), "q1": rnd(q[1], 4), "median": rnd(q[2], 4), "q3": rnd(q[3], 4),
            "max": rnd(q[4], 4)}


def k_change(np, D, P, K1, K2):
    gold, right, g_rank, ranks = D["gold"], D["drex_right"], D["g_rank"], D["ranks"]
    rows = []
    rec_sets = {}
    for s in SOURCES:
        p1, p2 = P[K1]["pos"][s], P[K2]["pos"][s]
        c1, c2 = P[K1]["code"][s], P[K2]["code"][s]
        rec1, rec2 = ~right & (c1 == gold), ~right & (c2 == gold)
        gained, lost = ~rec1 & rec2, rec1 & ~rec2
        check_k_invariants(p1, p2, K1, K2, gained, g_rank)
        rec_sets[s] = (rec1, rec2)
        st1, st2 = state_of(c1, gold), state_of(c2, gold)
        changed = p1 != p2
        trans = collections.Counter()
        for i in range(len(gold)):
            key = f"{st1[i]}->{st2[i]}"
            if key == "W->W":
                key += " same" if c1[i] == c2[i] else " different"
            trans[key] += 1
        new_ranks = (p2[changed] + 1)
        src_ranks = ranks[s][np.arange(len(gold))[changed], p2[changed]] if changed.any() else np.array([])
        row = {"K_from": K1, "K_to": K2, "source": LABEL[s], "n": len(gold), "changed": int(changed.sum()),
               "unchanged": int((~changed).sum()),
               **{f"trans_{k}": int(trans.get(k, 0))
                  for k in ("C->C", "C->W", "W->C", "W->W same", "W->W different", "A->A", "A->C", "A->W")},
               "new_pref_drex_rank_6_10": int(((new_ranks >= 6) & (new_ranks <= 10)).sum()),
               "new_pref_drex_rank_11_20": int(((new_ranks >= 11) & (new_ranks <= 20)).sum()),
               **{f"new_pref_source_rank_{k}": v for k, v in five_numbers(np, src_ranks).items() if k != "n"},
               "recoverable_from": int(rec1.sum()), "recoverable_to": int(rec2.sum()), "gained": int(gained.sum()),
               "retained": int((rec1 & rec2).sum()), "lost": int(lost.sum()),
               "never_recovered": int((~right & ~rec1 & ~rec2).sum())}
        for bad in ("C->A", "W->A"):
            if trans.get(bad):
                fail(f"K {K1}->{K2}: {s} has an available preference turning into an abstention")
        if row["recoverable_to"] - row["recoverable_from"] != row["gained"] - row["lost"]:
            fail("recoverable counts do not reconcile")
        rows.append(row)
    for set_name, srcs in SETS.items():
        r1 = np.zeros(len(gold), bool)
        r2 = np.zeros(len(gold), bool)
        for s in srcs:
            r1 |= rec_sets[s][0]
            r2 |= rec_sets[s][1]
        gained, lost = ~r1 & r2, r1 & ~r2
        if (gained & ~((g_rank > K1) & (g_rank <= K2))).any():
            fail("a newly recoverable error (union) has its reference outside the added ranks")
        rows.append({"K_from": K1, "K_to": K2, "source": f"union {SET_LABEL[set_name]}", "n": len(gold),
                     "recoverable_from": int(r1.sum()), "recoverable_to": int(r2.sum()), "gained": int(gained.sum()),
                     "retained": int((r1 & r2).sum()), "lost": int(lost.sum()),
                     "never_recovered": int((~right & ~r1 & ~r2).sum())})
    return rows


# ----------------------------------------------------------------------------------------------------------------------
# graded support (I) and controls
# ----------------------------------------------------------------------------------------------------------------------
def delta_stats(np, d):
    if len(d) == 0:
        return {"n": 0, "mean": None, "median": None, "q1": None, "q3": None, "iqr": None, "share_positive": None,
                "share_negative": None, "share_zero": None}
    q1, med, q3 = np.percentile(d, [25, 50, 75])
    return {"n": int(len(d)), "mean": rnd(d.mean()), "median": rnd(med), "q1": rnd(q1), "q3": rnd(q3),
            "iqr": rnd(q3 - q1), "share_positive": rnd((d > 0).mean()), "share_negative": rnd((d < 0).mean()),
            "share_zero": rnd((d == 0).mean())}


def graded_support(np, D, P, K, subsets):
    """For Drex errors with gold at ranks 2..K: each source's rank for gold vs for Drex's wrong first pick."""
    gold, right, g_rank, ranks = D["gold"], D["drex_right"], D["g_rank"], D["ranks"]
    elig_all = ~right & (g_rank >= 2) & (g_rank <= K)
    gi = np.where(elig_all, g_rank - 1, 0)
    rows, count_rows = [], []
    for sub_name, sub in subsets:
        elig = elig_all & sub
        idx = np.nonzero(elig)[0]
        fav = {}
        present_any = {}
        for s in SOURCES:
            rg = ranks[s][idx, gi[idx]]
            rp = ranks[s][idx, 0]
            pg, pp = rg <= VALID_MAX[s], rp <= VALID_MAX[s]
            both, only_g, only_p, neither = pg & pp, pg & ~pp, ~pg & pp, ~pg & ~pp
            first = P[K]["code"][s][idx] == gold[idx]
            above, below, tie = rg < rp, rg > rp, (rg == rp) & both
            delta = 1 / np.sqrt(rg) - 1 / np.sqrt(rp)
            fav[s] = delta > 0
            present_any[s] = pg | pp
            base = {"K": K, "subset": sub_name, "source": LABEL[s], "eligible": int(len(idx)),
                    "both_present": int(both.sum()), "only_gold_present": int(only_g.sum()),
                    "only_drex_pick_present": int(only_p.sum()), "both_missing": int(neither.sum())}
            for conv, m in (("both present", both), ("rank-501 convention (both-missing kept apart)", ~neither)):
                rows.append({**base, "convention": conv, "compared": int(m.sum()),
                             "gold_first_in_pool": int((m & first).sum()), "gold_above_drex_pick": int((m & above).sum()),
                             "gold_above_pick_below_another": int((m & above & ~first).sum()),
                             "gold_below_drex_pick": int((m & below).sum()), "genuine_ties": int((m & tie).sum()),
                             **{f"delta_{k}": v for k, v in delta_stats(np, delta[m]).items()}})
        if len(idx):
            k_fav = sum(fav[s].astype(int) for s in UNFUSED)
            k_avail = sum(present_any[s].astype(int) for s in UNFUSED)
            for a in range(4):
                for k in range(a + 1):
                    count_rows.append({"K": K, "subset": sub_name, "unfused_sources_available": a,
                                       "unfused_sources_favouring_gold": k,
                                       "n": int(((k_fav == k) & (k_avail == a)).sum())})
            count_rows.append({"K": K, "subset": sub_name, "unfused_sources_available": "RRF",
                               "unfused_sources_favouring_gold": "RRF favours gold", "n": int(fav["rrf"].sum()),
                               "of": int(len(idx))})
    return rows, count_rows


def controls(np, D, P, K):
    gold, right, g_rank = D["gold"], D["drex_right"], D["g_rank"]
    drex = D["codes"][:, 0]
    reach = ~right & (g_rank >= 2) & (g_rank <= K)
    rows = [{"K": K, "source": "(none)", "control": "always Drex rank 2 (positional)",
             "observed_fixes": None, "observed_breaks": None, "expected_fixes": int((~right & (g_rank == 2)).sum()),
             "expected_breaks": int(right.sum())}]
    for s in SOURCES:
        pc = P[K]["code"][s]
        vote = pc != ""
        disagree = vote & (pc != drex)
        os_ = int((~right & (pc == gold)).sum())
        od = int((right & vote & (pc != gold)).sum())
        uf = int((reach & vote).sum()) / K
        ub = int((right & vote).sum()) * (K - 1) / K
        mf = int((reach & disagree).sum()) / (K - 1)
        mb = int((right & disagree).sum())
        rows.append({"K": K, "source": LABEL[s], "control": "uniform random within K when the source votes",
                     "observed_fixes": os_, "observed_breaks": od, "expected_fixes": rnd(uf, 4),
                     "expected_breaks": rnd(ub, 4), "fixes_obs_over_exp": rnd(ratio(os_, uf), 4),
                     "breaks_obs_over_exp": rnd(ratio(od, ub), 4)})
        rows.append({"K": K, "source": LABEL[s], "control": "disagreement-matched random (K-1 alternatives)",
                     "observed_fixes": os_, "observed_breaks": od, "expected_fixes": rnd(mf, 4),
                     "expected_breaks": mb, "fixes_obs_over_exp": rnd(ratio(os_, mf), 4),
                     "breaks_obs_over_exp": rnd(ratio(od, mb), 4)})
    return rows


class Boot:
    """Paired note bootstrap as in Phase 1/1B: multinomial note counts (seed R.SEED, R.BOOT draws), ratio of sums."""

    def __init__(self, np, group, draws=None, seed=None):
        self.np = np
        u, self.gid = np.unique(np.array(group), return_inverse=True)
        self.sizes = np.bincount(self.gid)
        self.n = int(self.sizes.sum())
        rng = np.random.default_rng(R.SEED if seed is None else seed)
        self.draws = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=R.BOOT if draws is None else draws)
        self.denom = self.draws @ self.sizes

    def stats(self, delta):
        np = self.np
        delta = np.asarray(delta, dtype=float)
        net_g = np.bincount(self.gid, weights=delta, minlength=len(self.sizes))
        d = 100 * (self.draws @ net_g) / self.denom
        best = int(np.argmax(net_g))
        lo, hi = np.percentile(d, [2.5, 97.5])
        net = float(net_g.sum())
        return {"n": self.n, "net": int(round(net)), "point_pp": rnd(100 * net / self.n, 4), "ci_low_pp": rnd(lo, 4),
                "ci_high_pp": rnd(hi, 4), "net_without_best_note": int(round(net - net_g[best])),
                "pp_without_best_note": rnd(ratio(100 * (net - net_g[best]), self.n - int(self.sizes[best])), 4),
                "notes_positive": int((net_g > 0).sum()), "notes_negative": int((net_g < 0).sum())}


# ----------------------------------------------------------------------------------------------------------------------
# ranking metrics (H)
# ----------------------------------------------------------------------------------------------------------------------
def hit_row(np, name, K, nr, right_drex, pick_right):
    n = len(nr)
    row = {"method": name, "K": K, "n": n}
    for k in HIT_KS:
        h = int(((nr >= 1) & (nr <= k)).sum())
        row[f"hit@{k}"] = h
        row[f"hit@{k}_pct"] = rnd(100 * h / n, 2)
    row["mrr"] = float(np.where(nr > 0, 1 / np.maximum(nr, 1), 0).mean())
    row["correct"] = row["hit@1"]
    if pick_right is not None:
        row["fixes"] = int((~right_drex & pick_right).sum())
        row["breaks"] = int((right_drex & ~pick_right).sum())
    return row


def ranking_metrics(np, D, F, ks):
    """Rows for Drex (the single baseline) and R1-R3; R0 rows are returned apart: R0 is Drex's own order, so it is
    checked against Drex (internal parity) and against the saved summary, but not shown as a second baseline."""
    gold, g_rank, right = D["gold"], D["g_rank"], D["drex_right"]
    rows = [hit_row(np, "Drex", None, g_rank, right, None)]
    drex_row = rows[0]
    r0_rows, gaps = [], []
    for K in ks:
        for m in MODELS:
            key = (m, K)
            if key not in F["picks"]:
                gaps.append(f"{m} K{K}: no saved out-of-fold picks (not refitted)")
                continue
            row = hit_row(np, m, K, F["new_rank"][key], right, F["picks"][key] == gold)
            for k in HIT_KS:
                if k >= K and row[f"hit@{k}"] != drex_row[f"hit@{k}"]:
                    fail(f"{m} K{K}: hit@{k} differs from Drex although k >= K")
            (r0_rows if m == "R0" else rows).append(row)
    return rows, r0_rows, gaps


def internal_parity(np, D, groups_rows, H_rows, R0_rows, I_rows, ks, par):
    """Identities that must hold inside this run (no historical value involved)."""
    kind = "internal"
    n, drex_ok = D["n"], int(D["drex_right"].sum())
    hr = {(r["method"], r["K"]): r for r in H_rows}
    drex = hr[("Drex", None)]
    for r in R0_rows:
        K = r["K"]
        for k in HIT_KS:
            par.add(kind, f"R0 K{K} hit@{k} equals Drex", drex[f"hit@{k}"], r[f"hit@{k}"])
        par.add(kind, f"R0 K{K} MRR equals Drex", drex["mrr"], r["mrr"], tol=FLOAT_TOL)
        par.add(kind, f"R0 K{K} fixes", 0, r["fixes"])
        par.add(kind, f"R0 K{K} breaks", 0, r["breaks"])
    for K in ks:
        for set_name in SETS:
            g = [r for r in groups_rows if r["K"] == K and r["set"] == set_name]
            lab = f"K{K} {SET_LABEL[set_name]}"
            par.add(kind, f"{lab}: four groups sum to the mentions", n, sum(r["n"] for r in g))
            par.add(kind, f"{lab}: group 1 equals Drex correct", drex_ok, g[0]["n"])
            r1 = hr.get(("R1", K))
            if r1 is None or g[0]["r1_correct"] is None:
                par.skipped(kind, f"{lab}: R1 group relations", "R1 not saved at this K")
                continue
            par.add(kind, f"{lab}: R1 fixes in groups 2 + 3 equal R1 fixes", r1["fixes"], g[1]["r1_fixes"] + g[2]["r1_fixes"])
            par.add(kind, f"{lab}: R1 breaks in group 1 equal R1 breaks", r1["breaks"], g[0]["r1_breaks"])
            par.add(kind, f"{lab}: R1 fixes in group 4", 0, g[3]["r1_fixes"])
            par.add(kind, f"{lab}: Drex correct + R1 fixes - R1 breaks = R1 correct", r1["correct"],
                    drex_ok + g[1]["r1_fixes"] + g[2]["r1_fixes"] - g[0]["r1_breaks"])
            gname = f"group 3 ({'four sources' if set_name == 'S4' else 'three unfused'})"
            I_g3 = [r for r in I_rows if r["K"] == K and r["subset"] == gname]
            par.add(kind, f"{lab}: Analysis I group 3 size equals F group 3", g[2]["n"],
                    I_g3[0]["eligible"] if I_g3 else None)
            named = SOURCES if set_name == "S4" else UNFUSED
            par.add(kind, f"{lab}: Analysis I group 3, named sources with gold first in pool", 0,
                    sum(r["gold_first_in_pool"] for r in I_g3 if r["source"] in {LABEL[s] for s in named}))
            sp = [r for r in I_rows if r["K"] == K and r["subset"].startswith(gname + ",")]
            if sp:
                par.add(kind, f"{lab}: Analysis I group 3 R1 corrected + left wrong = group 3",
                        g[2]["n"], sum(r["eligible"] for r in sp if r["source"] == "RRF" and r["convention"] == "both present"))
                par.add(kind, f"{lab}: Analysis I group 3 R1 corrected equals F group 3 R1 fixes", g[2]["r1_fixes"],
                        next(r["eligible"] for r in sp if r["subset"].endswith("R1 corrected") and r["source"] == "RRF"
                             and r["convention"] == "both present"))


# ----------------------------------------------------------------------------------------------------------------------
# parity
# ----------------------------------------------------------------------------------------------------------------------
class Parity:
    def __init__(self):
        self.items = []

    def add(self, kind, check, expected, actual, tol=None):
        if tol is None:
            ok = expected == actual
        else:
            ok = expected is not None and actual is not None and abs(float(expected) - float(actual)) <= tol
        self.items.append({"kind": kind, "check": check, "expected": expected, "actual": actual, "ok": bool(ok)})

    def skipped(self, kind, check, why):
        self.items.append({"kind": kind, "check": check, "expected": None, "actual": None, "ok": None, "note": why})

    @property
    def failures(self):
        return [x for x in self.items if x["ok"] is False]


def saved_parity(np, D, P, A, F, B1, ks, legacy, merged, oracle_rows, H_rows, par):
    meta = D["meta"]
    base = meta.get("baseline") or {}
    if base:
        par.add("export_meta", "mentions", base.get("mentions"), D["n"])
        par.add("export_meta", "notes", base.get("notes"), len(set(D["group"])))
        par.add("export_meta", "Drex top1", base.get("top1"), int(D["drex_right"].sum()))
        for k, v in (base.get("in_top") or {}).items():
            par.add("export_meta", f"reference in Drex top {k}", v, int(((D["g_rank"] >= 1) & (D["g_rank"] <= int(k))).sum()))
    else:
        par.skipped("export_meta", "baseline", "export_meta.json has no baseline")
    # Phase 1B per-mention preferences at K = 5 and 20
    for K in (5, 20):
        if K not in ks:
            par.skipped("phase1b", f"preferences K{K}", "K not requested")
            continue
        for s in SOURCES:
            diff = 0
            for i, c in enumerate(D["ids"]):
                diff += int((B1["rows"][c][f"pref{K}_{s}"] or "") != P[K]["code"][s][i])
            par.add("phase1b", f"per-mention {LABEL[s]} preference K{K}: mismatches", 0, diff)
    diff = sum(int(B1["rows"][c]["gold"] != D["gold"][i] or B1["rows"][c]["Drex_pick"] != D["codes"][i, 0])
               for i, c in enumerate(D["ids"]))
    par.add("phase1b", "per-mention reference and Drex pick: mismatches", 0, diff)
    # Phase 1 fallback diagnostics at K = 5
    sup = ((F["summary"].get("diagnostics_K5") or {}).get("source_support")) or {}
    if 5 in ks and sup:
        for s in SOURCES:
            b = (sup.get(f"{s}_rank") or {}).get("best_in_five") or {}
            row = A[(5, s)]
            par.add("phase1", f"{LABEL[s]} K5 fallback correct", b.get("new_correct"), row["fallback_correct"])
            par.add("phase1", f"{LABEL[s]} K5 fixes", b.get("fixes"), row["OS"])
            par.add("phase1", f"{LABEL[s]} K5 breaks", b.get("breaks"), row["OD"])
    else:
        par.skipped("phase1", "K5 source support", "K 5 not requested or no diagnostics_K5 in the fit summary")
    res = ((B1["summary"].get("residual") or {}).get("Drex")) or {}
    for K in (5, 20):
        if K not in ks:
            continue
        saved = res.get(f"errors_where_source_prefers_reference_top{K}")
        if saved is None:
            par.skipped("phase1b", f"errors where a source prefers the reference K{K}", "not in the Phase 1B summary")
        else:
            for s in SOURCES:
                par.add("phase1b", f"{LABEL[s]} prefers reference on Drex errors K{K}", saved.get(s), A[(K, s)]["OS"])
            par.add("phase1b", f"any of four prefers reference K{K}", saved.get("any source"), merged["any"][K])
            par.add("phase1b", f"all four prefer reference K{K}", saved.get("all four"), merged["all"][K])
        sa = res.get(f"source_agreement_top{K}")
        if sa is None:
            par.skipped("phase1b", f"agreement K{K}", "not in the Phase 1B summary")
        else:
            for lab in sorted(set(sa) | set(legacy[K])):
                par.add("phase1b", f"legacy agreement K{K} '{lab}' (exact legacy rule)", sa.get(lab), legacy[K].get(lab))
                par.add("phase1b", f"legacy agreement K{K} '{lab}' size from new patterns", (sa.get(lab) or {}).get("n"),
                        merged["sizes"][K].get(lab))
    orc = ((B1["summary"].get("oracle") or {}).get("Drex")) or {}
    for K in ks:
        o = orc.get(str(K))
        if not o:
            par.skipped("phase1b", f"oracle K{K}", "pool not in the Phase 1B summary")
            continue
        got = {r["oracle"]: r["correct"] for r in oracle_rows[K]}
        par.add("phase1b", f"reference in pool K{K}", o.get("reference_in_pool"), got[f"candidate oracle (gold rank 1..{K})"])
        par.add("phase1b", f"Drex or any of four K{K}", o.get("perfect_choice_among_source_preferences_and_model_pick"),
                got["Drex + any of four"])
        par.add("phase1b", f"any of four alone (in-pool mentions) K{K}", o.get("perfect_choice_among_source_preferences"),
                got["any of four alone"])
    results = F["summary"].get("results") or {}
    for row in H_rows:
        if row["method"] == "Drex":
            continue
        key = f"{row['method']}_K{row['K']}"
        s = results.get(key)
        if s is None:
            par.skipped("phase1", f"{key} summary", "not in the fit summary")
            continue
        for k in HIT_KS:
            par.add("phase1", f"{key} hit@{k}", s.get(f"hit@{k}"), row[f"hit@{k}"])
        par.add("phase1", f"{key} correct", s.get("correct"), row["correct"])
        par.add("phase1", f"{key} MRR", s.get("mrr"), row["mrr"], tol=FLOAT_TOL)
        tr = s.get("transitions") or {}
        par.add("phase1", f"{key} fixes", tr.get("fixed"), row["fixes"])
        par.add("phase1", f"{key} breaks", tr.get("broken"), row["breaks"])


def historical_parity(D, A, merged, oracle_rows, groups_rows, H_rows, own_rows, ks, par):
    h = HISTORICAL_IHCA
    kind = "historical IH-CA"
    par.add(kind, "mentions", h["mentions"], D["n"])
    par.add(kind, "notes", h["notes"], len(set(D["group"])))
    par.add(kind, "candidate rows", h["candidate_rows"], D["candidate_rows"])
    par.add(kind, "Drex correct", h["drex_correct"], int(D["drex_right"].sum()))
    par.add(kind, "Drex errors", h["drex_errors"], int((~D["drex_right"]).sum()))
    for k, v in h["drex_cumulative_hits"].items():
        par.add(kind, f"Drex cumulative hits @{k}", v, int(((D["g_rank"] >= 1) & (D["g_rank"] <= k)).sum()))
    if 5 in ks:
        for s, v in h["fallback_correct_K5"].items():
            par.add(kind, f"{LABEL[s]} K5 fallback correct", v, A[(5, s)]["fallback_correct"])
        r = A[(5, "syn")]
        got = {"BC": r["BC_fallback"], "OD": r["OD"], "OS": r["OS"], "BW": r["BW"] + r["NP_minus"]}
        for c, v in h["syn_fallback_cells_K5"].items():
            par.add(kind, f"SYN K5 fallback {c}", v, got[c])
    for K, d in h["source_fixes"].items():
        if K in ks:
            for s, v in d.items():
                par.add(kind, f"{LABEL[s]} fixes K{K}", v, A[(K, s)]["OS"])
            par.add(kind, f"any of four fixes K{K}", h["any_of_four_fixes"][K], merged["any"][K])
            par.add(kind, f"all four fixes K{K}", h["all_four_fixes"][K], merged["all"][K])
    for K, v in h["drex_or_any_of_four"].items():
        if K in ks:
            par.add(kind, f"Drex or any of four K{K}", v,
                    next(r["correct"] for r in oracle_rows[K] if r["oracle"] == "Drex + any of four"))
    hr = {(r["method"], r["K"]): r for r in H_rows}
    par.add(kind, "Drex MRR (4 dp)", h["drex_mrr_4dp"], round(hr[("Drex", None)]["mrr"], 4))
    for K, exp_groups in h["four_groups_S4"].items():
        if K not in ks:
            continue
        g = [r for r in groups_rows if r["K"] == K and r["set"] == "S4"]
        par.add(kind, f"four groups RRF+CSV+FSN+SYN K{K}", exp_groups, [r["n"] for r in g])
        hist = h["R1"].get(K)
        r = hr.get(("R1", K))
        if hist is None or r is None:
            par.skipped(kind, f"R1 K{K}", "R1 not saved at this K")
            continue
        for k, v in hist.items():
            if k == "mrr_4dp":
                par.add(kind, f"R1 K{K} MRR (4 dp)", v, round(r["mrr"], 4))
            else:
                par.add(kind, f"R1 K{K} {k}", v, r[k])
        par.add(kind, f"R1 K{K} fixes in groups 2 + 3", hist["fixes"], g[1]["r1_fixes"] + g[2]["r1_fixes"])
        par.add(kind, f"R1 K{K} breaks in group 1", hist["breaks"], g[0]["r1_breaks"])
        par.add(kind, f"R1 K{K} fixes in group 4", 0, g[3]["r1_fixes"])
        par.add(kind, f"R1 K{K}: {h['drex_correct']} + {hist['fixes']} - {hist['breaks']} = {hist['correct']}",
                hist["correct"], h["drex_correct"] + hist["fixes"] - hist["breaks"])
    r = hr.get(("R3", 5))
    if r:
        for k in ("correct", "fixes", "breaks"):
            par.add(kind, f"R3 K5 {k}", h["R3_K5"][k], r[k])
    for row in own_rows:
        s = next(k for k, v in LABEL.items() if v == row["source"])
        par.add(kind, f"{row['source']} unrestricted own top-1: Phase 1B reconstruction vs derived historical count",
                h["unrestricted_own_top1_derived"][s], row["phase1b_reconstructed_correct"])


# ----------------------------------------------------------------------------------------------------------------------
# optional original-file checks (off by default; not run in the synthetic step)
# ----------------------------------------------------------------------------------------------------------------------
def load_original_lists(D):
    """{case_id: {'rrf': fused list as shown, 'csv'/'fsn'/'syn': raw lists}} from the original files named in
    export_meta.json, after sha256 checks. Read-only. Mirrors ihca_phase1b.load."""
    from ihca_audit import load_run, sha  # lazy: reads original files
    meta = D["meta"]
    W = load_run(meta["win_run"], meta["source"], meta["order"], meta["dm"])
    if sha(W["run"] / "requests.jsonl") != meta["win_requests_sha256"] or \
            sha(W["run"] / f"predictions_{meta['dm']}.jsonl") != meta["win_predictions_sha256"]:
        fail("the window run changed since the Phase 1 export")
    src = W["build"].get("src")
    if not src or not Path(src).is_file() or sha(src) != meta["src_sha256"]:
        fail("the entity file changed or is missing since the Phase 1 export")
    data = {str(d["entity_id"]): d for d in json.load(open(src, encoding="utf8"))}
    out = {}
    for c in D["ids"]:
        r, _ = W["by_entity"].get(c, (None, None))
        if r is None or c not in data:
            fail("a mention of the export is missing from the original files")
        out[c] = {"rrf": list(r["codes"]), **{s: list(data[c]["rankings"].get(RAW_LIST[s]) or []) for s in UNFUSED}}
    return out


def norm_code(c):
    return (c or "").upper().replace(".", "").strip()


def original_list_checks(np, D, lists, ks):
    """Counts only. Historical exact matching and last-occurrence duplicate handling are kept for the rank parity."""
    gold, codes, g_rank, right = D["gold"], D["codes"], D["g_rank"], D["drex_right"]
    rows = []
    for s in SOURCES:
        dup_m = dup_e = norm_only = rank_mismatch = own_right = own_in_top20 = 0
        own_in_topk = {K: 0 for K in ks}
        for i, c in enumerate(D["ids"]):
            lst = lists[c][s]
            cnt = collections.Counter(lst)
            extra = sum(v - 1 for v in cnt.values() if v > 1)
            dup_m += int(extra > 0)
            dup_e += extra
            pos_exact = {x: j for j, x in enumerate(lst, 1)}             # last occurrence wins, as the export
            pos_norm = {norm_code(x) for x in lst}
            for j, code in enumerate(codes[i]):
                if code not in pos_exact and norm_code(code) in pos_norm:
                    norm_only += 1
                exp_rank = pos_exact.get(code, MISSING)
                exp_rank = exp_rank if exp_rank <= VALID_MAX[s] else (MISSING if s != "rrf" else exp_rank)
                if exp_rank != D["ranks"][s][i, j]:
                    rank_mismatch += 1
            if lst:
                own_right += int(lst[0] == gold[i])
                top = list(codes[i])
                own_in_top20 += int(lst[0] in top)
                for K in ks:
                    own_in_topk[K] += int(lst[0] in top[:K])
        rows.append({"source": LABEL[s], "mentions_with_duplicate_codes": dup_m, "duplicate_entries": dup_e,
                     "candidate_codes_matching_only_after_normalisation": norm_only,
                     "candidate_rank_mismatches_vs_export": rank_mismatch,
                     "unrestricted_own_top1_correct": own_right,
                     "unrestricted_own_top1_accuracy": ratio(own_right, D["n"]),
                     "own_top1_inside_drex_top20": own_in_top20,
                     **{f"own_top1_inside_drex_top{K}": v for K, v in own_in_topk.items()}})
    beyond = []
    far = ~right & ((g_rank == 0) | (g_rank > D["kmax"]))
    for s in SOURCES:
        bins = collections.Counter()
        for i in np.nonzero(far)[0]:
            lst = lists[D["ids"][i]][s]
            pos = {x: j for j, x in enumerate(lst, 1)}.get(gold[i])
            if pos is None:
                bins["absent"] += 1
            else:
                bins["1-10" if pos <= 10 else "11-50" if pos <= 50 else "51-100" if pos <= 100 else "101-500"] += 1
        beyond.append({"source": LABEL[s], "drex_errors_gold_outside_top20": int(far.sum()),
                       **{f"gold_source_rank_{k}": bins.get(k, 0) for k in ("1-10", "11-50", "51-100", "101-500", "absent")}})
    if sum(r["candidate_rank_mismatches_vs_export"] for r in rows):
        fail("original lists give candidate ranks that differ from candidates.csv")
    return rows, beyond


# ----------------------------------------------------------------------------------------------------------------------
# provenance and writing
# ----------------------------------------------------------------------------------------------------------------------
def git_info():
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = run("status", "--porcelain")
    return {"commit": run("rev-parse", "HEAD"), "working_tree_clean": status == "" if status is not None else None,
            "modified_or_untracked": None if status is None else [ln[3:] for ln in status.splitlines()][:50]}


def fmt(v):
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, float):
        return f"{v:.6g}" if abs(v) < 1e6 else repr(v)
    return v


def write_csv(path, rows):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([fmt(r.get(c)) for c in cols])


def md_table(rows, cols, head=None):
    head = head or cols
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(fmt(r.get(c))) for c in cols) + " |")
    return "\n".join(out)


def jsonable(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


# ----------------------------------------------------------------------------------------------------------------------
# main computation
# ----------------------------------------------------------------------------------------------------------------------
def find_one(exp, prefix):
    found = sorted(p for p in exp.glob(f"{prefix}_*") if p.is_dir())
    if len(found) != 1:
        fail(f"{len(found)} {prefix}_* folders in the export folder; give the folder explicitly")
    return found[0]


def reconstruct_own_top1(B1, sizes, s):
    """Phase 1B stored each source's own top-1 accuracy per outer fold as a full-precision fraction; fraction x fold
    size gives the count. Returns (count or None, exact): exact when every fold product is an integer within 1e-6."""
    per_fold = (((B1["summary"].get("fold0") or {}).get("per_fold")) or {})
    if not sizes or not all(str(f) in per_fold for f in range(len(sizes))):
        return None, None
    vals = [(per_fold[str(f)].get("source_own_top1_accuracy") or {}).get(s) for f in range(len(sizes))]
    if any(v is None for v in vals):
        return None, None
    prods = [float(v) * n_ for v, n_ in zip(vals, sizes)]
    exact = all(abs(p - round(p)) < 1e-6 for p in prods)
    return int(sum(round(p) for p in prods)), exact


def own_top1_rows(np, D, B1, A, ks):
    """Each source's own first choice. Three kinds of value, kept apart: measured from the export (only inside Drex's
    top 20), reconstructed from the Phase 1B summary (derived), and measured from the original files (--original-checks,
    filled in later by compute)."""
    gold, codes = D["gold"], D["codes"]
    sizes = list(D["folds"].get("mentions_per_outer_fold") or [])
    own = []
    for s in SOURCES:
        is1 = D["ranks"][s] == 1
        in_exp = is1.any(axis=1)
        own_code = np.array([codes[i, int(np.argmax(is1[i]))] if in_exp[i] else "" for i in range(D["n"])], dtype=object)
        rec, exact = reconstruct_own_top1(B1, sizes, s)
        status = ("derived: Phase 1B per-fold fraction x fold size; pending direct verification (--original-checks)"
                  if rec is not None else "unavailable: no per-fold own top-1 in the Phase 1B summary")
        row = {"source": LABEL[s], "own_top1_inside_drex_top20": int(in_exp.sum()),
               "own_top1_inside_top20_and_correct": int((in_exp & (own_code == gold)).sum()),
               "phase1b_reconstructed_correct": rec, "phase1b_reconstruction_exact": exact,
               "phase1b_reconstructed_accuracy": None if rec is None else rnd(rec / D["n"], 4),
               "phase1b_reconstruction_status": status,
               "unrestricted_own_top1_correct_measured": None,
               "unrestricted_status": "not measured: the export holds only Drex's top 20; needs --original-checks"}
        for K in ks:
            row[f"shortlist_fallback_accuracy_K{K}"] = rnd(A[(K, s)]["fallback_accuracy"], 4)
            row[f"shortlist_accuracy_when_available_K{K}"] = rnd(A[(K, s)]["accuracy_when_available"], 4)
        own.append(row)
    return own


def compute(np, args):
    exp = Path(args.export_dir)
    D = load_export(np, exp)
    ks = sorted({int(k) for k in str(args.ks).split(",") if k.strip()})
    if not ks or any(k < 2 or k > D["kmax"] for k in ks):
        fail(f"--ks must be within 2..{D['kmax']}")
    fit_dir = Path(args.fit_dir) if args.fit_dir else find_one(exp, "fit")
    p1b_dir = Path(args.phase1b_dir) if args.phase1b_dir else find_one(exp, "phase1b")
    F = load_fit(np, D, fit_dir)
    B1 = load_phase1b(D, p1b_dir)
    gold, g_rank, codes = D["gold"], D["g_rank"], D["codes"]
    drex = codes[:, 0]
    right = drex == gold
    D["drex_right"] = right
    margin = D["p"][:, 0] - D["p"][:, 1]
    P, tied = {}, {}
    for K in sorted(set(ks) | {k for pair in K_PAIRS for k in pair if k <= D["kmax"]}):
        pos, tie = preferences(np, D["ranks"], K)
        P[K] = {"pos": pos, "code": pref_codes(np, codes, pos)}
        tied[K] = tie
    out = {"ks": ks, "tables": {}, "D": D, "F": F, "B1": B1, "fit_dir": fit_dir, "p1b_dir": p1b_dir}
    T = out["tables"]
    # A, B, C
    A, rowsA, rowsB, rowsC, rowsCq, rowsCx = {}, [], [], [], [], []
    cb, mb = conf_bands(), margin_bins()
    qi, qedges, qmerged = quantile_bins(np, margin, [0, .2, .4, .6, .8, 1])
    ti, tedges, tmerged = quantile_bins(np, margin, [0, 1 / 3, 2 / 3, 1])
    allm = np.ones(D["n"], bool)
    for K in ks:
        for s in SOURCES:
            cm = cell_masks(drex, gold, P[K]["code"][s])
            row = complement_row(cm, right, g_rank, K, allm)
            A[(K, s)] = row
            rowsA.append({"K": K, "source": LABEL[s], "duplicate_best_rank_ties": tied[K][s], **row})
            for lab, lo, hi, last in cb:
                rowsB.append({"K": K, "source": LABEL[s], "confidence_band": lab,
                              **complement_row(cm, right, g_rank, K, band_of(D["p1"], lo, hi, last))})
            for lab, lo, hi, last in mb:
                rowsC.append({"K": K, "source": LABEL[s], "margin_bin": lab,
                              **complement_row(cm, right, g_rank, K, band_of(margin, lo, hi, last))})
            for j, (lo, hi) in enumerate(qedges):
                rowsCq.append({"K": K, "source": LABEL[s], "margin_quantile_bin": f"Q{j + 1}", "edge_low": rnd(lo),
                               "edge_high": rnd(hi), "closed_high": int(j == len(qedges) - 1),
                               **complement_row(cm, right, g_rank, K, qi == j)})
            for lab, lo, hi, last in cb:
                for j, (tlo, thi) in enumerate(tedges):
                    m = band_of(D["p1"], lo, hi, last) & (ti == j)
                    r = complement_row(cm, right, g_rank, K, m)
                    rowsCx.append({"K": K, "source": LABEL[s], "confidence_band": lab, "margin_tercile": f"T{j + 1}",
                                   "tercile_low": rnd(tlo), "tercile_high": rnd(thi), "n": r["n"],
                                   "drex_correct": r["drex_correct"], "OS": r["OS"], "OD": r["OD"], "net": r["net"],
                                   "available": r["available"], "sparse": r["sparse"]})
    T["A_complementarity"], T["B_confidence"], T["C_margin"] = rowsA, rowsB, rowsC
    T["C_margin_quintiles"], T["C_conf_by_margin_tercile"] = rowsCq, rowsCx
    out["quantiles"] = {"quintile_edges": qedges, "quintile_merged_edges": qmerged, "tercile_edges": tedges,
                        "tercile_merged_edges": tmerged}
    # own top-1 (A): what the export can and cannot tell
    T["A_own_top1"] = own_top1_rows(np, D, B1, A, ks)
    # D
    rowsD, rowsFS, legacy, merged_sizes, policy_right = [], [], {}, {}, {}
    per_mention_D = {}
    for K in ks:
        r, pm = agreement_tables(np, P[K]["code"], drex, gold, K)
        rowsD += r
        per_mention_D[K] = pm
        legacy[K] = legacy_agreement(P[K]["code"], drex, gold)
        merged_sizes[K] = legacy_merge(pm["S4"])
        fr, pr_ = fsn_syn_policy(np, P[K]["code"], drex, gold, K)
        rowsFS += fr
        policy_right[K] = pr_
    T["D_agreement"], T["D_fsn_syn"] = rowsD, rowsFS
    # E
    rowsE = []
    for K in ks:
        rowsE += reference_location(np, P[K]["code"], drex, gold, g_rank, K)
    T["E_reference_rank"] = rowsE
    merged = {"any": {}, "all": {}, "sizes": merged_sizes}
    for K in ks:
        anyp = np.zeros(D["n"], bool)
        allp = np.ones(D["n"], bool)
        for s in SOURCES:
            anyp |= P[K]["code"][s] == gold
            allp &= P[K]["code"][s] == gold
        merged["any"][K] = int((~right & anyp).sum())
        merged["all"][K] = int((~right & allp).sum())
    # F
    rowsF, rowsFG, oracle_rows, oracle_hits, groups = [], [], {}, {}, {}
    for K in ks:
        r, h = oracles(np, P[K]["code"], drex, gold, g_rank, K)
        rowsF += r
        oracle_rows[K], oracle_hits[K] = r, h
        r1 = F["picks"].get(("R1", K))
        for set_name, srcs in SETS.items():
            g = four_groups(np, P[K]["code"], drex, gold, g_rank, K, srcs)
            groups[(K, set_name)] = g
            rowsFG += group_rows(np, g, K, set_name, r1, gold)
    T["F_oracles"], T["F_groups_vs_R1"] = rowsF, rowsFG
    # G
    rowsG = []
    for K1, K2 in K_PAIRS:
        if K1 in P and K2 in P:
            rowsG += k_change(np, D, P, K1, K2)
    T["G_k_change"] = rowsG
    # H
    rowsH, rowsR0, gaps = ranking_metrics(np, D, F, ks)
    T["H_ranking"] = rowsH
    out["H_gaps"], out["R0_rows"] = gaps, rowsR0
    # I
    rowsI, rowsIc = [], []
    for K in ks:
        subs = [("all reachable Drex errors", np.ones(D["n"], bool)),
                ("group 3 (four sources)", groups[(K, "S4")][2]), ("group 3 (three unfused)", groups[(K, "S3")][2])]
        r1 = F["picks"].get(("R1", K))
        if r1 is not None:
            r1r = r1 == gold
            subs += [("reachable errors R1 corrected", r1r), ("reachable errors R1 left wrong", ~r1r),
                     ("group 3 (four sources), R1 corrected", groups[(K, "S4")][2] & r1r),
                     ("group 3 (four sources), R1 left wrong", groups[(K, "S4")][2] & ~r1r),
                     ("group 3 (three unfused), R1 corrected", groups[(K, "S3")][2] & r1r),
                     ("group 3 (three unfused), R1 left wrong", groups[(K, "S3")][2] & ~r1r)]
        a, b = graded_support(np, D, P, K, subs)
        rowsI += a
        rowsIc += b
    T["I_graded_support"], T["I_unfused_counts"] = rowsI, rowsIc
    # controls
    rowsCt = []
    for K in ks:
        rowsCt += controls(np, D, P, K)
    T["controls"] = rowsCt
    # bootstrap
    boot = Boot(np, D["group"])
    rowsBt = []
    fb_right = {(K, s): np.where(P[K]["code"][s] != "", P[K]["code"][s] == gold, right) for K in ks for s in SOURCES}
    for K in ks:
        for s in SOURCES:
            rowsBt.append({"comparison": f"{LABEL[s]} fallback vs Drex", "K": K,
                           **boot.stats(fb_right[(K, s)].astype(int) - right.astype(int))})
        rowsBt.append({"comparison": "SYN fallback vs FSN fallback", "K": K,
                       **boot.stats(fb_right[(K, "syn")].astype(int) - fb_right[(K, "fsn")].astype(int))})
        rowsBt.append({"comparison": "FSN+SYN agreement policy vs RRF fallback", "K": K,
                       **boot.stats(policy_right[K].astype(int) - fb_right[(K, "rrf")].astype(int))})
        for name, hit in oracle_hits[K].items():
            if name == "Drex":
                continue
            rowsBt.append({"comparison": f"oracle gain: {name}", "K": K, **boot.stats(hit.astype(int) - right.astype(int))})
    if 5 in ks and 20 in ks:
        for s in SOURCES:
            rowsBt.append({"comparison": f"{LABEL[s]} fallback K20 vs K5", "K": "20 vs 5",
                           **boot.stats(fb_right[(20, s)].astype(int) - fb_right[(5, s)].astype(int))})
    T["bootstrap"] = rowsBt
    # original-file checks (opt-in)
    par = Parity()
    if args.original_checks:
        lists = load_original_lists(D)
        T["original_list_checks"], T["original_gold_beyond_top20"] = original_list_checks(np, D, lists, ks)
        measured = {r["source"]: r["unrestricted_own_top1_correct"] for r in T["original_list_checks"]}
        for row in T["A_own_top1"]:
            row["unrestricted_own_top1_correct_measured"] = measured[row["source"]]
            row["unrestricted_status"] = "measured from the original files (--original-checks)"
    for row in T["A_own_top1"]:
        lab = f"{row['source']} unrestricted own top-1: measured vs Phase 1B reconstruction"
        if row["unrestricted_own_top1_correct_measured"] is None:
            par.skipped("original", lab, "pending --original-checks")
        else:
            par.add("original", lab, row["phase1b_reconstructed_correct"], row["unrestricted_own_top1_correct_measured"])
    # parity
    for row in T["A_own_top1"]:
        if row["phase1b_reconstructed_correct"] is None:
            par.skipped("phase1b", f"{row['source']} own top-1 reconstruction", "no per-fold values in the summary")
        else:
            par.add("phase1b", f"{row['source']} own top-1 reconstruction is exact (integer per fold)", True,
                    row["phase1b_reconstruction_exact"])
    saved_parity(np, D, P, A, F, B1, ks, legacy, merged, oracle_rows, rowsH + rowsR0, par)
    internal_parity(np, D, rowsFG, rowsH, rowsR0, rowsI, ks, par)
    if args.validate_historical:
        historical_parity(D, A, merged, oracle_rows, rowsFG, rowsH, T["A_own_top1"], ks, par)
    out.update({"parity": par, "P": P, "margin": margin, "legacy": legacy, "merged": merged, "A": A})
    return out


def mention_audit_rows(R_):
    D, P, ks = R_["D"], R_["P"], R_["ks"]
    rows = []
    for i, c in enumerate(D["ids"]):
        row = {"case_id": c, "note_id": D["note"][i], "group_id": D["group"][i], "gold": D["gold"][i],
               "gold_rank": int(D["g_rank"][i]), "drex_pick": D["codes"][i, 0], "drex_p1": repr(float(D["p1"][i])),
               "margin": repr(float(R_["margin"][i]))}
        for K in ks:
            for s in SOURCES:
                row[f"pref{K}_{s}"] = P[K]["code"][s][i]
        rows.append(row)
    return rows


def provenance(args, R_, np):
    D, F, B1 = R_["D"], R_["F"], R_["B1"]
    files = [D["exp"] / "candidates.csv", D["exp"] / "export_meta.json", D["exp"] / "folds.json",
             F["dir"] / "oof_mentions.csv", F["dir"] / "summary.json", B1["dir"] / "residual_mentions.csv",
             B1["dir"] / "summary.json"]
    if F["has_oof_candidates"]:
        files.append(F["dir"] / "oof_candidates.csv")
    return {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git": git_info(),
            "script_sha256": sha256(Path(__file__)), "ihca_ranker_sha256": sha256(HERE / "ihca_ranker.py"),
            "inputs_sha256": {f"{p.parent.name}/{p.name}": sha256(p) for p in files},
            "options": {"ks": R_["ks"], "validate_historical": bool(args.validate_historical),
                        "original_checks": bool(args.original_checks), "bootstrap_draws": R.BOOT, "seed": R.SEED,
                        "confidence_bands": [b[0] for b in conf_bands()], "margin_bins": [b[0] for b in margin_bins()],
                        "sparse_n": SPARSE_N},
            "python": platform.python_version(), "numpy": np.__version__,
            "export": D["exp"].name, "fit_dir": F["dir"].name, "phase1b_dir": B1["dir"].name}


def k_summary(T, D, ks):
    """One row per K, assembled from the tables above (no new computation)."""
    rows = []
    for K in ks:
        row = {"K": K, "n": D["n"], "drex_correct": int(D["drex_right"].sum())}
        orc = {r["oracle"]: r["correct"] for r in T["F_oracles"] if r["K"] == K}
        row["reference_in_pool"] = orc[f"candidate oracle (gold rank 1..{K})"]
        row["reachable_errors"] = row["reference_in_pool"] - row["drex_correct"]
        row["oracle_drex_or_any_unfused"] = orc["Drex + any unfused (CSV/FSN/SYN)"]
        row["oracle_drex_or_any_of_four"] = orc["Drex + any of four"]
        for set_name in SETS:
            g = [r for r in T["F_groups_vs_R1"] if r["K"] == K and r["set"] == set_name]
            for j, r in enumerate(g, 1):
                row[f"{set_name}_group{j}"] = r["n"]
            for j in (2, 3):
                row[f"{set_name}_R1_fixes_group{j}"] = g[j - 1]["r1_fixes"]
        for r in T["A_complementarity"]:
            if r["K"] == K:
                s = r["source"]
                row[f"{s}_OS"], row[f"{s}_OD"], row[f"{s}_net"] = r["OS"], r["OD"], r["net"]
                row[f"{s}_fallback_correct"] = r["fallback_correct"]
        r1 = next((r for r in T["H_ranking"] if r["method"] == "R1" and r["K"] == K), None)
        row.update({"R1_correct": r1 and r1["correct"], "R1_fixes": r1 and r1["fixes"], "R1_breaks": r1 and r1["breaks"]})
        rows.append(row)
    return rows


def k_columns(rows):
    """The per-K rows turned into one row per measure with one column per K (for reading)."""
    cols = [f"K {r['K']}" for r in rows]
    out = [{"measure": k, **{c: r[k] for c, r in zip(cols, rows)}} for k in rows[0] if k != "K"]
    return out, ["measure"] + cols


def pct(a, b):
    return "NA" if not b else f"{a} ({100 * a / b:.1f}%)"


def report_md(R_, prov):
    D, T, par = R_["D"], R_["tables"], R_["parity"]
    ks = R_["ks"]
    n = D["n"]
    kinds = sorted({x["kind"] for x in par.items})
    by_kind = [{"kind": k, "passed": sum(1 for x in par.items if x["kind"] == k and x["ok"]),
                "failed": sum(1 for x in par.items if x["kind"] == k and x["ok"] is False),
                "skipped": sum(1 for x in par.items if x["kind"] == k and x["ok"] is None)} for k in kinds]
    I_cols = ["K", "subset", "source", "eligible", "both_present", "only_gold_present", "only_drex_pick_present",
              "both_missing", "compared", "gold_first_in_pool", "gold_above_drex_pick", "gold_above_pick_below_another",
              "gold_below_drex_pick", "genuine_ties", "delta_mean", "delta_median", "delta_q1", "delta_q3",
              "delta_share_positive", "delta_share_negative", "delta_share_zero"]
    L = ["# R2-SURF Phase 1C: retrieval complementarity (retrospective diagnostic)", "",
         f"Export `{prov['export']}`, fit `{prov['fit_dir']}`, Phase 1B `{prov['phase1b_dir']}`; commit "
         f"`{prov['git']['commit']}` (working tree clean: {prov['git']['working_tree_clean']}); K {ks}; "
         f"{n} mentions, {len(set(D['group']))} notes, Drex correct {pct(int(D['drex_right'].sum()), n)}; "
         f"options {prov['options']}; Python {prov['python']}, NumPy {prov['numpy']}.", "",
         "**Status of the numbers.** Measured: counts from the frozen export and the saved out-of-fold picks. Derived: "
         "the fallback columns (from the six cells) and the Phase 1B own top-1 reconstruction. Upper bounds: every "
         "oracle (it uses the answer key). Explanations are hypotheses. Same cohort as Phase 1.", "",
         "## Parity summary", "", md_table(by_kind, ["kind", "passed", "failed", "skipped"]), "",
         "Skipped checks:", "", md_table([x for x in par.items if x["ok"] is None], ["kind", "check", "note"]), "",
         "The full list of checks is in report_appendix.md (Appendix P).", "",
         "## Definitions", "",
         "- Pool: Drex's top K. Source ranks are the original ranks (raw 1-500, 501 missing; RRF 1-255); K never cuts a "
         "source list. Preference: smallest valid rank in the pool, ties to the earlier Drex rank; all-501 = abstention.",
         "- Six cells over all mentions: BC, OD, OS, BW (same / different code), NP+ and NP- (abstention with Drex "
         "correct / wrong). Fallback (Drex on abstention): BC_fb = BC + NP+, BW_same_fb = BW_same + NP-. Fixes = OS, "
         "breaks = OD, net = OS - OD (the same under both policies).",
         "- Reachable errors: Drex errors with gold at Drex rank 2..K. NA = undefined rate (empty denominator). "
         f"Cells with n < {SPARSE_N} are flagged sparse.",
         "- Four groups (per source set): 1 Drex correct; 2 Drex wrong and a named source prefers gold; 3 Drex wrong, gold "
         "in the pool, no named source prefers it; 4 gold outside the pool or absent.",
         "- First-choice oracle: gold among the distinct proposed codes. Candidate oracle: gold at Drex rank 1..K.",
         "- H: Drex is the single baseline row; R0 (Drex's own order) equals it at every K (internal parity).", "",
         "## Comparison across K (assembled from the tables below)", "",
         md_table(*k_columns(k_summary(T, D, ks))), "",
         "## A. Complementarity (all mentions)", "",
         md_table(T["A_complementarity"], ["K", "source", "n", "available", "BC", "OD", "OS", "BW_same", "BW_diff",
                                           "NP_plus", "NP_minus", "net", "fallback_correct", "fixes_per_break",
                                           "reachable_errors", "os_per_reachable_error", "od_per_drex_correct"]), "",
         "Own first choice. Inside Drex's top 20: measured from the export. Reconstruction: derived from the Phase 1B "
         "summary. Unrestricted measured: only with --original-checks.", "",
         md_table(T["A_own_top1"], ["source", "own_top1_inside_drex_top20", "own_top1_inside_top20_and_correct",
                                    "phase1b_reconstructed_correct", "phase1b_reconstruction_exact",
                                    "unrestricted_own_top1_correct_measured", "unrestricted_status"]), "",
         "## Controls (expected counts are exact expectations, no randomness)", "",
         md_table(T["controls"], ["K", "source", "control", "observed_fixes", "expected_fixes", "fixes_obs_over_exp",
                                  "observed_breaks", "expected_breaks", "breaks_obs_over_exp"]), "",
         "## B. By Drex confidence", "",
         md_table(T["B_confidence"], ["K", "source", "confidence_band", "n", "drex_correct", "available", "OS", "OD",
                                      "net", "os_per_reachable_error", "od_per_drex_correct", "sparse"]), "",
         "## C. By probability margin (p1 - p2)", "",
         md_table(T["C_margin"], ["K", "source", "margin_bin", "n", "drex_correct", "available", "OS", "OD", "net",
                                  "os_per_reachable_error", "od_per_drex_correct", "sparse"]), "",
         f"Margin quintile edges (label-free): {[(rnd(a, 4), rnd(b, 4)) for a, b in R_['quantiles']['quintile_edges']]}; "
         f"merged repeated edges: {R_['quantiles']['quintile_merged_edges']}. Quintiles and the confidence x margin "
         "tercile table are in the appendix.", "",
         "## D. Agreement (primary set CSV+FSN+SYN; RRF added for history; consensus needs a unique top count >= 2)", "",
         md_table([r for r in T["D_agreement"] if r["pattern"] == "all"],
                  ["K", "set", "category", "n", "drex_correct", "consensus_defined", "consensus_correct",
                   "consensus_differs_from_drex", "fixes", "breaks", "net"]), "",
         "FSN + SYN agreement policy (common code only if both vote and agree, else Drex):", "",
         md_table(T["D_fsn_syn"], ["K", "configuration", "n", "drex_correct", "pair_code_correct", "policy_correct",
                                   "fixes", "breaks"]), "",
         "## E. Reference location among Drex errors", "",
         md_table(T["E_reference_rank"], ["K", "set", "gold_rank_group", "drex_errors", "status", "rrf_prefers_gold",
                                          "csv_prefers_gold", "fsn_prefers_gold", "syn_prefers_gold",
                                          "any_prefers_gold", "at_least_two_prefer_gold", "all_named_prefer_gold",
                                          "all_available_prefer_gold", "reachable_no_source_prefers_gold"]), "",
         "## F. Oracle bounds (ideal selectors with the answer key)", "",
         md_table(T["F_oracles"], ["K", "oracle", "kind", "correct", "n", "accuracy", "change_vs_drex",
                                   "change_vs_drex_pp", "mean_distinct_proposals"]), "",
         "Four disjoint groups against the saved R1 out-of-fold picks at the same K:", "",
         md_table(T["F_groups_vs_R1"], ["K", "set", "group", "n", "r1_correct", "r1_fixes", "r1_breaks"]), "",
         "## G. Changing K (fixed source rankings; same mentions)", "",
         md_table(T["G_k_change"], ["K_from", "K_to", "source", "changed", "trans_W->C", "trans_C->W",
                                    "trans_W->W different", "trans_A->W", "trans_A->C", "new_pref_drex_rank_6_10",
                                    "new_pref_drex_rank_11_20", "gained", "lost", "retained", "never_recovered"]), "",
         "## H. Ranking metrics from saved out-of-fold picks (no refit; Drex order kept beyond K; MRR over the full "
         "list, 0 if absent)", "",
         md_table(T["H_ranking"], ["method", "K", "hit@1", "hit@3", "hit@5", "hit@10", "hit@20", "hit@1_pct",
                                   "hit@3_pct", "hit@5_pct", "hit@10_pct", "hit@20_pct", "mrr", "fixes", "breaks"]), "",
         (f"Gaps: {R_['H_gaps']}" if R_["H_gaps"] else "No gaps for the requested K."), "",
         "## I. Graded retrieval support (reachable Drex errors; delta = 1/sqrt(rank gold) - 1/sqrt(rank Drex pick); "
         "rank-501 convention, both-missing counted apart)", "",
         md_table([r for r in T["I_graded_support"] if r["convention"].startswith("rank-501")
                   and not r["subset"].startswith("group 3")], I_cols), "",
         "Number of unfused sources favouring gold (rows: sources with gold or the pick present):", "",
         md_table([r for r in T["I_unfused_counts"] if not r["subset"].startswith("group 3")],
                  ["K", "subset", "unfused_sources_available", "unfused_sources_favouring_gold", "n", "of"]), "",
         "The 'both present' convention for these subsets is in the appendix.", "",
         "## Group 3 (Drex wrong, gold in the pool, no named source prefers it)", ""]
    for K in ks:
        g = {r["set"]: r for r in T["F_groups_vs_R1"] if r["K"] == K and r["group"].startswith("3")}
        L.append(f"- K {K}: four sources {g['S4']['n']} (R1 corrected {g['S4']['r1_fixes']}); three unfused "
                 f"{g['S3']['n']} (R1 corrected {g['S3']['r1_fixes']}).")
    L += ["", md_table([r for r in T["I_graded_support"] if r["subset"].startswith("group 3")], ["convention"] + I_cols),
          "", md_table([r for r in T["I_unfused_counts"] if r["subset"].startswith("group 3")],
                       ["K", "subset", "unfused_sources_available", "unfused_sources_favouring_gold", "n", "of"]), "",
          "## Bootstrap (paired note bootstrap, ratio of sums; fixed predictions, no refit uncertainty)", "",
          md_table(T["bootstrap"], ["comparison", "K", "net", "point_pp", "ci_low_pp", "ci_high_pp",
                                    "net_without_best_note", "pp_without_best_note", "notes_positive",
                                    "notes_negative"]), "",
          "## Limitations", "",
          "- Retrospective, same cohort as Phase 1; descriptive only, no significance claims.",
          "- A hard first choice is not what R2-SURF uses: R1 reads every candidate's graded rank next to Drex's "
          "probability. Low hard-rule complementarity does not mean low feature value.",
          "- RRF is fused from CSV, FSN and SYN, and FSN/SYN share an index: votes are correlated, not independent.",
          "- Subgroup tables are descriptive; errors concentrate at low confidence, so compare rates, not counts.",
          "- Intervals resample notes; patient-level independence cannot be verified (no patient field).", ""]
    if "original_list_checks" in T:
        L += ["## Original-file checks (opt-in)", "",
              md_table(T["original_list_checks"], list(T["original_list_checks"][0])), "",
              md_table(T["original_gold_beyond_top20"], list(T["original_gold_beyond_top20"][0])), ""]
    return "\n".join(L)


def appendix_md(R_, prov):
    """Every parity check and every table in full (the same content as the p1c_*.csv files), aggregates only."""
    T, par = R_["tables"], R_["parity"]
    L = ["# R2-SURF Phase 1C: appendix to report.md", "",
         f"Export `{prov['export']}`, commit `{prov['git']['commit']}`, created {prov['created_utc']}.", "",
         "## Appendix P. All parity checks", "",
         md_table(par.items, ["kind", "check", "expected", "actual", "ok", "note"]), "",
         "## Appendix T. Every table in full", ""]
    for name, rows in T.items():
        if rows:
            cols = []
            for r in rows:
                cols += [k for k in r if k not in cols]
            L += [f"### {name}", "", md_table(rows, cols), ""]
    return "\n".join(L)


def write_outputs(R_, out, prov, args):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in R_["tables"].items():
        if rows:
            write_csv(out / f"p1c_{name}.csv", rows)
    srv = out / "server_only"
    srv.mkdir()
    write_csv(srv / "p1c_mentions.csv", mention_audit_rows(R_))
    (srv / "README.txt").write_text("Mention-level audit rows with case and note ids. Keep on the approved server; "
                                    "do not share.\n")
    S = {"provenance": prov, "n": R_["D"]["n"], "notes": len(set(R_["D"]["group"])), "ks": R_["ks"],
         "input_flags": {"duplicate_valid_ranks_in_top20": R_["D"]["duplicate_valid_ranks"],
                         "group_differs_from_note": R_["D"]["group_differs_from_note"],
                         "oof_candidates_checked": R_["F"]["oof_candidates_checked"]},
         "quantiles": R_["quantiles"], "H_gaps": R_["H_gaps"], "parity": R_["parity"].items,
         "tables": R_["tables"]}
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=jsonable))
    (out / "report.md").write_text(report_md(R_, prov))
    (out / "report_appendix.md").write_text(appendix_md(R_, prov))


def resolve_out(args):
    exp = Path(args.export_dir)
    out = Path(args.out_dir) if args.out_dir else exp / f"phase1c_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    if out.exists() and any(out.iterdir()):
        fail("the output folder exists and is not empty")
    return out


def run(args, np):
    out = resolve_out(args)
    R_ = compute(np, args)
    prov = provenance(args, R_, np)
    par = R_["parity"]
    if par.failures:
        out.mkdir(parents=True, exist_ok=True)
        (out / "parity_failures.json").write_text(json.dumps({"provenance": prov, "failures": par.failures,
                                                              "all_checks": par.items}, indent=1, default=jsonable))
        srv = out / "server_only"
        srv.mkdir(exist_ok=True)
        write_csv(srv / "p1c_mentions.csv", mention_audit_rows(R_))
        for x in par.failures:                                       # counts only
            print(f"  FAILED [{x['kind']}] {x['check']}: expected {x['expected']}, got {x['actual']}")
        fail(f"{len(par.failures)} parity check(s) failed; details in {out.name}/parity_failures.json; no report written")
    write_outputs(R_, out, prov, args)
    return out, R_


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--fit-dir", default=None, help="default: the only fit_* folder of the export")
    ap.add_argument("--phase1b-dir", default=None, help="default: the only phase1b_* folder of the export")
    ap.add_argument("--ks", default="5,10,20")
    ap.add_argument("--out-dir", default=None, help="default: <export>/phase1c_<UTC> (must not exist or be empty)")
    ap.add_argument("--validate-historical", action="store_true",
                    help="IH-CA only: also compare with the historical Phase 1/1B values (stops on any mismatch)")
    ap.add_argument("--original-checks", action="store_true",
                    help="read the original entity/request files (read-only, counts only)")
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
    print(f"Phase 1C: {R_['D']['n']} mentions, {len(set(R_['D']['group']))} notes, K {R_['ks']}; parity "
          f"{sum(1 for x in par.items if x['ok'])} passed, {sum(1 for x in par.items if x['ok'] is None)} skipped; "
          f"wrote {out.name} ({time.time() - t0:.0f}s)")
    for x in sorted({x["kind"] for x in par.items}):
        its = [y for y in par.items if y["kind"] == x]
        print(f"  parity {x}: {sum(1 for y in its if y['ok'])} passed, {sum(1 for y in its if y['ok'] is None)} skipped")
    for K in R_["ks"]:
        for st in SETS:
            g = [r for r in R_["tables"]["F_groups_vs_R1"] if r["K"] == K and r["set"] == st]
            print(f"  K {K:>2} groups {SET_LABEL[st]}: {[r['n'] for r in g]}; R1 fixes in groups 2/3 "
                  f"{g[1]['r1_fixes']}/{g[2]['r1_fixes']}, breaks in group 1 {g[0]['r1_breaks']}")
    for r in R_["tables"]["A_complementarity"]:
        print(f"  K {r['K']:>2} {r['source']}: BC {r['BC']} OD {r['OD']} OS {r['OS']} BW {r['BW_same']}/{r['BW_diff']} "
              f"NP {r['NP_plus']}/{r['NP_minus']} net {r['net']:+d} fallback correct {r['fallback_correct']}")


if __name__ == "__main__":
    main()
