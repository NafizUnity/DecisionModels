"""Synthetic tests for ihca_phase1c.py (R2-SURF Phase 1C). Fictional data only: every code, note and mention below is
invented ("M1-a", "Q12-g", note "n03"); no real record, file or path is read.

  python3 -m unittest tests.test_ihca_phase1c -v          (from RealData/)
  python3 -m pytest tests/test_ihca_phase1c.py -q

The end-to-end class builds a fictional export, runs the Phase 1 fit code (ihca_ranker.py fit --exploratory) on it
and builds Phase 1B outputs with the Phase 1B functions themselves, so the parity checks are tested against the real
legacy schemas and rules. That fit is on invented data only; no real model is refitted.
"""
import collections
import csv
import json
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import ihca_phase1c as P1C  # noqa: E402
import ihca_phase1b as P1B  # noqa: E402
import ihca_ranker as R  # noqa: E402

LETTERS = "abcdefghijklmnopqrst"


# ----------------------------------------------------------------------------------------------------------------------
# fixture writers (fictional data)
# ----------------------------------------------------------------------------------------------------------------------
def write_export(path, mentions, folds=None, kmax=20, meta_extra=None):
    """mentions: dicts with case_id, note, gold, gold_rank, codes[kmax], p[kmax], ranks{rrf,csv,fsn,syn}[kmax]."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "candidates.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, R.COLUMNS)
        w.writeheader()
        for m in mentions:
            for j in range(kmax):
                w.writerow({"case_id": m["case_id"], "note_id": m["note"], "group_id": m["note"], "batch_id": "b1",
                            "entity_repeat": 1, "entity_repeat_note": 1, "gold": m["gold"], "gold_unspecified": 0,
                            "changed": m.get("changed", 0), "no_note_pick": m["codes"][0],
                            "gold_rank": m["gold_rank"], "gold_rank_nonote": m["gold_rank"],
                            "drex_p1": repr(m["p"][0]), "drex_rank": j + 1, "code": m["codes"][j],
                            "p500": repr(m["p"][j]), "p0": repr(m.get("p0", m["p"])[j]),
                            "rrf_rank": m["ranks"]["rrf"][j], "csv_rank": m["ranks"]["csv"][j],
                            "fsn_rank": m["ranks"]["fsn"][j], "syn_rank": m["ranks"]["syn"][j],
                            "unspecified": m.get("unspec", [0] * kmax)[j]})
    notes = collections.Counter(m["note"] for m in mentions)
    if folds is None:
        order = sorted(notes)
        outer = {g: i % 5 for i, g in enumerate(order)}
        folds = {"rule": "fictional", "outer": outer, "inner": {},
                 "mentions_per_outer_fold": [sum(n for g, n in notes.items() if outer[g] == f) for f in range(5)]}
    (path / "folds.json").write_text(json.dumps(folds))
    gr = [m["gold_rank"] for m in mentions]
    meta = {"kmax": kmax, "source": "rrf_csv+fsn+syn", "order": "original", "dm": "DREX", "exploratory": True,
            "created_utc": "20000101T000000Z", "win_run": "fictional/drex_win", "nonote_run": "fictional/drex_nonote",
            "baseline": {"mentions": len(mentions), "notes": len(notes), "top1": sum(g == 1 for g in gr),
                         "in_top": {str(k): sum(1 <= g <= k for g in gr) for k in (3, 5, 10, 20)}}}
    meta.update(meta_extra or {})
    (path / "export_meta.json").write_text(json.dumps(meta))
    return path


def probs(kmax=20, start=0.4, f=0.7):
    return [start * f ** j for j in range(kmax)]


def m1_m6():
    """The six fictional mentions of r2surf_phase1c_understanding.md section 7 (SYN only; CSV/FSN never rank a
    candidate; RRF follows Drex's order)."""
    syn = {
        "M1": [4, 1, 501, 501, 9] + [7] + list(range(30, 44)),
        "M2": [12, 3, 501, 40, 501] + list(range(50, 65)),
        "M3": [501, 2, 5, 501, 501, 60, 61, 1] + list(range(62, 74)),
        "M4": [501, 11, 6, 501, 30, 70, 71, 72, 73, 74, 75, 76, 77, 2] + list(range(78, 84)),
        "M5": [501] * 10 + [230] + [501] * 9,
        "M6": [3, 501, 8, 501, 501] + list(range(90, 105)),
    }
    gold_rank = {"M1": 2, "M2": 1, "M3": 8, "M4": 3, "M5": 1, "M6": 2}
    out = []
    for k, (name, s) in enumerate(syn.items()):
        assert len(s) == 20
        codes = [f"{name}-{x}" for x in LETTERS]
        out.append({"case_id": f"c{k}", "note": f"n{k // 2}", "gold": codes[gold_rank[name] - 1],
                    "gold_rank": gold_rank[name], "codes": codes, "p": probs(),
                    "ranks": {"rrf": list(range(1, 21)), "csv": [501] * 20, "fsn": [501] * 20, "syn": s}})
    return out


def random_mentions(seed=7, n_notes=30, kmax=20):
    """Fictional mentions with informative but noisy source ranks, abstentions, ties at first place and references
    beyond the top 20 or absent."""
    rng = random.Random(seed)
    out = []
    m = 0
    for g in range(n_notes):
        for _ in range(rng.randint(1, 7)):
            codes = [f"Q{m}-{x}" for x in LETTERS]
            u = rng.random()
            if u < 0.55:
                gr = 1
            elif u < 0.80:
                gr = rng.randint(2, 5)
            elif u < 0.90:
                gr = rng.randint(6, 20)
            elif u < 0.95:
                gr = rng.randint(21, 255)
            else:
                gr = 0
            gold = codes[gr - 1] if 1 <= gr <= kmax else f"Q{m}-gold"
            p = sorted((rng.random() for _ in range(kmax)), reverse=True)
            if rng.random() < 0.05:
                p[1] = p[0]                       # tie at first place
            if rng.random() < 0.05:
                p[1] = p[0] * 0.999999 if p[0] > 0 else 0.0
            ranks = {}
            pool_rrf = rng.sample(range(1, 256), kmax)
            pool_rrf.sort()
            ranks["rrf"] = rng.sample(pool_rrf, kmax)
            if 1 <= gr <= kmax and rng.random() < 0.6:   # RRF tends to like the reference
                j = ranks["rrf"].index(min(ranks["rrf"]))
                ranks["rrf"][gr - 1], ranks["rrf"][j] = ranks["rrf"][j], ranks["rrf"][gr - 1]
            for s, quality in (("csv", 0.3), ("fsn", 0.5), ("syn", 0.6)):
                vals = rng.sample(range(1, 501), kmax)
                if 1 <= gr <= kmax and rng.random() < quality:
                    j = vals.index(min(vals))
                    vals[gr - 1], vals[j] = vals[j], vals[gr - 1]
                miss = 0.5 if rng.random() < 0.06 else 0.12        # some lists miss most of the pool
                vals = [501 if rng.random() < miss else v for v in vals]
                if s == "csv" and rng.random() < 0.05:
                    vals[:5] = [501] * 5                            # CSV abstains at K = 5
                ranks[s] = vals
            out.append({"case_id": f"case{m:04d}", "note": f"n{g:02d}", "gold": gold, "gold_rank": gr, "codes": codes,
                        "p": p, "p0": [x * 0.9 + 0.01 for x in p], "ranks": ranks,
                        "changed": int(rng.random() < 0.6),
                        "unspec": [int(rng.random() < 0.3) for _ in range(kmax)]})
            m += 1
    return out


def load(tmp, mentions, **kw):
    exp = write_export(Path(tmp) / "exp", mentions, **kw)
    return P1C.load_export(np, exp)


def prefs(D, ks=(5, 10, 20)):
    P = {}
    for K in ks:
        pos, _ = P1C.preferences(np, D["ranks"], K)
        P[K] = {"pos": pos, "code": P1C.pref_codes(np, D["codes"], pos)}
    D["drex_right"] = D["codes"][:, 0] == D["gold"]
    return P


def cells(D, P, K, s):
    cm = P1C.cell_masks(D["codes"][:, 0], D["gold"], P[K]["code"][s])
    return P1C.complement_row(cm, D["drex_right"], D["g_rank"], K, np.ones(D["n"], bool))


# ----------------------------------------------------------------------------------------------------------------------
# unit tests
# ----------------------------------------------------------------------------------------------------------------------
class TestWorkedExample(unittest.TestCase):
    """M1-M6 of the understanding document (simulated)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.D = load(cls.tmp.name, m1_m6())
        cls.P = prefs(cls.D)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def six(self, K):
        r = cells(self.D, self.P, K, "syn")
        return [r["BC"], r["OD"], r["OS"], r["BW"], r["NP_plus"], r["NP_minus"]], r

    def test_cells_k5_k20(self):
        c5, r5 = self.six(5)
        c20, r20 = self.six(20)
        self.assertEqual(c5, [0, 1, 2, 2, 1, 0])
        self.assertEqual(c20, [0, 2, 2, 2, 0, 0])
        self.assertEqual((r5["BW_same"], r5["BW_diff"]), (1, 1))
        self.assertEqual((r20["BW_same"], r20["BW_diff"]), (1, 1))
        self.assertEqual((r5["net"], r20["net"]), (1, 0))
        self.assertEqual((r5["available"], r20["available"]), (5, 6))
        self.assertEqual(r5["BC_fallback"], 1)                    # NP+ folded into BC
        self.assertEqual(r5["fallback_correct"], 3)
        self.assertEqual((r5["fixes_per_break"], r20["fixes_per_break"]), (2.0, 1.0))
        self.assertEqual(r5["reachable_errors"], 3)               # M1, M4, M6
        self.assertEqual(r20["reachable_errors"], 4)              # + M3

    def test_cells_k10(self):
        c10, r10 = self.six(10)
        self.assertEqual(c10, [0, 1, 3, 1, 1, 0])                 # M3 recovered, M5 still abstains

    def test_csv_fsn_abstain_rrf_follows_drex(self):
        for K in (5, 20):
            self.assertEqual(cells(self.D, self.P, K, "csv")["available"], 0)
            r = cells(self.D, self.P, K, "rrf")
            self.assertEqual((r["available"], r["disagreements"]), (6, 0))

    def test_oracles(self):
        for K, drex_syn, cand in ((5, 4, 5), (20, 4, 6)):
            rows, _ = P1C.oracles(np, self.P[K]["code"], self.D["codes"][:, 0], self.D["gold"], self.D["g_rank"], K)
            got = {r["oracle"]: r["correct"] for r in rows}
            self.assertEqual(got["Drex + SYN"], drex_syn)
            self.assertEqual(got[f"candidate oracle (gold rank 1..{K})"], cand)

    def test_k_change(self):
        rows = P1C.k_change(np, self.D, self.P, 5, 20)
        syn = next(r for r in rows if r["source"] == "SYN")
        self.assertEqual(syn["changed"], 3)                       # M3, M4, M5
        self.assertEqual((syn["trans_W->C"], syn["trans_C->W"], syn["trans_A->W"]), (1, 1, 1))
        self.assertEqual((syn["new_pref_drex_rank_6_10"], syn["new_pref_drex_rank_11_20"]), (1, 2))
        self.assertEqual((syn["gained"], syn["lost"], syn["retained"]), (1, 1, 1))
        self.assertEqual((syn["recoverable_from"], syn["recoverable_to"]), (2, 2))


class TestPreferencesAndInputs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_tie_break_and_duplicate_flag(self):
        ms = m1_m6()
        ms[0]["ranks"]["csv"] = [501, 3, 501, 3] + [501] * 16     # duplicate valid rank 3 at Drex ranks 2 and 4
        D = load(self.tmp.name, ms)
        self.assertEqual(D["duplicate_valid_ranks"]["csv"], 1)
        pos, tied = P1C.preferences(np, D["ranks"], 5)
        self.assertEqual(pos["csv"][0], 1)                         # the earlier Drex rank wins
        self.assertEqual(tied["csv"], 1)

    def test_rrf_must_be_valid(self):
        ms = m1_m6()
        ms[2]["ranks"]["rrf"][0] = 501
        with self.assertRaises(P1C.Phase1CError):
            load(self.tmp.name, ms)

    def test_invalid_inputs(self):
        def corrupt(fn):
            ms = m1_m6()
            fn(ms)
            return ms
        bad = {
            "duplicate code": lambda ms: ms[0]["codes"].__setitem__(3, ms[0]["codes"][2]),
            "probabilities out of order": lambda ms: ms[1]["p"].__setitem__(4, 0.9),
            "gold rank points elsewhere": lambda ms: ms[0].__setitem__("gold_rank", 3),
            "gold in top 20 but rank 0": lambda ms: ms[0].__setitem__("gold_rank", 0),
            "raw rank 502": lambda ms: ms[0]["ranks"]["syn"].__setitem__(0, 502),
            "raw rank 0": lambda ms: ms[0]["ranks"]["fsn"].__setitem__(0, 0),
            "gold rank 256": lambda ms: (ms[0].__setitem__("gold_rank", 256), ms[0].__setitem__("gold", "M1-zz")),
            "empty reference": lambda ms: ms[0].__setitem__("gold", ""),
        }
        for name, fn in bad.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as t:
                with self.assertRaises(P1C.Phase1CError):
                    load(t, corrupt(fn))

    def test_invalid_files(self):
        exp = write_export(Path(self.tmp.name) / "e", m1_m6())
        rows = list(csv.reader(open(exp / "candidates.csv")))
        cases = {
            "missing rank row": rows[:5] + rows[6:],
            "non-integer rank": [rows[0]] + [r[:17] + ["2.0"] + r[18:] if k == 1 else r for k, r in enumerate(rows[1:], 1)],
            "drex_p1 mismatch": [rows[0]] + [r[:12] + ["0.123"] + r[13:] if r[0] == "c0" else r for r in rows[1:]],
            "missing column": [r[:-1] for r in rows],
        }
        for name, rr in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as t:
                d = Path(t)
                shutil.copy(exp / "folds.json", d)
                shutil.copy(exp / "export_meta.json", d)
                with open(d / "candidates.csv", "w", newline="") as fh:
                    csv.writer(fh).writerows(rr)
                with self.assertRaises(P1C.Phase1CError):
                    P1C.load_export(np, d)
        folds = json.loads((exp / "folds.json").read_text())
        del folds["outer"]["n0"]
        (exp / "folds.json").write_text(json.dumps(folds))
        with self.assertRaises(P1C.Phase1CError):
            P1C.load_export(np, exp)

    def test_shuffled_rows_same_arrays(self):
        exp = write_export(Path(self.tmp.name) / "e", random_mentions(3, 8))
        D1 = P1C.load_export(np, exp)
        rows = list(csv.reader(open(exp / "candidates.csv")))
        body = rows[1:]
        random.Random(1).shuffle(body)
        with open(exp / "candidates.csv", "w", newline="") as fh:
            csv.writer(fh).writerows([rows[0]] + body)
        D2 = P1C.load_export(np, exp)
        self.assertEqual(D1["ids"], D2["ids"])
        self.assertTrue((D1["codes"] == D2["codes"]).all())
        for s in P1C.SOURCES:
            self.assertTrue((D1["ranks"][s] == D2["ranks"][s]).all())


class TestAgreement(unittest.TestCase):
    def test_classify(self):
        cases = [
            (["a", "a", "a"], 3, ("3", "unanimous", "a")),
            (["a", "a", "b"], 3, ("2-1", "strict majority", "a")),
            (["a", "b", "c"], 3, ("1-1-1", "no agreement", "")),
            (["a", "a"], 3, ("2 +1 abstain", "unanimous", "a")),
            (["a", "b"], 3, ("1-1 +1 abstain", "no agreement", "")),
            (["a"], 3, ("1 +2 abstain", "single voter", "")),
            ([], 3, ("0 votes +3 abstain", "no votes", "")),
            (["a", "a", "b", "b"], 4, ("2-2", "tie", "")),
            (["a", "a", "b", "c"], 4, ("2-1-1", "unique plurality", "a")),
            (["a", "a", "a", "b"], 4, ("3-1", "strict majority", "a")),
            (["a", "b", "c", "d"], 4, ("1-1-1-1", "no agreement", "")),
            (["a", "a", "b"], 4, ("2-1 +1 abstain", "strict majority", "a")),
        ]
        for votes, k, want in cases:
            with self.subTest(votes):
                self.assertEqual(P1C.classify_votes(votes, k), want)

    def test_legacy_rule_takes_rrf_in_2_2(self):
        pc = {"rrf": np.array(["x"], dtype=object), "csv": np.array(["y"], dtype=object),
              "fsn": np.array(["x"], dtype=object), "syn": np.array(["y"], dtype=object)}
        leg = P1C.legacy_agreement(pc, np.array(["z"], dtype=object), np.array(["y"], dtype=object))
        self.assertEqual(leg["2 of 4 agree (best)"]["errors_majority_is_reference"], 0)   # RRF's x, not y
        pc["rrf"], pc["fsn"] = np.array(["y"], dtype=object), np.array(["y"], dtype=object)
        pc["csv"], pc["syn"] = np.array(["x"], dtype=object), np.array(["x"], dtype=object)
        leg = P1C.legacy_agreement(pc, np.array(["z"], dtype=object), np.array(["y"], dtype=object))
        self.assertEqual(leg["2 of 4 agree (best)"]["errors_majority_is_reference"], 1)
        rows, pm = P1C.agreement_tables(np, pc, np.array(["z"], dtype=object), np.array(["y"], dtype=object), 5)
        self.assertEqual(pm["S4"][0][1], "tie")                   # the new rule never picks a side

    def test_fsn_syn_policy(self):
        o = lambda *v: np.array(v, dtype=object)        # noqa: E731
        drex = o("d", "d", "d", "d", "d", "d", "d", "d")
        gold = o("d", "g", "d", "g", "g", "d", "g", "d")
        pc = {"fsn": o("d", "g", "d", "x", "x", "", "g", ""), "syn": o("d", "g", "x", "d", "y", "d", "", "")}
        rows, right = P1C.fsn_syn_policy(np, pc, drex, gold, 5)
        got = {r["configuration"]: r["n"] for r in rows[:-1]}
        self.assertEqual(got, {"agree with Drex": 1, "agree against Drex": 1, "disagree, only FSN matches Drex": 1,
                               "disagree, only SYN matches Drex": 1, "disagree, neither matches Drex": 1,
                               "FSN abstains": 1, "SYN abstains": 1, "both abstain": 1})
        tot = rows[-1]
        self.assertEqual((tot["fixes"], tot["breaks"], tot["net"]), (1, 0, 1))   # only 'agree against Drex' changes
        self.assertEqual(int(right.sum()), int((drex == gold).sum()) + 1)


class TestBinsAndRates(unittest.TestCase):
    def test_band_boundaries(self):
        p1 = np.array([0.0, 0.4999, 0.5, 0.7, 0.9, 0.97, 1.0])
        got = []
        for lab, lo, hi, last in P1C.conf_bands():
            got.append([int(x) for x in P1C.band_of(p1, lo, hi, last)])
        self.assertEqual(np.array(got).sum(axis=0).tolist(), [1] * 7)          # each value in exactly one band
        self.assertEqual([lab for lab, *_ in P1C.conf_bands()][-1], "[0.97,1.00]")
        self.assertEqual(got[-1], [0, 0, 0, 0, 0, 1, 1])                       # 0.97 and 1.0 in the top band
        m = np.array([0.0, 0.05, 0.0999, 0.1, 0.6, 1.0])
        bins = [[int(x) for x in P1C.band_of(m, lo, hi, last)] for lab, lo, hi, last in P1C.margin_bins()]
        self.assertEqual(np.array(bins).sum(axis=0).tolist(), [1] * 6)
        self.assertEqual(bins[0], [1, 0, 0, 0, 0, 0])                           # ties at zero stay in the first bin
        self.assertEqual(bins[-1], [0, 0, 0, 0, 1, 1])

    def test_quantile_ties(self):
        x = np.array([0.0] * 6 + [0.1, 0.2, 0.3, 0.3])
        idx, edges, merged = P1C.quantile_bins(np, x, [0, .2, .4, .6, .8, 1])
        self.assertGreater(merged, 0)
        self.assertEqual(len(set(idx[:6].tolist())), 1)                         # tied values share a bin
        idx2, edges2, merged2 = P1C.quantile_bins(np, x[::-1].copy(), [0, .2, .4, .6, .8, 1])
        self.assertEqual(edges, edges2)                                          # independent of order
        idx, edges, merged = P1C.quantile_bins(np, np.full(5, 0.2), [0, 1 / 3, 2 / 3, 1])
        self.assertEqual((idx.tolist(), len(edges), merged), ([0] * 5, 1, 3))

    def test_empty_denominators(self):
        o = lambda *v: np.array(v, dtype=object)        # noqa: E731
        drex, gold, pc = o("a", "b"), o("x", "y"), o("", "")
        right = drex == gold
        cm = P1C.cell_masks(drex, gold, pc)
        r = P1C.complement_row(cm, right, np.array([0, 0]), 5, np.ones(2, bool))
        self.assertEqual((r["availability"], r["accuracy_when_available"], r["fixes_per_break"],
                          r["od_per_drex_correct"], r["os_per_reachable_error"]), (0.0, None, None, None, None))
        r = P1C.complement_row(cm, right, np.array([0, 0]), 5, np.zeros(2, bool))
        self.assertEqual((r["n"], r["availability"], r["fallback_gain_pp"]), (0, None, None))


class TestControlsAndInvariants(unittest.TestCase):
    def test_random_expectations_bruteforce(self):
        with tempfile.TemporaryDirectory() as t:
            D = load(t, random_mentions(11, 4))
        P = prefs(D, (5,))
        K = 5
        rows = {(r["source"], r["control"]): r for r in P1C.controls(np, D, P, K)}
        drex, gold, right = D["codes"][:, 0], D["gold"], D["drex_right"]
        for s in P1C.SOURCES:
            pc = P[K]["code"][s]
            uf = ub = mf = mb = 0.0
            for i in range(D["n"]):
                if not pc[i]:
                    continue
                pool = list(D["codes"][i, :K])
                for c in pool:                                   # uniform over the pool
                    uf += (not right[i] and c == gold[i]) / K
                    ub += (right[i] and c != gold[i]) / K
                if pc[i] != drex[i]:                             # uniform over the K-1 alternatives to Drex
                    for c in pool[1:]:
                        mf += (not right[i] and c == gold[i]) / (K - 1)
                        mb += (right[i] and c != gold[i]) / (K - 1)
            u = rows[(P1C.LABEL[s], "uniform random within K when the source votes")]
            m = rows[(P1C.LABEL[s], "disagreement-matched random (K-1 alternatives)")]
            self.assertAlmostEqual(u["expected_fixes"], round(uf, 4), places=4)
            self.assertAlmostEqual(u["expected_breaks"], round(ub, 4), places=4)
            self.assertAlmostEqual(m["expected_fixes"], round(mf, 4), places=4)
            self.assertAlmostEqual(m["expected_breaks"], round(mb, 4), places=4)

    def test_k_invariant_checker(self):
        g = np.array([2, 8, 15])
        none = np.zeros(3, bool)
        P1C.check_k_invariants(np.array([1, -1, 2]), np.array([1, 7, 2]), 5, 20, np.array([False, True, False]), g)
        with self.assertRaises(P1C.Phase1CError):           # available -> abstention
            P1C.check_k_invariants(np.array([1, 2, 2]), np.array([1, -1, 2]), 5, 20, none, g)
        with self.assertRaises(P1C.Phase1CError):           # changed to an old rank
            P1C.check_k_invariants(np.array([1, 2, 2]), np.array([3, 2, 2]), 5, 20, none, g)
        with self.assertRaises(P1C.Phase1CError):           # gained with the reference outside the added ranks
            P1C.check_k_invariants(np.array([1, 2, 2]), np.array([1, 2, 2]), 5, 20, np.array([True, False, False]), g)


class TestGradedSupport(unittest.TestCase):
    def test_categories_and_delta(self):
        base = m1_m6()[:1]
        ms = []
        # gold at Drex rank 3 in all; Drex pick (rank 1) wrong
        specs = {"first": ([10, 501, 2, 501, 501], 2, 10),        # gold best in pool
                 "above_not_first": ([10, 1, 4, 501, 501], 4, 10),  # another candidate is better
                 "below": ([10, 501, 501, 501, 501], 501, 10),    # gold missing, pick present
                 "both_missing": ([501, 501, 501, 501, 3], 501, 501),
                 "only_gold": ([501, 501, 7, 501, 501], 7, 501)}
        for k, (name, (syn5, rg, rp)) in enumerate(specs.items()):
            m = json.loads(json.dumps(base[0]))
            m["case_id"], m["note"] = f"g{k}", f"n{k}"
            m["codes"] = [f"G{k}-{x}" for x in LETTERS]
            m["gold"], m["gold_rank"] = m["codes"][2], 3
            m["ranks"]["syn"] = syn5 + list(range(100, 115))
            ms.append(m)
        with tempfile.TemporaryDirectory() as t:
            D = load(t, ms)
        P = prefs(D, (5,))
        rows, counts = P1C.graded_support(np, D, P, 5, [("all", np.ones(D["n"], bool))])
        syn = {r["convention"]: r for r in rows if r["source"] == "SYN"}
        b = syn["both present"]
        c = syn["rank-501 convention (both-missing kept apart)"]
        self.assertEqual((b["eligible"], b["both_present"], b["only_gold_present"], b["only_drex_pick_present"],
                          b["both_missing"]), (5, 2, 1, 1, 1))
        self.assertEqual((b["compared"], b["gold_first_in_pool"], b["gold_above_drex_pick"],
                          b["gold_above_pick_below_another"]), (2, 1, 2, 1))
        self.assertEqual((c["compared"], c["gold_first_in_pool"], c["gold_above_drex_pick"], c["gold_below_drex_pick"],
                          c["genuine_ties"]), (4, 2, 3, 1, 0))
        exp = sorted([1 / np.sqrt(2) - 1 / np.sqrt(10), 1 / np.sqrt(4) - 1 / np.sqrt(10),
                      1 / np.sqrt(501) - 1 / np.sqrt(10), 1 / np.sqrt(7) - 1 / np.sqrt(501)])
        self.assertAlmostEqual(c["delta_median"], round(float(np.median(exp)), 6), places=6)
        self.assertAlmostEqual(c["delta_share_positive"], 0.75)


class TestRankingAndBootstrap(unittest.TestCase):
    def test_mrr_and_beyond_k(self):
        with tempfile.TemporaryDirectory() as t:
            D = load(t, m1_m6())
        D["drex_right"] = D["codes"][:, 0] == D["gold"]
        # fictional saved R1 at K = 5: M1 fixed (rank 1), M4's reference to rank 2, others as Drex
        nr = D["g_rank"].copy()
        nr[0], nr[3] = 1, 2
        nr[1] = 2                                                   # M2 broken: reference moved to rank 2
        pick = D["codes"][:, 0].copy()
        pick[0], pick[1] = D["gold"][0], D["codes"][1, 1]
        F = {"picks": {("R1", 5): pick}, "new_rank": {("R1", 5): nr}}
        rows, r0_rows, gaps = P1C.ranking_metrics(np, D, F, [5])
        self.assertEqual(r0_rows, [])
        r1 = next(r for r in rows if r["method"] == "R1")
        self.assertAlmostEqual(r1["mrr"], np.mean([1, 1 / 2, 1 / 8, 1 / 2, 1, 1 / 2]))
        self.assertEqual((r1["hit@1"], r1["hit@3"], r1["hit@10"], r1["fixes"], r1["breaks"]), (2, 5, 6, 1, 1))
        self.assertIn("R0 K5: no saved out-of-fold picks (not refitted)", gaps)
        nr_bad = nr.copy()
        nr_bad[2] = 4                                               # beyond K must keep Drex's rank (8)
        with self.assertRaises(P1C.Phase1CError):
            P1C.ranking_metrics(np, D, {"picks": {("R1", 5): pick}, "new_rank": {("R1", 5): nr_bad}}, [5])

    def test_bootstrap_matches_phase1b_and_drops_best_note(self):
        rng = np.random.default_rng(5)
        group = [f"n{int(x)}" for x in rng.integers(0, 9, 60)]          # repeated notes
        delta = rng.integers(-1, 2, 60)
        mine = P1C.Boot(np, group).stats(delta)
        legacy = P1B.Boot(np, group).stats(delta)
        self.assertAlmostEqual(mine["ci_low_pp"], legacy["ci_pp"][0], delta=0.006)   # legacy rounds to 2 dp
        self.assertAlmostEqual(mine["ci_high_pp"], legacy["ci_pp"][1], delta=0.006)
        self.assertEqual(mine["net_without_best_note"], legacy["net_without_best_group"])
        net_g = collections.Counter()
        size = collections.Counter(group)
        for g, d in zip(group, delta):
            net_g[g] += int(d)
        best = max(sorted(net_g), key=lambda g: net_g[g])
        self.assertAlmostEqual(mine["pp_without_best_note"],
                               round(100 * (sum(net_g.values()) - net_g[best]) / (60 - size[best]), 4), places=4)
        b = P1C.Boot(np, group)
        self.assertIs(b.draws, b.draws)                                 # one set of draws for every comparison
        self.assertTrue((P1C.Boot(np, group).draws == b.draws).all())   # deterministic


class TestOriginalListChecks(unittest.TestCase):
    """The opt-in original-file checks, on fictional lists passed in memory (the file loader is not run here)."""

    def test_duplicates_normalisation_and_beyond_top20(self):
        ms = m1_m6()
        ms[0]["ranks"]["csv"][4] = 501                  # M1-e: the CSV list holds it only as 'm1-e' (case differs)
        ms[2]["gold_rank"] = 40                         # M3: reference beyond Drex's top 20
        ms[2]["gold"] = "M3-zz"
        with tempfile.TemporaryDirectory() as t:
            D = load(t, ms)
        D["drex_right"] = D["codes"][:, 0] == D["gold"]
        lists = {}
        for i, c in enumerate(D["ids"]):
            per = {}
            for s in P1C.SOURCES:
                length = 255 if s == "rrf" else 500
                lst = [f"F{i}-{s}-{j}" for j in range(length)]          # fictional filler codes
                for j, code in enumerate(D["codes"][i]):
                    r = int(D["ranks"][s][i, j])
                    if r <= P1C.VALID_MAX[s]:
                        lst[r - 1] = code
                per[s] = lst
            lists[c] = per
        lists[D["ids"][0]]["csv"][450] = "m1-e"                         # matches only after normalisation
        lists[D["ids"][1]]["syn"][499] = lists[D["ids"][1]]["syn"][498]  # a duplicated filler entry
        lists[D["ids"][2]]["fsn"][6] = "M3-zz"                           # raw support for the far reference
        rows, beyond = P1C.original_list_checks(np, D, lists, [5, 20])
        by = {r["source"]: r for r in rows}
        self.assertEqual(by["CSV"]["candidate_codes_matching_only_after_normalisation"], 1)
        self.assertEqual((by["SYN"]["mentions_with_duplicate_codes"], by["SYN"]["duplicate_entries"]), (1, 1))
        self.assertEqual(sum(r["candidate_rank_mismatches_vs_export"] for r in rows), 0)
        self.assertEqual(by["RRF"]["unrestricted_own_top1_correct"], 2)  # RRF list starts with Drex's pick: M2, M5
        fb = {r["source"]: r for r in beyond}
        self.assertEqual((fb["FSN"]["drex_errors_gold_outside_top20"], fb["FSN"]["gold_source_rank_1-10"]), (1, 1))
        self.assertEqual(fb["SYN"]["gold_source_rank_absent"], 1)
        lists[D["ids"][3]]["syn"][0], lists[D["ids"][3]]["syn"][5] = lists[D["ids"][3]]["syn"][5], lists[D["ids"][3]]["syn"][0]
        with self.assertRaises(P1C.Phase1CError):                        # ranks no longer match the export
            P1C.original_list_checks(np, D, lists, [5, 20])


class TestR1Group3(unittest.TestCase):
    def test_r1_fixes_where_no_source_prefers_gold(self):
        """Simulated: gold at Drex rank 3, no source ranks it first in the pool, the saved R1 pick is gold."""
        m = m1_m6()[0]
        m["codes"] = [f"Z-{x}" for x in LETTERS]
        m["gold"], m["gold_rank"] = m["codes"][2], 3
        m["ranks"] = {"rrf": list(range(1, 21)), "csv": [501] * 20, "fsn": [2, 1] + [501] * 18,
                      "syn": [1, 501, 9] + [501] * 17}
        with tempfile.TemporaryDirectory() as t:
            D = load(t, [m])
        P = prefs(D, (5,))
        g = P1C.four_groups(np, P[5]["code"], D["codes"][:, 0], D["gold"], D["g_rank"], 5, P1C.SOURCES)
        self.assertEqual([int(x.sum()) for x in g], [0, 0, 1, 0])
        rows = P1C.group_rows(np, g, 5, "S4", np.array([m["gold"]], dtype=object), D["gold"])
        self.assertEqual((rows[2]["n"], rows[2]["r1_fixes"]), (1, 1))


# ----------------------------------------------------------------------------------------------------------------------
# end to end (fictional export + legacy fit + legacy Phase 1B functions)
# ----------------------------------------------------------------------------------------------------------------------
def fictional_lists(mentions, seed=11):
    """Original-style lists for each fictional mention: the fused list as shown (255 codes, RRF rank = position) and the
    raw 500-code lists, consistent with the export's ranks; invented filler codes elsewhere. A reference outside the
    top 20 is placed in the shown list (if Drex ranked it) and sometimes first in a raw list."""
    rng = random.Random(seed)
    out = {}
    for k, m in enumerate(mentions):
        per = {}
        for s in P1C.SOURCES:
            length = 255 if s == "rrf" else 500
            lst = [f"X{k}-{s}-{j}" for j in range(length)]
            for j, code in enumerate(m["codes"]):
                r = int(m["ranks"][s][j])
                if r <= P1C.VALID_MAX[s]:
                    lst[r - 1] = code
            free = [j for j in range(length) if lst[j] not in m["codes"]]
            far = m["gold_rank"] == 0 or m["gold_rank"] > 20
            if far and s == "rrf" and m["gold_rank"] > 20:
                lst[rng.choice(free)] = m["gold"]
            elif far and s != "rrf" and rng.random() < 0.5:
                lst[0 if 0 in free and rng.random() < 0.5 else rng.choice(free)] = m["gold"]
            per[s] = lst
        out[m["case_id"]] = per
    return out


def write_original_files(root, mentions, lists):
    """Fictional files in the schemas ihca_audit.load_run and ihca_phase1c.load_original_lists read: a run folder with
    requests.jsonl, build_meta.json and predictions_DREX.jsonl, plus the entity file named by build_meta['src']. A decoy
    request of another order and an error prediction must be ignored. Returns the export_meta keys pointing at them."""
    run = Path(root) / "fictional_run"
    run.mkdir(parents=True)
    src = Path(root) / "fictional_entities.json"
    reqs, preds, ents = [], [], []
    for i, m in enumerate(mentions):
        c = m["case_id"]
        reqs.append({"request_id": f"r{i}", "entity_id": c, "source": "rrf_csv+fsn+syn", "order": "original",
                     "codes": lists[c]["rrf"], "gt_code": m["gold"]})
        preds.append({"request_id": f"r{i}", "status": "ok", "probabilities": {}})
        ents.append({"entity_id": c, "rankings": {P1C.RAW_LIST[s]: lists[c][s] for s in P1C.UNFUSED}})
    reqs.append({"request_id": "decoy", "entity_id": mentions[0]["case_id"], "source": "rrf_csv+fsn+syn",
                 "order": "reversed", "codes": ["DECOY"], "gt_code": "DECOY"})
    preds.append({"request_id": "r0", "status": "error", "failure_class": "fictional"})
    (run / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    (run / "predictions_DREX.jsonl").write_text("".join(json.dumps(r) + "\n" for r in preds))
    src.write_text(json.dumps(ents))
    (run / "build_meta.json").write_text(json.dumps({"src": str(src)}))
    return {"win_run": str(run), "win_requests_sha256": P1C.sha256(run / "requests.jsonl"),
            "win_predictions_sha256": P1C.sha256(run / "predictions_DREX.jsonl"), "src_sha256": P1C.sha256(src)}


def build_phase1b(exp, fit_dir, mentions, lists):
    """Phase 1B residual_mentions.csv and summary sections produced by ihca_phase1b.py's own functions."""
    ids = sorted(m["case_id"] for m in mentions)
    by = {m["case_id"]: m for m in mentions}
    ms = [by[c] for c in ids]
    n = len(ms)
    folds = json.loads((exp / "folds.json").read_text())
    full = []
    for m in ms:
        lst = list(m["codes"])
        if m["gold_rank"] > 20:
            lst += [f"{m['case_id']}-fill{j}" for j in range(21, m["gold_rank"])] + [m["gold"]]
        full.append(lst)
    srank = [{s: {c: r for c, r in zip(m["codes"], m["ranks"][s]) if r <= (255 if s == "rrf" else 500)}
              for s in P1C.SOURCES} for m in ms]
    D = {"n": n, "ids": ids, "gold": np.array([m["gold"] for m in ms]), "codes20": np.array([m["codes"] for m in ms]),
         "g_rank": np.array([m["gold_rank"] for m in ms]), "srank": srank, "chapter": lambda c: c[0],
         "group": [m["note"] for m in ms], "batch": np.array(["b1"] * n), "folds": folds,
         "p1": np.array([m["p"][0] for m in ms]), "changed": np.array([m.get("changed", 0) for m in ms]),
         "g_unspec": np.zeros(n, int), "repeat": np.ones(n, int), "repeat_note": np.ones(n, int),
         "span_repeat": np.zeros(n, int), "full": full, "note_chars": {}, "ent_key": [f"e{i}" for i in range(n)],
         "own1": [{"rrf": lists[c]["rrf"][0], **{s: (lists[c][s] or [None])[0] for s in P1C.UNFUSED}} for c in ids]}
    oof = collections.defaultdict(dict)
    with open(fit_dir / "oof_mentions.csv") as fh:
        for r in csv.DictReader(fh):
            oof[(r["model"], int(r["K"]))][r["case_id"]] = r
    cand = collections.defaultdict(list)
    with open(fit_dir / "oof_candidates.csv") as fh:
        for r in csv.DictReader(fh):
            cand[(r["model"], int(r["K"]), r["case_id"])].append(r)
    fits = {}
    for name, (model, K) in P1B.PHASE1.items():
        new = np.array([oof[(model, K)][c]["new_pick"] for c in ids])
        nr = np.array([int(oof[(model, K)][c]["gold_rank_after"]) for c in ids])
        ranked = []
        for i, c in enumerate(ids):
            rr = sorted(cand[(model, K, c)], key=lambda r: int(r["new_rank"]))
            ranked.append([r["code"] for r in rr] + full[i][K:])
        pick = np.array([list(D["codes20"][i]).index(new[i]) for i in range(n)])
        fits[name] = {"new": new, "new_rank": nr, "K": K, "ranked": ranked, "pick": pick}
    out = exp / "phase1b_20000101T000000Z"
    out.mkdir()
    S = {"residual": P1B.section_residual(np, D, fits, out), "oracle": P1B.section_oracle(np, D, fits),
         "fold0": P1B.section_fold0(np, D, fits)}
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return out


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.mentions = random_mentions(seed=7, n_notes=30)
        notes = collections.Counter(m["note"] for m in cls.mentions)
        outer = R.group_folds(dict(notes), R.N_OUTER)
        inner = {str(f): R.group_folds({g: k for g, k in notes.items() if outer[g] != f}, R.N_INNER) for f in range(5)}
        folds = {"rule": "fictional", "outer": outer, "inner": inner,
                 "mentions_per_outer_fold": [sum(k for g, k in notes.items() if outer[g] == f) for f in range(5)]}
        cls.lists = fictional_lists(cls.mentions)
        cls.orig_meta = write_original_files(cls.root / "original", cls.mentions, cls.lists)
        cls.exp = write_export(cls.root / "ihca_ranker_fictional", cls.mentions, folds=folds, meta_extra=cls.orig_meta)
        r = subprocess.run([sys.executable, str(HERE / "ihca_ranker.py"), "fit", "--export-dir", str(cls.exp),
                            "--ks", "3,5,10,20", "--exploratory"], capture_output=True, text=True, cwd=HERE)
        if r.returncode:
            raise RuntimeError("legacy fit on fictional data failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        cls.fit_dir = next(cls.exp.glob("fit_*"))
        cls.p1b_dir = build_phase1b(cls.exp, cls.fit_dir, cls.mentions, cls.lists)
        cls.out, cls.R = P1C.run(P1C.parse(["--export-dir", str(cls.exp), "--out-dir", str(cls.root / "out1")]), np)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_parity_all_pass(self):
        par = self.R["parity"]
        self.assertEqual(par.failures, [])
        passed = [x for x in par.items if x["ok"]]
        kinds = collections.Counter(x["kind"] for x in passed)
        self.assertGreaterEqual(kinds["phase1b"], 30)
        self.assertGreaterEqual(kinds["phase1"], 80)
        self.assertGreaterEqual(kinds["export_meta"], 7)
        self.assertGreaterEqual(kinds["internal"], 60)
        skipped = [(x["kind"], x["check"], x["note"]) for x in par.items if x["ok"] is None]
        self.assertEqual(skipped, [("original", f"{s} unrestricted own top-1: measured vs Phase 1B reconstruction",
                                    "pending --original-checks") for s in ("RRF", "CSV", "FSN", "SYN")])
        for s in ("RRF", "CSV", "FSN", "SYN"):
            self.assertIn({"kind": "phase1b", "check": f"{s} own top-1 reconstruction is exact (integer per fold)",
                           "expected": True, "actual": True, "ok": True}, par.items)

    def test_outputs_and_no_ids(self):
        files = sorted(p.name for p in self.out.iterdir())
        for f in ("summary.json", "report.md", "report_appendix.md", "p1c_A_complementarity.csv", "p1c_controls.csv",
                  "p1c_bootstrap.csv", "p1c_F_groups_vs_R1.csv", "p1c_H_ranking.csv", "p1c_I_graded_support.csv", "server_only"):
            self.assertIn(f, files)
        ids = {m["case_id"] for m in self.mentions} | {m["note"] for m in self.mentions}
        for p in self.out.iterdir():
            if p.is_file():
                text = p.read_text()
                leaked = [x for x in ids if x in text]
                self.assertEqual(leaked, [], p.name)
        self.assertTrue((self.out / "server_only" / "p1c_mentions.csv").is_file())
        prov = json.loads((self.out / "summary.json").read_text())["provenance"]
        for k in ("git", "script_sha256", "inputs_sha256", "options", "numpy", "python"):
            self.assertIn(k, prov)

    def test_invariants(self):
        T = self.R["tables"]
        n = self.R["D"]["n"]
        for r in T["A_complementarity"]:
            self.assertEqual(r["BC"] + r["OD"] + r["OS"] + r["BW_same"] + r["BW_diff"] + r["NP_plus"] + r["NP_minus"], n)
            if r["source"] == "RRF":
                self.assertEqual(r["availability"], 1.0)
        for K in self.R["ks"]:
            for st in ("S3", "S4"):
                g = [r for r in T["F_groups_vs_R1"] if r["K"] == K and r["set"] == st]
                self.assertEqual(sum(r["n"] for r in g), n)
                self.assertEqual(g[3]["r1_correct"], 0)
        for K in self.R["ks"]:
            for s in ("SYN", "CSV"):
                rows = [r for r in T["B_confidence"] if r["K"] == K and r["source"] == s]
                self.assertEqual(sum(r["n"] for r in rows), n)
                rows = [r for r in T["C_margin"] if r["K"] == K and r["source"] == s]
                self.assertEqual(sum(r["n"] for r in rows), n)
                rows = [r for r in T["C_margin_quintiles"] if r["K"] == K and r["source"] == s]
                self.assertEqual(sum(r["n"] for r in rows), n)
        abst = [r for r in T["A_complementarity"] if r["source"] == "CSV" and r["K"] == 5][0]
        self.assertGreater(abst["NP_plus"] + abst["NP_minus"], 0)        # the fixture has CSV abstentions

    def test_shuffled_rows_same_tables(self):
        copy = self.root / "shuffled"
        shutil.copytree(self.exp, copy)
        rows = list(csv.reader(open(copy / "candidates.csv")))
        body = rows[1:]
        random.Random(2).shuffle(body)
        with open(copy / "candidates.csv", "w", newline="") as fh:
            csv.writer(fh).writerows([rows[0]] + body)
        _, R2 = P1C.run(P1C.parse(["--export-dir", str(copy), "--out-dir", str(self.root / "out_shuf")]), np)
        a = json.dumps(self.R["tables"], default=P1C.jsonable, sort_keys=True)
        b = json.dumps(R2["tables"], default=P1C.jsonable, sort_keys=True)
        self.assertEqual(a, b)

    def test_mismatch_stops_without_report(self):
        copy = self.root / "broken"
        shutil.copytree(self.exp, copy)
        p1b = next(copy.glob("phase1b_*"))
        rows = list(csv.DictReader(open(p1b / "residual_mentions.csv")))
        hdr = list(rows[0])
        j = next(k for k, r in enumerate(rows) if r["pref5_syn"])
        rows[j]["pref5_syn"] = "Q-not-a-candidate"
        with open(p1b / "residual_mentions.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, hdr)
            w.writeheader()
            w.writerows(rows)
        out = self.root / "out_broken"
        with self.assertRaises(P1C.Phase1CError):
            P1C.run(P1C.parse(["--export-dir", str(copy), "--out-dir", str(out)]), np)
        self.assertTrue((out / "parity_failures.json").is_file())
        self.assertFalse((out / "report.md").exists())
        self.assertFalse((out / "report_appendix.md").exists())
        fails = json.loads((out / "parity_failures.json").read_text())["failures"]
        self.assertEqual([f["check"] for f in fails], ["per-mention SYN preference K5: mismatches"])

    def test_non_empty_output_refused(self):
        with self.assertRaises(P1C.Phase1CError):
            P1C.run(P1C.parse(["--export-dir", str(self.exp), "--out-dir", str(self.out)]), np)

    def test_historical_profile_is_separate(self):
        out = self.root / "out_hist"
        with self.assertRaises(P1C.Phase1CError):        # fictional data cannot match IH-CA history
            P1C.run(P1C.parse(["--export-dir", str(self.exp), "--out-dir", str(out), "--validate-historical"]), np)
        fails = json.loads((out / "parity_failures.json").read_text())["failures"]
        self.assertTrue(fails and all(f["kind"] == "historical IH-CA" for f in fails))
        R2 = P1C.compute(np, P1C.parse(["--export-dir", str(self.exp), "--validate-historical"]))
        a = json.dumps(self.R["tables"], default=P1C.jsonable, sort_keys=True)
        b = json.dumps(R2["tables"], default=P1C.jsonable, sort_keys=True)
        self.assertEqual(a, b)                            # expectations never change a calculation

    def test_analysis_i_coverage(self):
        """Both populations (all reachable errors; group 3), every requested measure, split by R1 corrected / wrong."""
        T = self.R["tables"]
        need = ["eligible", "both_present", "only_gold_present", "only_drex_pick_present", "both_missing", "compared",
                "gold_first_in_pool", "gold_above_drex_pick", "gold_above_pick_below_another", "gold_below_drex_pick",
                "genuine_ties"]
        need += [f"delta_{k}" for k in ("n", "mean", "median", "q1", "q3", "iqr", "share_positive", "share_negative",
                                        "share_zero")]
        hdr = next(csv.reader(open(self.out / "p1c_I_graded_support.csv")))
        self.assertEqual(hdr[:4], ["K", "subset", "source", "eligible"])
        for c in need + ["convention"]:
            self.assertIn(c, hdr)
        hdr = next(csv.reader(open(self.out / "p1c_I_unfused_counts.csv")))
        self.assertEqual(hdr, ["K", "subset", "unfused_sources_available", "unfused_sources_favouring_gold", "n", "of"])
        for K in self.R["ks"]:
            subsets = {r["subset"] for r in T["I_graded_support"] if r["K"] == K}
            for base in ("reachable errors", "group 3 (four sources),", "group 3 (three unfused),"):
                self.assertIn(f"{base} R1 corrected", subsets)
                self.assertIn(f"{base} R1 left wrong", subsets)
            self.assertTrue({"all reachable Drex errors", "group 3 (four sources)", "group 3 (three unfused)"} <= subsets)
            for st, gname, named in (("S4", "group 3 (four sources)", P1C.SOURCES),
                                     ("S3", "group 3 (three unfused)", P1C.UNFUSED)):
                g3 = next(r for r in T["F_groups_vs_R1"] if r["K"] == K and r["set"] == st and r["group"].startswith("3"))
                rows = [r for r in T["I_graded_support"] if r["K"] == K and r["subset"] == gname]
                self.assertEqual({r["eligible"] for r in rows}, {g3["n"]})
                self.assertEqual(sum(r["gold_first_in_pool"] for r in rows if r["source"] in
                                     {P1C.LABEL[s] for s in named}), 0)
                corr = next(r for r in T["I_graded_support"] if r["K"] == K and r["subset"] == f"{gname}, R1 corrected")
                self.assertEqual(corr["eligible"], g3["r1_fixes"])
                for r in rows:
                    self.assertEqual(r["both_present"] + r["only_gold_present"] + r["only_drex_pick_present"]
                                     + r["both_missing"], r["eligible"])
                    self.assertEqual(r["gold_above_drex_pick"] + r["gold_below_drex_pick"] + r["genuine_ties"],
                                     r["compared"])        # both-missing rows are outside 'compared' in both conventions
                cnt = [r for r in T["I_unfused_counts"] if r["K"] == K and r["subset"] == gname
                       and r["unfused_sources_available"] != "RRF"]
                self.assertEqual(sum(r["n"] for r in cnt), g3["n"])
            allr = [r for r in T["I_graded_support"] if r["K"] == K and r["subset"] == "all reachable Drex errors"]
            reach = next(r for r in T["A_complementarity"] if r["K"] == K)["reachable_errors"]
            self.assertEqual({r["eligible"] for r in allr}, {reach})
        self.assertGreater(sum(r["eligible"] for r in T["I_graded_support"]
                               if r["subset"] == "group 3 (four sources)"), 0)     # the fixture has group 3 cases

    def test_single_baseline_and_internal_identities(self):
        T, par = self.R["tables"], self.R["parity"]
        self.assertEqual([r["method"] for r in T["H_ranking"]].count("Drex"), 1)
        self.assertNotIn("R0", {r["method"] for r in T["H_ranking"]})
        self.assertEqual(len(self.R["R0_rows"]), len(self.R["ks"]))
        checks = {x["check"]: x for x in par.items if x["kind"] == "internal"}
        for K in self.R["ks"]:
            self.assertTrue(checks[f"R0 K{K} MRR equals Drex"]["ok"])
            for lab in ("RRF+CSV+FSN+SYN", "CSV+FSN+SYN"):
                for c in ("R1 fixes in groups 2 + 3 equal R1 fixes", "R1 breaks in group 1 equal R1 breaks",
                          "R1 fixes in group 4", "Drex correct + R1 fixes - R1 breaks = R1 correct"):
                    self.assertTrue(checks[f"K{K} {lab}: {c}"]["ok"])
        # a broken identity is reported, not hidden
        rows = [dict(r) for r in T["F_groups_vs_R1"]]
        g4 = next(r for r in rows if r["K"] == 20 and r["set"] == "S4" and r["group"].startswith("4"))
        g4["r1_fixes"] = 1
        p2 = P1C.Parity()
        P1C.internal_parity(np, self.R["D"], rows, T["H_ranking"], self.R["R0_rows"], T["I_graded_support"],
                            self.R["ks"], p2)
        self.assertEqual({f["check"] for f in p2.failures},
                         {"K20 RRF+CSV+FSN+SYN: R1 fixes in group 4"})

    def test_own_top1_kept_apart(self):
        own = {r["source"]: r for r in self.R["tables"]["A_own_top1"]}
        for s, r in own.items():
            self.assertIsNone(r["unrestricted_own_top1_correct_measured"])
            self.assertTrue(r["phase1b_reconstruction_exact"])
            truth = sum(self.lists[m["case_id"]][next(k for k, v in P1C.LABEL.items() if v == s)][0] == m["gold"]
                        for m in self.mentions)
            self.assertEqual(r["phase1b_reconstructed_correct"], truth)
        B1 = {"summary": {"fold0": {"per_fold": {"0": {"source_own_top1_accuracy": {"csv": 0.3334}}}}}}
        rec = P1C.reconstruct_own_top1(B1, [3], "csv")
        self.assertEqual(rec, (1, False))                         # a rounded fraction is flagged, not trusted
        self.assertEqual(P1C.reconstruct_own_top1({"summary": {}}, [3], "csv"), (None, None))

    def test_original_files_end_to_end(self):
        """--original-checks on fictional files with the original schemas (no real file is read)."""
        out = self.root / "out_orig"
        _, R2 = P1C.run(P1C.parse(["--export-dir", str(self.exp), "--out-dir", str(out), "--original-checks"]), np)
        par = R2["parity"]
        self.assertEqual(par.failures, [])
        self.assertEqual([x for x in par.items if x["ok"] is None], [])
        orig = [x for x in par.items if x["kind"] == "original"]
        self.assertEqual((len(orig), all(x["ok"] for x in orig)), (4, True))
        rows = {r["source"]: r for r in R2["tables"]["original_list_checks"]}
        self.assertEqual(sum(r["candidate_rank_mismatches_vs_export"] for r in rows.values()), 0)
        for r in R2["tables"]["A_own_top1"]:
            self.assertEqual(r["unrestricted_own_top1_correct_measured"], r["phase1b_reconstructed_correct"])
            self.assertEqual(r["unrestricted_own_top1_correct_measured"], rows[r["source"]]["unrestricted_own_top1_correct"])
        far = [m for m in self.mentions if m["gold_rank"] == 0 or m["gold_rank"] > 20]
        beyond = {r["source"]: r for r in R2["tables"]["original_gold_beyond_top20"]}
        self.assertEqual(beyond["FSN"]["drex_errors_gold_outside_top20"], len(far))
        self.assertEqual(beyond["RRF"]["gold_source_rank_absent"], sum(m["gold_rank"] == 0 for m in far))
        self.assertIn("## Original-file checks (opt-in)", (out / "report.md").read_text())
        a = json.dumps({k: v for k, v in self.R["tables"].items() if k != "A_own_top1"}, default=P1C.jsonable, sort_keys=True)
        b = json.dumps({k: v for k, v in R2["tables"].items() if not k.startswith("original") and k != "A_own_top1"},
                       default=P1C.jsonable, sort_keys=True)
        self.assertEqual(a, b)                                    # the opt-in reads never change the pool or tables
        ids = {m["case_id"] for m in self.mentions} | {m["note"] for m in self.mentions}
        for p in out.iterdir():
            if p.is_file():
                self.assertEqual([x for x in ids if x in p.read_text()], [], p.name)

    def test_original_files_changed_or_missing_stop(self):
        D = P1C.load_export(np, self.exp)
        self.assertEqual(len(P1C.load_original_lists(D)), D["n"])
        for key in ("win_requests_sha256", "src_sha256"):
            D2 = dict(D, meta={**D["meta"], key: "0" * 64})
            with self.assertRaises(P1C.Phase1CError):
                P1C.load_original_lists(D2)
        D3 = dict(D, ids=list(D["ids"]) + ["fictional-missing"])
        with self.assertRaises(P1C.Phase1CError):
            P1C.load_original_lists(D3)

    def test_import_has_no_side_effects(self):
        r = subprocess.run([sys.executable, "-c", "import ihca_phase1c"], cwd=HERE, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "", ""))


if __name__ == "__main__":
    unittest.main()
