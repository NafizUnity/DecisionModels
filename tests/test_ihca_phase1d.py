"""Synthetic tests for ihca_phase1d.py (R2-SURF Phase 1D). Fictional data only: every code, note, mention and file
below is invented; no real record, file or path is read.

  python3 -m pytest tests/test_ihca_phase1d.py -q          (from RealData/)
  python3 -m unittest tests.test_ihca_phase1d -v

The end-to-end world builds a fictional export, runs the Phase 1 fit code (ihca_ranker.py fit --exploratory) on it,
builds Phase 1B outputs (residual rows and the K = 5 ablation rows) with the Phase 1B functions themselves and runs
ihca_phase1c2.py on it, so the Phase 1D gate is tested against the real legacy schemas. Those fits are on invented
data only; no real model is refitted. Fixture expectations below are synthetic and kept apart from the real IH-CA
targets in ihca_phase1d.HISTORICAL.
"""
import collections
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ihca_phase1b as P1B  # noqa: E402
import ihca_phase1c as P1C  # noqa: E402
import ihca_phase1c2 as P2  # noqa: E402
import ihca_phase1d as M  # noqa: E402
import ihca_ranker as R  # noqa: E402
from test_ihca_phase1c import build_phase1b, fictional_lists, random_mentions, write_export  # noqa: E402

LET = "ABCDE"


# ----------------------------------------------------------------------------------------------------------------------
# the fictional K = 5 example of the brief
# ----------------------------------------------------------------------------------------------------------------------
def example():
    p = np.array([[0.48, 0.30, 0.08, 0.05, 0.03]])
    ranks = {"rrf": np.array([[1, 3, 2, 9, 14]]), "csv": np.array([[30, 4, 501, 1, 501]]),
             "fsn": np.array([[40, 2, 1, 501, 6]]), "syn": np.array([[25, 3, 2, 501, 1]])}
    return {"p": p, "ranks": ranks, "n": 1}


EX_SCALES = {"L": 2.0, "xd": 0.25, "rrf": 0.25, "csv": 0.20, "fsn": 0.25, "syn": 0.25}


def win(np_, S):
    return LET[M.order_from_scores(np_, S)[0, 0]]


class TestWorkedExample(unittest.TestCase):
    def setUp(self):
        self.D = example()
        self.X = M.prediction_inputs(np, self.D, 5)

    def test_winners(self):
        pos, _ = P1C.preferences(np, self.D["ranks"], 5)
        self.assertEqual({k: LET[v[0]] for k, v in M.fixed_rules(np, pos, 1).items()},
                         {"A0": "A", "A1": "A", "A2": "A", "A3": "A"})
        self.assertEqual(win(np, M.borda(np, self.X)), "B")
        self.assertEqual(win(np, M.rrf60(np, self.X)), "B")
        self.assertEqual(win(np, M.rrf60(np, self.X, within=True)), "B")
        got = {k: win(np, M.fusion(np, self.X, s, 0.5, EX_SCALES)) for k, s in M.SETS_F.items()}
        self.assertEqual(got, {"F4": "B", "F3": "B", "F2": "C"})
        self.assertEqual(win(np, M.fusion(np, self.X, M.SOURCES, 0.5, EX_SCALES, "xd")), "A")
        c4 = [win(np, M.fusion(np, self.X, M.SOURCES, a, EX_SCALES)) for a in M.ALPHAS]
        self.assertEqual(c4, ["A", "A", "A"] + ["B"] * 8)

    def test_scores_at_displayed_precision(self):
        self.assertEqual(list(M.borda(np, self.X)[0]), [8, 11, 9.5, 5, 6.5])
        self.assertEqual([round(v, 5) for v in M.rrf60(np, self.X)[0]], [0.04927, 0.06376, 0.0484, 0.03202, 0.04693])
        self.assertEqual([round(v, 5) for v in M.rrf60(np, self.X, True)[0]], [0.06352, 0.06426, 0.0484, 0.03202, 0.04765])
        f4 = M.fusion(np, self.X, M.SOURCES, 0.5, EX_SCALES)[0]
        self.assertAlmostEqual(f4[1], 0.9424105, places=7)
        self.assertEqual([round(v, 3) for v in f4], [0.61, 0.942, 0.604, 0.087, -0.011])
        self.assertEqual([round(v, 3) for v in M.fusion(np, self.X, M.UNFUSED, 0.5, EX_SCALES)[0][:3]], [0.207, 0.972, 0.544])
        f2 = M.fusion(np, self.X, ("fsn", "syn"), 0.5, EX_SCALES)[0]
        self.assertEqual([round(f2[1], 3), round(f2[2], 3)], [0.983, 1.076])
        self.assertEqual([round(v, 3) for v in M.fusion(np, self.X, M.SOURCES, 0.5, EX_SCALES, "xd")[0][:3]],
                         [2.793, 2.658, 2.39])

    def test_group3_recovery(self):
        pos, _ = P1C.preferences(np, self.D["ranks"], 5)
        codes = np.array([list(LET)], dtype=object)
        pc = P1C.pref_codes(np, codes, pos)
        g = P1C.four_groups(np, pc, codes[:, 0], np.array(["B"], dtype=object), np.array([2]), 5, M.SOURCES)
        self.assertEqual([bool(x[0]) for x in g], [False, False, True, False])

    def test_r1_like_linear_scorer_recovers_g3(self):
        """Researcher correction 1: a valid R1-type scorer can fix a G3 mention. Scored as R1 is (offset log p500 plus
        raw weights on the Phase 1B / Phase 1 features 0-4) with effective log p500 slope 0.25 and raw weights RRF 0.5,
        CSV 0.625, FSN 0.5, SYN 0.5, it picks B although no source ranks B first. Zero R1 G3 fixes is therefore an
        IH-CA observation (a historical target), not an invariant."""
        D = self.D
        num = {"p500": D["p"], "p0": D["p"], "unspecified": np.zeros((1, 5)),
               **{f"{s}_rank": D["ranks"][s].astype(float) for s in M.SOURCES}}
        Db = {"num": num, "codes20": np.array([list(LET)], dtype=object), "gold": np.array(["B"], dtype=object),
              "changed": np.zeros(1)}
        F = P1B.features(np, Db, 5)
        self.assertEqual(P1B.R1_COLS, (0, 1, 2, 3, 4))
        w_raw = np.array([0.25 - 1.0, 0.5, 0.625, 0.5, 0.5])   # feature 0 is log p500, added to the offset (slope 1)
        S = F["off"] + F["X"][:, :, list(P1B.R1_COLS)] @ w_raw
        self.assertTrue(np.allclose(S[0], [0.6096735, 0.9424105, 0.6035976, 0.0874103, -0.0109618], atol=5e-8))
        o = M.order_from_scores(np, S)
        self.assertEqual(LET[o[0, 0]], "B")
        pos, _ = P1C.preferences(np, D["ranks"], 5)
        self.assertNotIn(1, [int(v[0]) for v in pos.values()])  # no source prefers B
        codes = np.array([list(LET)], dtype=object)
        gold = np.array(["B"], dtype=object)
        g = P1C.four_groups(np, P1C.pref_codes(np, codes, pos), codes[:, 0], gold, np.array([2]), 5, M.SOURCES)
        pick = codes[0, o[0, 0]]
        self.assertEqual(int((g[2] & (pick == gold)).sum()), 1)  # one G3 fix

    def test_g3_zero_is_a_historical_target_only(self):
        """historical_checks is the only place 'R1 G3 fixes = 0' is compared, under the historical IH-CA kind."""
        par = P1C.Parity()
        D = {"n": 3, "group": ["a", "a", "b"], "candidate_rows": 60, "g_rank": np.array([1, 2, 0])}
        T4 = [{"method": m, "K": K, "G1_n": 1, "G2_n": 1, "G3_n": 1, "G4_n": 0, "G1_breaks": 0, "G2_fixes": 0,
               "G3_fixes": int(m == "R1"), "G4_fixes": 0} for m in ("A0", "R1") for K in (5, 10, 20)]
        M.historical_checks(np, D, {"T1": [], "T2": [], "T3": [], "T4": T4, "fold_sizes": [1] * 5, "R3_K5": None}, par)
        g3 = [x for x in par.items if "G3" in x["check"]]
        self.assertEqual(len(g3), 3)
        self.assertEqual({x["kind"] for x in g3}, {"historical IH-CA"})
        self.assertTrue(all(x["ok"] is False for x in g3))


# ----------------------------------------------------------------------------------------------------------------------
# scorer units
# ----------------------------------------------------------------------------------------------------------------------
def tiny(p, ranks):
    return M.prediction_inputs(np, {"p": np.array(p, dtype=float), "n": len(p),
                                    "ranks": {s: np.array(ranks[s]) for s in M.SOURCES}}, len(p[0]))


class TestScorerUnits(unittest.TestCase):
    def test_absent_lists_borda_rrf(self):
        X = tiny([[0.5, 0.3, 0.2, 0.1]], {"rrf": [[1, 2, 3, 4]], "csv": [[501] * 4], "fsn": [[7, 501, 501, 2]],
                                          "syn": [[501, 501, 501, 3]]})
        # Drex 3 2 1 0; CSV all absent: (4-0-1)/2 = 1.5 each; FSN m=2: D first? rank 2 -> pos1 (3 pts), A rank 7 -> 2 pts,
        # unranked (4-2-1)/2 = 0.5; SYN m=1: D 3 pts, others (4-1-1)/2 = 1
        self.assertEqual(list(M.borda(np, X)[0]), [3 + 1.5 + 2 + 1, 2 + 1.5 + 0.5 + 1, 1 + 1.5 + 0.5 + 1, 0 + 1.5 + 3 + 3])
        r = M.rrf60(np, X)[0]
        self.assertAlmostEqual(r[1], 1 / 62)
        self.assertAlmostEqual(r[3], 1 / 64 + 1 / 62 + 1 / 63)
        rw = M.rrf60(np, X, within=True)[0]
        self.assertAlmostEqual(rw[0], 1 / 61 + 1 / 62)          # FSN position 2 of 2
        self.assertAlmostEqual(rw[3], 1 / 64 + 1 / 61 + 1 / 61)

    def test_all_missing_source_is_constant_not_renormalised(self):
        X = tiny([[0.5, 0.3, 0.2]], {"rrf": [[2, 1, 3]], "csv": [[501] * 3], "fsn": [[3, 1, 2]], "syn": [[1, 3, 2]]})
        sc = {"L": 1.0, "xd": 1.0, "rrf": 1.0, "csv": 1.0, "fsn": 1.0, "syn": 1.0}
        t4 = M.retrieval_term(np, X, M.SOURCES, sc)[0]
        rest = (X["x"]["rrf"] + X["x"]["fsn"] + X["x"]["syn"])[0] / 4
        diff = t4 - rest
        self.assertTrue(np.allclose(diff, diff[0]))            # constant within the mention
        self.assertAlmostEqual(diff[0], 1 / math.sqrt(501) / 4)
        t3 = M.retrieval_term(np, X, ("rrf", "fsn", "syn"), sc)[0]
        self.assertFalse(np.allclose(t4, t3))                  # dropping and renormalising is a different operation

    def test_ties(self):
        S = np.array([[1.0, 2.0, 2.0, 0.5], [0.3, 0.3 + 1e-15, 0.1, 0.3]])
        o = M.order_from_scores(np, S)
        self.assertEqual(list(o[0]), [1, 2, 0, 3])
        self.assertEqual(list(o[1]), [0, 1, 3, 2])             # float noise below 1e-12 is a tie: earlier Drex rank
        pos, _ = P1C.preferences(np, {"rrf": np.array([[2, 1, 1]]), "csv": np.array([[501, 9, 9]]),
                                      "fsn": np.array([[501] * 3]), "syn": np.array([[4, 4, 501]])}, 3)
        self.assertEqual({s: int(v[0]) for s, v in pos.items()}, {"rrf": 1, "csv": 1, "fsn": -1, "syn": 0})

    def test_rounding_diagnostic(self):
        codes = np.array([list("ABC"), list("ABC")], dtype=object)
        gold = np.array(["B", "A"], dtype=object)
        S = np.array([[1.0, 1.0 + 1e-14, 0.5], [0.9, 0.2, 0.3]])
        o, d = M.rounding_diag(np, S, codes, gold)
        self.assertEqual(list(o[0]), [0, 1, 2])                  # rounded: tie -> earlier Drex rank
        self.assertEqual(d, {"top1_differs": 1, "top1_correctness_differs": 1, "ranking_differs": 1})
        S2 = np.array([[1.0, 0.5 + 1e-14, 0.5], [0.9, 0.2, 0.3]])
        o2, d2 = M.rounding_diag(np, S2, codes, gold)
        self.assertEqual(d2, {"top1_differs": 0, "top1_correctness_differs": 0, "ranking_differs": 0})
        self.assertEqual(list(o2[0]), [0, 1, 2])

    def test_consensus_ties_and_abstentions(self):
        n = 5
        pos = {"rrf": np.array([1, 1, 2, 3, 1]), "csv": np.array([1, -1, 2, -1, -1]),
               "fsn": np.array([2, 2, 3, -1, 2]), "syn": np.array([2, 2, 3, -1, -1])}
        A = M.fixed_rules(np, pos, n)
        self.assertEqual(list(A["A1"]), [2, 2, 3, 0, 0])       # FSN abstains or SYN abstains -> Drex
        self.assertEqual(list(A["A2"]), [2, 2, 3, 0, 0])       # 1-2 ... ; single voter -> Drex
        self.assertEqual(list(A["A3"]), [0, 2, 0, 0, 0])       # 2-2 tie -> Drex; 2-2 tie (2 vs 3) -> Drex

    def test_zero_variance_and_clipping(self):
        ranks = {"rrf": [[1, 2, 3], [1, 2, 3]], "csv": [[501] * 3] * 2, "fsn": [[501] * 3] * 2,
                 "syn": [[1, 2, 3], [3, 2, 1]]}
        X = tiny([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], ranks)
        self.assertTrue(X["at_floor"].all())
        self.assertTrue(np.allclose(X["L"], math.log(1e-12)))
        sc, const, rows = M.scales(np, X, np.array([True, True]))
        self.assertEqual(sorted(const), ["L", "csv", "fsn"])
        self.assertEqual((sc["L"], sc["csv"], sc["fsn"]), (1.0, 1.0, 1.0))
        self.assertEqual(rows, 6)
        with self.assertRaises(M.Phase1DError):
            M.scales(np, X, np.array([False, False]))

    def test_invalid_inputs(self):
        with self.assertRaises(M.Phase1DError):
            tiny([[0.5, float("nan")]], {"rrf": [[1, 2]], "csv": [[1, 2]], "fsn": [[1, 2]], "syn": [[1, 2]]})
        with self.assertRaises(M.Phase1DError):
            tiny([[0.5, 0.4]], {"rrf": [[1, 2]], "csv": [[0, 2]], "fsn": [[1, 2]], "syn": [[1, 2]]})
        with self.assertRaises(M.Phase1DError):
            tiny([[0.5, 0.4]], {"rrf": [[1, 501]], "csv": [[1, 2]], "fsn": [[1, 2]], "syn": [[1, 2]]})

    def test_absent_reference_and_invariant_tail(self):
        D = {"g_rank": np.array([0, 25, 3, 1]), "n": 4}
        order = np.array([[1, 0, 2, 3, 4]] * 4)
        nr = M.new_gold_rank(np, D, 5, order)
        self.assertEqual(list(nr), [0, 25, 3, 2])
        mrr = float(np.where(nr > 0, 1.0 / np.maximum(nr, 1), 0.0).mean())
        self.assertAlmostEqual(mrr, (0 + 1 / 25 + 1 / 3 + 1 / 2) / 4)

    def test_alpha_endpoints_and_midpoint(self):
        X = tiny([[0.5, 0.3, 0.3, 0.1]], {"rrf": [[4, 1, 2, 3]], "csv": [[501] * 4], "fsn": [[3, 2, 2, 1]],
                                          "syn": [[4, 3, 2, 1]]})
        sc = {"L": 1.0, "xd": 1.0, "rrf": 1.0, "csv": 1.0, "fsn": 1.0, "syn": 1.0}
        self.assertEqual(list(M.order_from_scores(np, M.fusion(np, X, M.SOURCES, 0.0, sc))[0]), [0, 1, 2, 3])
        S1 = M.fusion(np, X, ("fsn", "syn"), 1.0, sc)[0]
        self.assertTrue(np.allclose(S1, M.retrieval_term(np, X, ("fsn", "syn"), sc)[0]))
        X2 = tiny([[0.5, 0.3]], {"rrf": [[1, 2]], "csv": [[501, 501]], "fsn": [[2, 1]], "syn": [[1, 2]]})
        self.assertEqual(list(M.order_from_scores(np, M.fusion(np, X2, ("fsn", "syn"), 1.0, sc))[0]), [0, 1])
        a = M.fusion(np, X, M.SOURCES, M.ALPHAS[5], sc)
        b = M.fusion(np, X, M.SOURCES, M.ALPHA_FIXED, sc)
        self.assertTrue((a == b).all())

    def test_inner_ties_and_pooled_counts(self):
        # 8 fictional training mentions with identical features: Drex prefers position 0, FSN and SYN prefer position 1.
        # The reference is position 0 on even mentions and position 1 on odd ones, so following Drex (small alpha) and
        # following retrieval (large alpha) both give 4 pooled hits: the tie goes to the smallest alpha.
        n = 8
        X = tiny([[0.6, 0.4]] * n, {"rrf": [[1, 2]] * n, "csv": [[501, 501]] * n, "fsn": [[2, 1]] * n,
                                    "syn": [[2, 1]] * n})
        y = np.array([0, 1] * 4)
        train = np.ones(n, bool)
        inner = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        sel = M.select_alpha(np, X, y, train, inner, ("fsn", "syn"))
        self.assertEqual(sel["denominator"], n)
        self.assertEqual(len(sel["hits"]), 11)
        self.assertEqual(sel["hits"][0], 4)
        self.assertEqual(sel["hits"][-1], 4)
        picks = {int(M.order_from_scores(np, M.fusion(np, X, ("fsn", "syn"), a, sel["inner_scales"][0]))[0, 0])
                 for a in (0.0, 1.0)}
        self.assertEqual(picks, {0, 1})                          # the two ends really predict differently
        self.assertEqual(sel["alpha"], 0.0)
        # a mention outside `train` is never read: changing its label changes nothing
        train2 = train.copy()
        train2[-1] = False
        inner2 = inner.copy()
        inner2[-1] = -1
        a = M.select_alpha(np, X, y, train2, inner2, ("fsn", "syn"))
        y2 = y.copy()
        y2[-1] = 0
        b = M.select_alpha(np, X, y2, train2, inner2, ("fsn", "syn"))
        self.assertEqual(a, b)
        self.assertEqual(a["denominator"], n - 1)

    def test_prediction_inputs_have_no_labels(self):
        X = M.prediction_inputs(np, example(), 5)
        self.assertEqual(set(X), {"K", "n", "L", "at_floor", "x", "xd", "ranks", "drank"})


# ----------------------------------------------------------------------------------------------------------------------
# fictional world
# ----------------------------------------------------------------------------------------------------------------------
def add_ablation(exp, p1b_dir, mentions):
    """Phase 1B ablation rows at K = 5 written by ihca_phase1b.section_ablation on the fictional export."""
    ids = sorted(m["case_id"] for m in mentions)
    by = {m["case_id"]: m for m in mentions}
    ms = [by[c] for c in ids]
    folds = json.loads((exp / "folds.json").read_text())
    num = {k: np.array([[float(x) for x in vals] for vals in v]) for k, v in {
        "p500": [m["p"] for m in ms], "p0": [m.get("p0", m["p"]) for m in ms],
        "rrf_rank": [m["ranks"]["rrf"] for m in ms], "csv_rank": [m["ranks"]["csv"] for m in ms],
        "fsn_rank": [m["ranks"]["fsn"] for m in ms], "syn_rank": [m["ranks"]["syn"] for m in ms],
        "unspecified": [m.get("unspec", [0] * 20) for m in ms]}.items()}
    D = {"n": len(ms), "ids": ids, "gold": np.array([m["gold"] for m in ms]),
         "codes20": np.array([m["codes"] for m in ms]), "num": num, "group": [m["note"] for m in ms],
         "changed": np.array([m.get("changed", 0) for m in ms]), "folds": folds,
         "g_rank": np.array([m["gold_rank"] for m in ms]), "full": [list(m["codes"]) for m in ms]}
    F = {5: P1B.features(np, D, 5)}
    fits = {"R1 K5": P1B.fit(np, D, F, P1B.R1_COLS, 5, folds)}
    S = json.loads((p1b_dir / "summary.json").read_text())
    S["ablation"] = P1B.section_ablation(np, D, F, P1B.Boot(np, D["group"]), p1b_dir, fits)
    (p1b_dir / "summary.json").write_text(json.dumps(S, indent=1, default=lambda o: o.item() if hasattr(o, "item")
                                                     else str(o)))


def build_world(root, seed=17):
    mentions = random_mentions(seed=seed, n_notes=30)
    notes = collections.Counter(m["note"] for m in mentions)
    outer = R.group_folds(dict(notes), R.N_OUTER)
    inner = {str(f): R.group_folds({g: k for g, k in notes.items() if outer[g] != f}, R.N_INNER) for f in range(5)}
    folds = {"rule": "fictional", "outer": outer, "inner": inner,
             "mentions_per_outer_fold": [sum(k for g, k in notes.items() if outer[g] == f) for f in range(5)]}
    exp = write_export(Path(root) / "ihca_ranker_fictional", mentions, folds=folds)
    r = subprocess.run([sys.executable, str(HERE / "ihca_ranker.py"), "fit", "--export-dir", str(exp), "--ks", "5,10,20",
                        "--exploratory"], capture_output=True, text=True, cwd=HERE)
    if r.returncode:
        raise RuntimeError("legacy fit on fictional data failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    fit_dir = next(exp.glob("fit_*"))
    p1b = build_phase1b(exp, fit_dir, mentions, fictional_lists(mentions))
    add_ablation(exp, p1b, mentions)
    P2.run(P2.parse(["--export-dir", str(exp), "--ks", "5,10,20"]), np)
    return mentions, exp


def read_rows(path):
    with open(path, newline="") as fh:
        return list(csv.reader(fh))


def write_rows(path, rows):
    with open(path, "w", newline="") as fh:
        csv.writer(fh).writerows(rows)


def run1d(exp, out, *extra):
    return M.run(M.parse(["--export-dir", str(exp), "--out-dir", str(out), *extra]), np)


def tree_sha(folder):
    return {str(p.relative_to(folder)): P1C.sha256(p) for p in sorted(Path(folder).rglob("*")) if p.is_file()}


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.mentions, cls.exp = build_world(cls.root)
        cls.before = tree_sha(cls.exp)
        cls.out, cls.R = run1d(cls.exp, cls.root / "out1")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def copy(self, name):
        """A copy of the fictional export under root/name/, keeping the export folder name (as recorded in hashes)."""
        dst = self.root / name / self.exp.name
        if dst.parent.exists():
            shutil.rmtree(dst.parent)
        shutil.copytree(self.exp, dst)
        return dst

    def test_all_checks_pass_and_gate_kinds(self):
        items = self.R["par"].items
        self.assertFalse([x for x in items if x["ok"] is False])
        kinds = {x["kind"] for x in items if x["ok"] is True}
        for k in ("input", "export_meta", "internal", "saved R1", "score reconstruction", "saved Phase 1B",
                  "phase1c2 reproduction", "input hash"):
            self.assertIn(k, kinds)
        self.assertNotIn("historical IH-CA", {x["kind"] for x in items})
        n_rows = sum(1 for x in items if x["kind"] == "phase1c2 reproduction" and x["check"].endswith(": net"))
        self.assertEqual(n_rows, 18)                            # 6 Phase 1C.2 comparisons x 3 K

    def test_methods_and_one_prediction_each(self):
        T1 = self.R["T1"]
        have = {(r["method"], r["K"]) for r in T1 if r["status"] == "available"}
        for K in (5, 10, 20):
            for m in ("A0", "A1", "A2", "A3", "B1", "B2", "B2w", "F4", "F3", "F2", "F4o", "F4e", "C4", "C2", "R1"):
                self.assertIn((m, K), have)
        self.assertIn(("L2src", 5), have)
        self.assertIn(("L3src", 5), have)
        for r in T1:
            if r["output"] == "winner only":
                self.assertIsNone(r["hit@3"])
                self.assertIsNone(r["mrr"])
                self.assertEqual(r["hit@1"], r["correct"])
        n = self.R["D"]["n"]
        for (m, K), pk in self.R["picks"].items():
            self.assertEqual(len(pk), n)

    def test_independent_recomputation(self):
        """Synthetic targets computed here with plain loops, independent of the module's vectorised code."""
        D = self.R["D"]
        K = 10
        outer = np.array([D["folds"]["outer"][g] for g in D["group"]])
        L = np.log(np.maximum(D["p"][:, :K], 1e-12))
        x = {s: 1 / np.sqrt(D["ranks"][s][:, :K]) for s in M.SOURCES}
        picks = []
        for i in range(D["n"]):
            tr = outer != outer[i]
            sd = {"L": L[tr].std(), **{s: x[s][tr].std() for s in M.SOURCES}}
            sc = [0.5 * L[i, j] / sd["L"] + 0.5 * sum(x[s][i, j] / sd[s] for s in M.SOURCES) / 4 for j in range(K)]
            best = max(range(K), key=lambda j: (round(sc[j], 12), -j))
            picks.append(D["codes"][i, best])
        self.assertEqual(list(self.R["picks"][("F4", K)]), picks)
        bp = []
        for i in range(D["n"]):
            tot = [0.0] * K
            lists = [list(range(1, K + 1))] + [list(D["ranks"][s][i, :K]) for s in M.UNFUSED]
            for lst in lists:
                valid = [j for j in range(K) if lst[j] <= 500]
                valid.sort(key=lambda j: (lst[j], j))
                for q, j in enumerate(valid, 1):
                    tot[j] += K - q
                for j in range(K):
                    if j not in valid:
                        tot[j] += (K - len(valid) - 1) / 2
            bp.append(D["codes"][i, max(range(K), key=lambda j: (tot[j], -j))])
        self.assertEqual(list(self.R["picks"][("B1", K)]), bp)

    def test_paired_rows_and_identities(self):
        T2, T3 = self.R["T2"], self.R["T3"]
        main = [t for t in T2 if t["role"] == "main exploratory"]
        self.assertEqual(len(main), 1)
        self.assertEqual((main[0]["first"], main[0]["second"], main[0]["K"]), ("R1", "F4", 5))
        keys = [(t["first"], t["second"], t["K"]) for t in T2]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertFalse({(b, a, k) for a, b, k in keys} & set(keys))
        self.assertIn(("R1", "A1", "20 vs 5"), keys)
        for t in ("L2src", "F2"), ("L2src", "C2"), ("L2src", "R1"), ("L3src", "F3"), ("L3src", "R1"):
            self.assertIn((t[0], t[1], 5), keys)
        for a, b in zip(T2, T3):
            self.assertEqual(a["net"], a["only_first_correct"] - a["only_second_correct"])
            self.assertEqual(a["net"], b["signed_sum"])
            self.assertEqual(b["both_break"], b["both_break_same_wrong"] + b["both_break_different_wrong"])
            self.assertEqual(a["notes_first_better"] + a["notes_tied"] + a["notes_second_better"], 30)

    def test_bootstrap_parity_with_phase1c2(self):
        D, picks = self.R["D"], self.R["picks"]
        boot = P1C.Boot(np, D["group"])
        a, b = picks[("R1", 5)] == D["gold"], picks[("A1", 5)] == D["gold"]
        ref = P2.compare(boot, a, b, "R1", "A1", 5)
        mine = next(t for t in self.R["T2"] if (t["first"], t["second"], t["K"]) == ("R1", "A1", 5))
        for k1, k2 in (("net", "net"), ("diff_pp", "diff_pp"), ("ci_low_pp", "ci_low_pp"), ("ci_high_pp", "ci_high_pp"),
                       ("net_without_best_note", "net_without_best_note"), ("pp_without_best_note", "pp_without_best_note"),
                       ("notes_first_better", "notes_positive"), ("notes_second_better", "notes_negative")):
            self.assertEqual(mine[k1], ref[k2])

    def test_alpha_and_scales_tables(self):
        T5, T6 = self.R["T5"], self.R["T6"]
        self.assertEqual(len(T5), 2 * 3 * 5)
        for r in T5:
            self.assertIn(r["selected_alpha"], M.ALPHAS)
            hits = [r[f"hits_alpha_{a:.1f}"] for a in M.ALPHAS]
            self.assertEqual(r["selected_alpha"], M.ALPHAS[hits.index(max(hits))])
            self.assertLessEqual(max(hits), r["denominator"])
        self.assertEqual(len(T6), 2 * 3 * 5)
        for r in T6:
            self.assertAlmostEqual(r["sd_D"], 1.0, places=6)

    def test_c_at_half_equals_f4_and_groups(self):
        for g in self.R["T4"]:
            self.assertEqual(g["G4_fixes"], 0)                   # an identity: the reference is outside the pool
            if g["method"] in ("A0", "A1", "A2", "A3"):
                self.assertEqual(g["G3_fixes"], 0)               # rules follow a source's first choice or Drex
        # combined scorers can recover G3 mentions; here some fictional ones do and no gate objects
        self.assertTrue(any(g["G3_fixes"] > 0 for g in self.R["T4"] if g["method"] not in ("A0", "A1", "A2", "A3")))
        self.assertFalse([x for x in self.R["par"].items if "G3" in x["check"] and x["kind"] != "historical IH-CA"])
        ok = [x for x in self.R["par"].items if "reproduces F4" in x["check"]]
        self.assertEqual(len(ok), 3)
        self.assertTrue(all(x["ok"] for x in ok))

    def test_outputs_safe_and_read_only(self):
        ids = {m["case_id"] for m in self.mentions} | {m["note"] for m in self.mentions}
        for p in self.out.iterdir():
            if p.is_file():
                txt = p.read_text()
                self.assertFalse([c for c in ids if c in txt], p.name)
        srv = (self.out / "server_only" / "p1d_mentions.csv").read_text()
        self.assertIn(self.mentions[0]["case_id"], srv)
        for f in ("report.md", "report_appendix.md", "summary.json", "run_metadata.json", "p1d_T1_methods.csv",
                  "p1d_T2_paired.csv", "p1d_T3_split_by_drex.csv", "p1d_T4_groups_S4.csv", "p1d_T5_alpha_selection.csv",
                  "p1d_T6_scales.csv", "p1d_T7_rounding.csv", "p1d_T8_input_hashes.csv", "p1d_validation_ledger.csv",
                  "p1d_availability.csv"):
            self.assertTrue((self.out / f).is_file(), f)
        self.assertEqual(tree_sha(self.exp), self.before)        # the export, fit, Phase 1B and 1C.2 folders untouched
        rep = (self.out / "report.md").read_text()
        self.assertIn(f"{len({m['note'] for m in self.mentions})} notes;", rep)
        self.assertIn("inconclusive about direction" if self.R["T2"][0]["interval_includes_zero"] else "excludes zero", rep)
        self.assertNotIn("FAILED", rep)

    def test_deterministic(self):
        out2, R2 = run1d(self.exp, self.root / "out_det")
        for name in ("p1d_T1_methods.csv", "p1d_T2_paired.csv", "p1d_T3_split_by_drex.csv", "p1d_T5_alpha_selection.csv",
                     "p1d_T6_scales.csv", "p1d_T7_rounding.csv", "p1d_T8_input_hashes.csv", "p1d_validation_ledger.csv"):
            self.assertEqual((self.out / name).read_bytes(), (out2 / name).read_bytes(), name)
        a, b = (json.loads((d / "summary.json").read_text()) for d in (self.out, out2))
        a.pop("provenance"), b.pop("provenance")
        self.assertEqual(a, b)

    def test_rounding_table_and_flag(self):
        T7 = self.R["T7"]
        new = ("B1", "B2", "B2w", "F4", "F3", "F2", "F4o", "F4e", "C4", "C2")
        self.assertEqual(sorted((r["method"], r["K"]) for r in T7), sorted((m, K) for m in new for K in (5, 10, 20)))
        for r in T7:
            self.assertGreaterEqual(r["ranking_differs"], r["top1_differs"])
            self.assertGreaterEqual(r["top1_differs"], r["top1_correctness_differs"])
        rep = (self.out / "report.md").read_text()
        if any(r["top1_differs"] for r in T7):
            self.assertIn("FLAG: rounding changed the top-1 prediction", rep)
        else:
            self.assertIn("Rounding changed no top-1 prediction.", rep)
        prov = json.loads((self.out / "run_metadata.json").read_text())
        R2 = dict(self.R, T7=[dict(T7[0], top1_differs=2, top1_correctness_differs=1)] + T7[1:])
        self.assertIn(f"FLAG: rounding changed the top-1 prediction for {T7[0]['method']} K{T7[0]['K']} (2 mentions, 1",
                      M.report_md(R2, prov))

    def test_input_hashes_reported(self):
        hc, T8 = self.R["hash_counts"], self.R["T8"]
        self.assertEqual(hc, {"expected": 9, "matched": 9, "mismatched": 0, "recorded_file_missing": 0,
                              "read_without_recorded_hash": 3})
        unver = {r["file"].split("/", 1)[1]: r for r in T8 if r["status"].startswith("unverified")}
        self.assertEqual(sorted(unver), ["ablation_candidates.csv", "ablation_mentions.csv", "summary.json"])
        self.assertTrue(all(r["note"] for r in unver.values()))
        led = {x["check"]: x for x in self.R["par"].items if x["kind"] == "input hash"}
        for r in T8:
            if r["status"].startswith("unverified"):
                self.assertIs(led[f"sha256 of {r['file']}"]["ok"], None)   # never counted as verified
            else:
                self.assertIs(led[f"sha256 equals the Phase 1C.2 record: {r['file']}"]["ok"], True)
        self.assertIn("matched 9; mismatched 0", (self.out / "report.md").read_text())

    def test_hash_mismatch_stops_and_missing_hash_is_unverified(self):
        exp = self.copy("t_hash")
        p2 = next(exp.glob("phase1c2_*"))
        S = json.loads((p2 / "summary.json").read_text())
        key = f"{exp.name}/candidates.csv"
        S["provenance"]["inputs_sha256"][key] = "0" * 64
        (p2 / "summary.json").write_text(json.dumps(S))
        out = self.root / "out_t_hash"
        with self.assertRaises(M.Phase1DError):
            run1d(exp, out)
        F = json.loads((out / "parity_failures.json").read_text())["failures"]
        self.assertEqual([(x["kind"], x["check"]) for x in F], [("input hash", f"sha256 equals the Phase 1C.2 record: {key}")])
        self.assertFalse((out / "report.md").exists())
        exp = self.copy("t_hash2")
        p2 = next(exp.glob("phase1c2_*"))
        fit = next(exp.glob("fit_*"))
        S = json.loads((p2 / "summary.json").read_text())
        del S["provenance"]["inputs_sha256"][f"{fit.name}/oof_candidates.csv"]
        S["provenance"]["extra_inputs_sha256"]["phase1c_gone/summary.json"] = "1" * 64
        (p2 / "summary.json").write_text(json.dumps(S))
        _, R2 = run1d(exp, self.root / "out_t_hash2")
        self.assertEqual(R2["hash_counts"], {"expected": 9, "matched": 8, "mismatched": 0, "recorded_file_missing": 1,
                                             "read_without_recorded_hash": 4})
        st = {r["file"]: (r["status"], r["note"]) for r in R2["T8"]}
        self.assertEqual(st[f"{fit.name}/oof_candidates.csv"],
                         ("unverified: no hash recorded", "Phase 1C.2 recorded no hash for this file"))
        self.assertEqual(st["phase1c_gone/summary.json"][0], "unverified: recorded file not found")

    def test_non_empty_output_refused(self):
        with self.assertRaises(M.Phase1DError):
            run1d(self.exp, self.out)

    def test_historical_profile_stops_on_historical_only(self):
        out = self.root / "out_hist"
        with self.assertRaises(M.Phase1DError):
            run1d(self.exp, out, "--validate-historical")
        S = json.loads((out / "parity_failures.json").read_text())
        self.assertTrue(S["failures"])
        self.assertEqual({x["kind"] for x in S["failures"]}, {"historical IH-CA"})
        self.assertFalse((out / "report.md").exists())

    def test_tampered_saved_score_stops(self):
        exp = self.copy("t_score")
        fit = next(exp.glob("fit_*"))
        rows = read_rows(fit / "oof_candidates.csv")
        j = next(i for i, r in enumerate(rows) if r[0] == "R1" and r[1] == "5")
        rows[j][5] = repr(float(rows[j][5]) + 1e-6)
        write_rows(fit / "oof_candidates.csv", rows)
        out = self.root / "out_t_score"
        with self.assertRaises(M.Phase1DError):
            run1d(exp, out)
        S = json.loads((out / "parity_failures.json").read_text())
        self.assertTrue(any("saved score" in x["check"] for x in S["failures"]))
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["parity_failures.json"])
        txt = (out / "parity_failures.json").read_text()
        self.assertFalse([m["case_id"] for m in self.mentions if m["case_id"] in txt])

    def test_fold_mismatch_and_code_mismatch_stop(self):
        exp = self.copy("t_fold")
        fit = next(exp.glob("fit_*"))
        rows = read_rows(fit / "oof_mentions.csv")
        hdr = rows[0]
        j = next(i for i, r in enumerate(rows) if r[0] == "R1" and r[1] == "10")
        rows[j][hdr.index("fold")] = str((int(rows[j][hdr.index("fold")]) + 1) % 5)
        write_rows(fit / "oof_mentions.csv", rows)
        with self.assertRaises(M.Phase1DError):
            run1d(exp, self.root / "out_t_fold")
        exp = self.copy("t_code")
        fit = next(exp.glob("fit_*"))
        rows = read_rows(fit / "oof_candidates.csv")
        j = next(i for i, r in enumerate(rows) if r[0] == "R1" and r[1] == "5")
        rows[j][4] = "ZZ-not-a-candidate"
        write_rows(fit / "oof_candidates.csv", rows)
        out = self.root / "out_t_code"
        with self.assertRaises(P1C.Phase1CError):
            run1d(exp, out)
        self.assertEqual([p.name for p in out.iterdir()], ["parity_failures.json"])

    def test_inputs_missing_duplicate_leakage_malformed(self):
        def expect_stop(exp, name):
            with self.assertRaises(P1C.Phase1CError):
                run1d(exp, self.root / name)

        exp = self.copy("t_dup")
        rows = read_rows(exp / "candidates.csv")
        rows.append(rows[1])
        write_rows(exp / "candidates.csv", rows)
        expect_stop(exp, "out_t_dup")
        exp = self.copy("t_leak")
        f = json.loads((exp / "folds.json").read_text())
        g = next(k for k, v in f["outer"].items() if v == 0)
        f["inner"]["0"][g] = 0
        (exp / "folds.json").write_text(json.dumps(f))
        expect_stop(exp, "out_t_leak")
        exp = self.copy("t_rank")
        rows = read_rows(exp / "candidates.csv")
        hdr = rows[0]
        rows[1][hdr.index("fsn_rank")] = "0"
        write_rows(exp / "candidates.csv", rows)
        expect_stop(exp, "out_t_rank")
        exp = self.copy("t_nofit")
        for p in exp.glob("fit_*"):
            shutil.rmtree(p)
        expect_stop(exp, "out_t_nofit")

    def test_optional_phase1b_absent_or_inconsistent(self):
        exp = self.copy("t_nop1b")
        p1b = next(exp.glob("phase1b_*"))
        (p1b / "ablation_mentions.csv").unlink()
        out, R_ = run1d(exp, self.root / "out_t_nop1b")
        st = {r["method"]: r["status"] for r in R_["T1"] if r["K"] == 5}
        self.assertTrue(st["L2src"].startswith("unavailable"))
        self.assertTrue(st["L3src"].startswith("unavailable"))
        self.assertFalse([x for x in R_["par"].items if x["ok"] is False])
        exp = self.copy("t_badp1b")
        p1b = next(exp.glob("phase1b_*"))
        rows = read_rows(p1b / "ablation_mentions.csv")
        hdr = rows[0]
        j = next(i for i, r in enumerate(rows) if r[0] == "Drex+FSN+SYN")
        rows[j][hdr.index("fold")] = str((int(rows[j][hdr.index("fold")]) + 1) % 5)
        write_rows(p1b / "ablation_mentions.csv", rows)
        with self.assertRaises(P1C.Phase1CError):
            run1d(exp, self.root / "out_t_badp1b")

    def test_import_has_no_side_effects(self):
        r = subprocess.run([sys.executable, "-c", "import ihca_phase1d"], capture_output=True, text=True, cwd=HERE)
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout, "")


# ----------------------------------------------------------------------------------------------------------------------
# label and feature access at the scorer boundary (frozen fictional splits)
# ----------------------------------------------------------------------------------------------------------------------
class TestLabelAccess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        mentions = random_mentions(seed=23, n_notes=30)
        notes = collections.Counter(m["note"] for m in mentions)
        outer = R.group_folds(dict(notes), R.N_OUTER)
        inner = {str(f): R.group_folds({g: k for g, k in notes.items() if outer[g] != f}, R.N_INNER) for f in range(5)}
        folds = {"rule": "fictional", "outer": outer, "inner": inner,
                 "mentions_per_outer_fold": [sum(k for g, k in notes.items() if outer[g] == f) for f in range(5)]}
        exp = write_export(Path(cls.tmp.name) / "exp", mentions, folds=folds)
        cls.D = P1C.load_export(np, exp)
        cls.outer, cls.inner, _ = M.validate_folds(np, cls.D, P1C.Parity())
        cls.K = 10
        cls.X = M.prediction_inputs(np, cls.D, cls.K)
        cls.y = M.gold_index(np, cls.D, cls.K)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def label_free(self, D):
        X = M.prediction_inputs(np, D, self.K)
        pos, _ = P1C.preferences(np, D["ranks"], self.K)
        out = {k: v.copy() for k, v in M.fixed_rules(np, pos, D["n"]).items()}
        out["B1"] = M.order_from_scores(np, M.borda(np, X))
        out["B2"] = M.order_from_scores(np, M.rrf60(np, X))
        out["B2w"] = M.order_from_scores(np, M.rrf60(np, X, True))
        S, _ = M.fold_fusions(np, X, self.outer, R.N_OUTER)
        out.update({k: M.order_from_scores(np, v) for k, v in S.items()})
        return out

    def test_scrambling_all_labels_leaves_a_and_b_unchanged(self):
        base = self.label_free(self.D)
        rng = np.random.default_rng(5)
        D2 = dict(self.D, gold=rng.permutation(self.D["gold"]), g_rank=rng.permutation(self.D["g_rank"]))
        for k, v in self.label_free(D2).items():
            self.assertTrue((v == base[k]).all(), k)

    def test_held_out_labels_do_not_reach_f4e_or_c(self):
        f = 2
        te = self.outer == f
        y2 = self.y.copy()
        y2[te] = np.where(y2[te] >= 0, -1, 0)                   # flip eligibility of every held-out mention
        Se1, r1 = M.fold_fusions(np, self.X, self.outer, R.N_OUTER, eligible=self.y >= 0)
        Se2, r2 = M.fold_fusions(np, self.X, self.outer, R.N_OUTER, eligible=y2 >= 0)
        self.assertEqual(r1[f], r2[f])
        self.assertTrue((Se1["F4"][te] == Se2["F4"][te]).all())
        for srcs in (M.SOURCES, ("fsn", "syn")):
            S1, c1 = M.supervised_tradeoff(np, self.X, self.y, self.outer, self.inner, R.N_OUTER, srcs)
            S2, c2 = M.supervised_tradeoff(np, self.X, y2, self.outer, self.inner, R.N_OUTER, srcs)
            self.assertEqual(c1[f], c2[f])                       # fold f's labels are training labels for other folds
            self.assertTrue((S1[te] == S2[te]).all())
        self.assertNotEqual(r1[(f + 1) % 5], r2[(f + 1) % 5])    # sanity: the mutation does reach other folds' F4e

    def test_outer_test_features_do_not_reach_training_scales_or_alpha(self):
        f = 1
        te = self.outer == f
        X2 = {**self.X, "L": self.X["L"].copy(), "x": {s: v.copy() for s, v in self.X["x"].items()}}
        X2["L"][te] = X2["L"][te] * 3 - 1
        X2["x"]["syn"][te] = 1.0
        _, r1 = M.fold_fusions(np, self.X, self.outer, R.N_OUTER)
        _, r2 = M.fold_fusions(np, X2, self.outer, R.N_OUTER)
        self.assertEqual(r1[f], r2[f])
        a = M.select_alpha(np, self.X, np.where(~te, self.y, -9), ~te, self.inner[f], M.SOURCES)
        b = M.select_alpha(np, X2, np.where(~te, self.y, -9), ~te, self.inner[f], M.SOURCES)
        self.assertEqual(a, b)

    def test_inner_validation_features_do_not_reach_that_splits_scales(self):
        f, j = 0, 1
        tr = self.outer != f
        val = tr & (self.inner[f] == j)
        X2 = {**self.X, "L": self.X["L"].copy(), "x": {s: v.copy() for s, v in self.X["x"].items()}}
        X2["L"][val] = X2["L"][val] - 5
        X2["x"]["fsn"][val] = 1.0
        a = M.select_alpha(np, self.X, np.where(tr, self.y, -9), tr, self.inner[f], M.SOURCES)
        b = M.select_alpha(np, X2, np.where(tr, self.y, -9), tr, self.inner[f], M.SOURCES)
        self.assertEqual(a["inner_scales"][j], b["inner_scales"][j])
        self.assertNotEqual(a["inner_scales"][(j + 1) % 4], b["inner_scales"][(j + 1) % 4])
        self.assertEqual(a["denominator"], b["denominator"])


if __name__ == "__main__":
    unittest.main()
