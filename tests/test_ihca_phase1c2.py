"""Synthetic tests for ihca_phase1c2.py (R2-SURF Phase 1C.2). Fictional data only: every code, note, mention, list and
file below is invented; no real record, file or path is read.

  python3 -m pytest tests/test_ihca_phase1c2.py -q          (from RealData/)
  python3 -m unittest tests.test_ihca_phase1c2 -v

The end-to-end world builds a fictional export, fictional original files (requests with the option record, saved
probabilities consistent with the export, the entity file with raw lists and a full fused list), runs the Phase 1 fit
code (ihca_ranker.py fit --exploratory) on the fictional export and builds Phase 1B outputs with the Phase 1B functions.
That fit is on invented data only; no real model is refitted.
"""
import collections
import csv
import json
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
import ihca_phase1c as P1C  # noqa: E402
import ihca_phase1c2 as P2  # noqa: E402
import ihca_ranker as R  # noqa: E402
import lh_core  # noqa: E402
from test_ihca_phase1c import build_phase1b, fictional_lists, random_mentions, write_export  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------------
# fictional world
# ----------------------------------------------------------------------------------------------------------------------
def fix_ties(mentions):
    """Equal Drex probabilities go to the earlier shown option: give the tied pair RRF ranks in Drex's order."""
    for m in mentions:
        for j in range(len(m["p"]) - 1):
            if m["p"][j] == m["p"][j + 1] and m["ranks"]["rrf"][j] > m["ranks"]["rrf"][j + 1]:
                m["ranks"]["rrf"][j], m["ranks"]["rrf"][j + 1] = m["ranks"]["rrf"][j + 1], m["ranks"]["rrf"][j]


def filler(lst, j):
    return lst[j].startswith("X")


def tweak_lists(mentions, lists):
    """Injects known oddities without changing any exported rank: case / dot / both variants of candidate codes absent
    from CSV, a case variant of an absent reference in FSN, a filler duplicate and an earlier duplicate of a candidate in
    SYN, and a reference put first in FSN while its exported (last-occurrence) rank stays below 1."""
    used, exp = set(), collections.Counter()
    variants = (("case only", lambda c: c.lower()), ("dot only", lambda c: c[:2] + "." + c[2:]),
                ("case and dot", lambda c: (c[:2] + "." + c[2:]).lower()))
    for lab, fn in variants:
        for m in mentions:
            j = next((j for j in range(20) if m["ranks"]["csv"][j] == 501), None)
            if m["case_id"] in used or j is None:
                continue
            lst = lists[m["case_id"]]["csv"]
            p = next(p for p in range(60, 500) if filler(lst, p))
            lst[p] = fn(m["codes"][j])
            used.add(m["case_id"])
            exp[f"csv {lab}"] += 1
            break
    for m in mentions:
        lst = lists[m["case_id"]]["fsn"]
        if m["gold_rank"] == 0 and m["gold"] not in lst and m["case_id"] not in used:
            lst[next(p for p in range(60, 500) if filler(lst, p))] = m["gold"].lower()
            used.add(m["case_id"])
            exp["fsn gold case only"] += 1
            break
    for m in mentions:                                    # (a) filler duplicate
        lst = lists[m["case_id"]]["syn"]
        if m["case_id"] not in used and filler(lst, 99) and filler(lst, 100):
            lst[100] = lst[99]
            used.add(m["case_id"])
            exp["syn dup filler"] += 1
            break
    for m in mentions:                                    # (b) earlier duplicate of a candidate
        lst = lists[m["case_id"]]["syn"]
        j = next((j for j in range(20) if 10 <= m["ranks"]["syn"][j] <= 500), None)
        if m["case_id"] not in used and j is not None and filler(lst, 2):
            lst[2] = m["codes"][j]
            used.add(m["case_id"])
            exp["syn dup candidate"] += 1
            break
    for m in mentions:                                    # (c) reference first in FSN, exported rank kept
        lst = lists[m["case_id"]]["fsn"]
        g = m["gold_rank"]
        if m["case_id"] not in used and 2 <= g <= 20 and 2 <= m["ranks"]["fsn"][g - 1] <= 500 and filler(lst, 0):
            lst[0] = m["gold"]
            used.add(m["case_id"])
            exp["fsn gold first duplicate"] += 1
            break
    return exp


def full_lists(mentions, lists):
    """The full fused list: the 255 shown codes and 245 more; absent references alternately placed beyond 255
    (truncated) or left out."""
    full, exp, k = {}, collections.Counter(), 0
    for m in mentions:
        extra = [f"F{m['case_id']}-{j}" for j in range(245)]
        if m["gold_rank"] == 0:
            if k % 2 == 0:
                extra[44] = m["gold"]
                exp["truncated"] += 1
            else:
                exp["missing"] += 1
            k += 1
        full[m["case_id"]] = list(lists[m["case_id"]]["rrf"]) + extra
    return full, exp


def drex_probs(m, shown):
    """Saved probabilities consistent with the export: the top 20 as exported, the rest below, the reference at its
    Drex rank."""
    top = set(m["codes"])
    rest = [x for x in shown if x not in top]
    if 21 <= m["gold_rank"] <= 255:
        rest.remove(m["gold"])
        rest.insert(m["gold_rank"] - 21, m["gold"])
    pr = {c: p for c, p in zip(m["codes"], m["p"])}
    for j, x in enumerate(rest):
        pr[x] = m["p"][-1] * 0.5 * 0.99 ** j
    return pr


def write_originals(root, mentions, lists, full):
    run = Path(root) / "fictional_run"
    run.mkdir(parents=True)
    src = Path(root) / "fictional_entities.json"
    reqs, preds, ents = [], [], []
    for i, m in enumerate(mentions):
        c, shown = m["case_id"], lists[m["case_id"]]["rrf"]
        reqs.append({"request_id": f"r{i}", "entity_id": c, "source": "rrf_csv+fsn+syn", "order": "original",
                     "codes": shown, "gt_code": m["gold"], "note_id": m["note"],
                     "record": {"questions": {lh_core.QUESTION_ID: {"criteria": {x: "fictional option" for x in shown}}}}})
        preds.append({"request_id": f"r{i}", "status": "ok", "probabilities": drex_probs(m, shown)})
        ents.append({"entity_id": c, "ground_truth_codes": [m["gold"]],
                     "rankings": {**{P1C.RAW_LIST[s]: lists[c][s] for s in P1C.UNFUSED}, "rrf_csv+fsn+syn": full[c]}})
    reqs.append({"request_id": "decoy", "entity_id": mentions[0]["case_id"], "source": "rrf_csv+fsn+syn",
                 "order": "reversed", "codes": ["DECOY"], "gt_code": "DECOY"})
    preds.append({"request_id": "r0", "status": "error", "failure_class": "fictional"})
    (run / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs))
    (run / "predictions_DREX.jsonl").write_text("".join(json.dumps(r) + "\n" for r in preds))
    (run / "predictions_DREX.jsonl.meta.json").write_text(json.dumps(
        {"requests_sha256": P1C.sha256(run / "requests.jsonl")}))
    src.write_text(json.dumps(ents))
    (run / "build_meta.json").write_text(json.dumps({"src": str(src)}))
    return {"win_run": str(run), "win_requests_sha256": P1C.sha256(run / "requests.jsonl"),
            "win_predictions_sha256": P1C.sha256(run / "predictions_DREX.jsonl"), "src_sha256": P1C.sha256(src)}


def build_world(root):
    root = Path(root)
    mentions = random_mentions(seed=7, n_notes=30)
    fix_ties(mentions)
    lists = fictional_lists(mentions)
    injected = tweak_lists(mentions, lists)
    full, fexp = full_lists(mentions, lists)
    meta = write_originals(root / "original", mentions, lists, full)
    notes = collections.Counter(m["note"] for m in mentions)
    outer = R.group_folds(dict(notes), R.N_OUTER)
    inner = {str(f): R.group_folds({g: k for g, k in notes.items() if outer[g] != f}, R.N_INNER) for f in range(5)}
    folds = {"rule": "fictional", "outer": outer, "inner": inner,
             "mentions_per_outer_fold": [sum(k for g, k in notes.items() if outer[g] == f) for f in range(5)]}
    exp = write_export(root / "ihca_ranker_fictional", mentions, folds=folds, meta_extra=meta)
    r = subprocess.run([sys.executable, str(HERE / "ihca_ranker.py"), "fit", "--export-dir", str(exp), "--ks", "3,5,10,20",
                        "--exploratory"], capture_output=True, text=True, cwd=HERE)
    if r.returncode:
        raise RuntimeError("legacy fit on fictional data failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    fit_dir = next(exp.glob("fit_*"))
    build_phase1b(exp, fit_dir, mentions, lists)
    return {"mentions": mentions, "lists": lists, "full": full, "injected": injected, "full_expect": fexp, "exp": exp,
            "fit_dir": fit_dir, "root": root}


def run2(exp, out, *extra):
    return P2.run(P2.parse(["--export-dir", str(exp), "--out-dir", str(out), *extra]), np)


# ----------------------------------------------------------------------------------------------------------------------
# unit tests
# ----------------------------------------------------------------------------------------------------------------------
class TestUnits(unittest.TestCase):
    def test_consensus_rules(self):
        gold = np.array(["G"] * 6, dtype=object)
        drex = np.array(["D"] * 6, dtype=object)
        pc = {"rrf": np.array(["X", "A", "A", "G", "D", "Z"], dtype=object),
              "csv": np.array(["", "A", "B", "G", "", ""], dtype=object),
              "fsn": np.array(["G", "B", "C", "", "", ""], dtype=object),
              "syn": np.array(["G", "B", "A", "", "", ""], dtype=object)}
        s4, c4 = P2.consensus_right(np, pc, drex, gold, P1C.SOURCES)
        s3, c3 = P2.consensus_right(np, pc, drex, gold, P1C.UNFUSED)
        # 0: G-G-X (+csv abstains) -> G; 1: 2-2 tie -> Drex; 2: A-A-B-C plurality -> A; 3: G-G -> G; 4/5: one voter
        self.assertEqual(list(c4), ["G", "", "A", "G", "", ""])
        self.assertEqual(list(s4), [True, False, False, True, False, False])
        # S3: 0 FSN=SYN=G (CSV abstains) -> G; 1 A-B-B -> B; 2 B-C-A no agreement; 3 single voter
        self.assertEqual(list(c3), ["G", "B", "", "", "", ""])

    def test_g4_bins(self):
        cases = {1: "1", 2: "2-5", 5: "2-5", 6: "6-10", 10: "6-10", 11: "11-20", 20: "11-20", 21: "21-50", 50: "21-50",
                 51: "51-100", 100: "51-100", 101: "101-255", 255: "101-255", 256: "256-500", 500: "256-500",
                 501: "beyond 500", None: "absent"}
        for r, lab in cases.items():
            self.assertEqual(P2.g4_bin(r), lab, r)

    def test_avg_ranks_and_correlation(self):
        r, groups, tied = P2.avg_ranks(np, np.array([3.0, 1.0, 3.0, 2.0]))
        self.assertEqual(list(r), [3.5, 1.0, 3.5, 2.0])
        self.assertEqual((groups, tied), (1, 2))
        x = np.array([0.1, 0.5, 0.5, 0.9, 0.95])
        self.assertAlmostEqual(P2.spearman(np, x, x ** 3), 1.0)
        self.assertAlmostEqual(P2.pearson(np, np.array([1., 2., 3.]), np.array([1., 2., 4.])), 0.9819805060619657)
        self.assertIsNone(P2.pearson(np, np.array([1., 1., 1.]), np.array([1., 2., 3.])))
        self.assertIsNone(P2.spearman(np, np.array([2., 2.]), np.array([1., 2.])))
        # Spearman with ties equals Pearson of the average ranks
        y = np.array([1., 1., 2., 3., 3.])
        self.assertAlmostEqual(P2.spearman(np, x, y), P2.pearson(np, P2.avg_ranks(np, x)[0], P2.avg_ranks(np, y)[0]))

    def test_norm_category(self):
        sets = P2.norm_sets(["A01.1", "b02.3", "C033", "d04.4 "])
        self.assertEqual(P2.norm_category("A01.1", sets), "exact")
        self.assertEqual(P2.norm_category("B02.3", sets), "case only")
        self.assertEqual(P2.norm_category("C03.3", sets), "dot only")
        self.assertEqual(P2.norm_category("D044", sets), "case and dot")
        self.assertEqual(P2.norm_category("E05", sets), "absent")

    def test_fsn_syn_states(self):
        f = P2.state(np.array(["G", "G", "X", "", "X", ""], dtype=object), np.array(["G"] * 6, dtype=object))
        s = P2.state(np.array(["G", "", "G", "G", "Y", ""], dtype=object), np.array(["G"] * 6, dtype=object))
        rows, summ = P2.fsn_syn_table(20, "x", "gold", f, s)
        self.assertEqual(sum(r["n"] for r in rows), 6)
        self.assertEqual((summ["both_prefer_target"], summ["only_FSN"], summ["only_SYN"], summ["neither"]), (1, 1, 2, 2))
        self.assertEqual((summ["only_FSN_with_SYN_abstaining"], summ["only_SYN_with_FSN_abstaining"]), (1, 1))
        self.assertEqual((summ["neither_FSN_abstains"], summ["neither_SYN_abstains"], summ["neither_both_abstain"]),
                         (1, 1, 1))

    def test_decompose_identity(self):
        X = np.array([[[np.log(.5), 1.0, 1 / np.sqrt(3), 1 / np.sqrt(501), 1.0],
                       [np.log(.2), 1 / np.sqrt(2), 1.0, 1 / np.sqrt(7), 1 / np.sqrt(501)]]])
        W = np.array([[1 + 0.3, 0.5, -0.2, 0.7, 1.1]])
        c = P2.decompose(np, X, W, 0, 1, 0)
        self.assertAlmostEqual(c.sum(), float(W[0] @ (X[0, 1] - X[0, 0])))
        self.assertLess(c[0], 0)                                   # gold has the lower Drex probability


# ----------------------------------------------------------------------------------------------------------------------
# end to end
# ----------------------------------------------------------------------------------------------------------------------
class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.W = build_world(cls.tmp.name)
        cls.exp = cls.W["exp"]
        prior_args = ["--export-dir", str(cls.exp), "--out-dir", str(cls.exp / "phase1c_20000101T000000Z")]
        cls.prior_out, cls.prior = P1C.run(P1C.parse(prior_args), np)
        cls.out, cls.R = run2(cls.exp, cls.W["root"] / "out2", "--original-checks")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def items(self, new=True):
        par = self.R["parity"]
        return par.items[self.R["n_old"]:] if new else par.items[:self.R["n_old"]]

    def test_all_checks_pass_and_old_set_resolved(self):
        self.assertEqual(self.R["parity"].failures, [])
        old, new = self.items(False), self.items(True)
        self.assertEqual([x for x in old if x["ok"] is None], [])                  # the four pending checks resolved
        self.assertEqual(sum(1 for x in old if x["kind"] == "original" and x["ok"]), 4)
        prior_passed = sum(1 for x in self.prior["parity"].items if x["ok"])
        self.assertEqual(sum(1 for x in old if x["ok"]), prior_passed + 4)
        kinds = collections.Counter(x["kind"] for x in new if x["ok"])
        for k in ("phase1c1 reproduction", "original audit", "1C.2 internal", "score reconstruction"):
            self.assertGreater(kinds[k], 0, k)
        self.assertEqual([x for x in new if x["ok"] is None], [])
        self.assertEqual(self.R["prior"]["prior_dir"], "phase1c_20000101T000000Z")

    def test_old_checks_identical_to_phase1c_with_original_checks(self):
        _, R1c = P1C.run(P1C.parse(["--export-dir", str(self.exp), "--out-dir", str(self.W["root"] / "o1c"),
                                    "--original-checks"]), np)
        a = json.dumps(R1c["parity"].items, default=P1C.jsonable)
        b = json.dumps(self.items(False), default=P1C.jsonable)
        self.assertEqual(a, b)

    def test_original_audit_injected_oddities(self):
        T2 = self.R["tables2"]
        norm = {(r["list"], r["codes"]): r for r in T2["normalisation"]}
        csv_c = norm[("CSV", "top-20 candidate codes")]
        self.assertEqual((csv_c["case only"], csv_c["dot only"], csv_c["case and dot"]), (1, 1, 1))
        self.assertEqual(norm[("FSN", "reference codes")]["case only"], 1)
        lst = {r["list"]: r for r in T2["list_audit"]}
        self.assertEqual(lst["SYN"]["mentions_with_duplicate_codes"], 2)
        self.assertEqual(lst["SYN"]["mentions_duplicate_touching_top20"], 1)
        self.assertEqual(lst["FSN"]["mentions_reference_duplicated"], 1)
        self.assertEqual(lst["RRF (shown 255)"]["length_max"], 255)
        self.assertEqual(lst["RRF (full fused list)"]["list_unavailable"], 0)
        gap = {r["source"]: r for r in T2["own_first_gap"]}
        self.assertEqual(gap["FSN"]["duplicate: first occurrence 1, export keeps a later one"], 1)
        for r in gap.values():
            self.assertEqual((r["other (unexplained)"], r["visible_but_not_measured"]), (0, 0))
        ms = self.W["mentions"]
        for r in T2["own_first_measured"]:
            s = next(k for k, v in P1C.LABEL.items() if v == r["source"])
            truth = sum(self.W["lists"][m["case_id"]][s][0] == m["gold"] for m in ms)
            self.assertEqual(r["unrestricted_first_correct_exact"], truth)
            far = sum(self.W["lists"][m["case_id"]][s][0] == m["gold"] and not 1 <= m["gold_rank"] <= 20 for m in ms)
            self.assertEqual(gap[r["source"]]["gold at Drex rank 21-255"] + gap[r["source"]]["gold absent from Drex's 255 "
                                                                                             "options"], far)

    def test_g4(self):
        T2 = self.R["tables2"]
        ms = self.W["mentions"]
        pres = {r["subgroup"]: r for r in T2["g4_presence"]}
        n21 = sum(m["gold_rank"] > 20 for m in ms)
        n0 = sum(m["gold_rank"] == 0 for m in ms)
        self.assertGreater(n0, 1)
        self.assertGreater(n21, 0)
        self.assertEqual(pres["Drex rank 21-255"]["n"], n21)
        ab = pres["absent from Drex's 255 options"]
        self.assertEqual(ab["n"], n0)
        self.assertEqual((ab["truncated_at_255"], ab["missing_from_full_fused_list"], ab["full_list_unknown"]),
                         (self.W["full_expect"]["truncated"], self.W["full_expect"]["missing"], 0))
        for r in T2["g4_rank_bins"]:
            self.assertEqual(sum(r[c] for c in P2.G4_COLS), r["n"])
            if r["list"] == "RRF (shown 255)":
                self.assertEqual(r["absent"], r["n"] if r["subgroup"].startswith("absent") else 0)
        csv_far = next(r for r in T2["g4_rank_bins"] if r["list"] == "CSV" and r["subgroup"] == "Drex rank 21-255")
        truth = sum(m["gold"] in self.W["lists"][m["case_id"]]["csv"] for m in ms if m["gold_rank"] > 20)
        self.assertEqual(csv_far["present_rank_le_500"], truth)

    def test_paired_comparisons(self):
        rows = self.R["tables2"]["paired_comparisons"]
        self.assertEqual(len(rows), 21)
        self.assertEqual([r["comparison"] for r in rows[-3:]], ["R1 K10 vs R1 K5", "R1 K20 vs R1 K5", "R1 K20 vs R1 K10"])
        D, P = self.R["D"], self.R["P"]
        boot = P1C.Boot(np, D["group"])
        gold, drex = D["gold"], D["codes"][:, 0]
        _, fs = P1C.fsn_syn_policy(np, P[5]["code"], drex, gold, 5)
        st = boot.stats(fs.astype(int) - (drex == gold).astype(int))
        r = next(r for r in rows if r["K"] == 5 and r["comparison"] == "FSN+SYN agreement vs Drex")
        self.assertEqual((r["net"], r["ci_low_pp"], r["ci_high_pp"], r["pp_without_best_note"]),
                         (st["net"], st["ci_low_pp"], st["ci_high_pp"], st["pp_without_best_note"]))
        for r in rows:
            self.assertEqual(r["fixes_vs_second"] - r["breaks_vs_second"], r["net"])
            self.assertEqual(r["first_correct"] - r["second_correct"], r["net"])
        r1 = {K: int((self.R["F"]["picks"][("R1", K)] == gold).sum()) for K in (5, 10, 20)}
        r = rows[-2]
        self.assertEqual((r["first_correct"], r["second_correct"]), (r1[20], r1[5]))
        # the Phase 1C.1 bootstrap rows are kept unchanged
        self.assertEqual(json.dumps(self.R["T_old"]["bootstrap"], default=P1C.jsonable),
                         json.dumps(self.prior["tables"]["bootstrap"], default=P1C.jsonable))

    def test_controls_identity(self):
        rows = self.R["tables2"]["controls_interpretation"]
        dm = [r for r in rows if r["control"].startswith("disagreement-matched")]
        self.assertTrue(dm and all(r["expected_breaks"] == r["observed_breaks"] for r in dm))
        self.assertTrue(all(r["interpretable_for"].startswith("fixes only") for r in dm))
        bad = [dict(r) for r in self.R["T_old"]["controls"]]
        j = next(k for k, r in enumerate(bad) if r["control"].startswith("disagreement-matched"))
        bad[j]["expected_breaks"] += 1
        p = P1C.Parity()
        P2.controls_check(np, self.R["D"], self.R["P"], {"controls": bad}, self.R["ks"], p)
        self.assertEqual(len(p.failures), 1)

    def test_correlation_rows(self):
        rows = {r["population"]: r for r in self.R["tables2"]["confidence_margin_correlation"]}
        D = self.R["D"]
        self.assertEqual(rows["all mentions"]["n_unique_mentions"], D["n"])
        self.assertEqual(rows["Drex correct"]["n_unique_mentions"] + rows["Drex wrong"]["n_unique_mentions"], D["n"])
        x, y = D["p"][:, 0], D["p"][:, 0] - D["p"][:, 1]
        self.assertAlmostEqual(rows["all mentions"]["pearson"], round(float(np.corrcoef(x, y)[0, 1]), 4))

    def test_fixes_breaks_and_groups(self):
        T2, D = self.R["tables2"], self.R["D"]
        gold, drex = D["gold"], D["codes"][:, 0]
        for K in (5, 10, 20):
            r1 = self.R["F"]["picks"][("R1", K)]
            fx, br = (drex != gold) & (r1 == gold), (drex == gold) & (r1 != gold)
            pref = {r["population"]: r for r in T2["r1_fix_break_preferences"] if r["K"] == K}
            self.assertEqual((pref["R1 fixes"]["n"], pref["R1 breaks"]["n"]), (int(fx.sum()), int(br.sum())))
            for s in P1C.SOURCES:
                self.assertEqual(pref["R1 fixes"][f"{P1C.LABEL[s]}_prefers_gold"],
                                 int((fx & (self.R["P"][K]["code"][s] == gold)).sum()))
            for summ in (r for r in T2["r1_fsn_syn_summary"] if r["K"] == K):
                self.assertEqual(summ["both_prefer_target"] + summ["only_FSN"] + summ["only_SYN"] + summ["neither"],
                                 summ["n"])
            for st in ("RRF+CSV+FSN+SYN", "CSV+FSN+SYN"):
                g = [r for r in T2["groups_vs_r1"] if r["K"] == K and r["set"] == st]
                self.assertEqual(sum(r["n"] for r in g), D["n"])
                self.assertEqual(g[3]["r1_fixes"], 0)
                for r in g[1:]:
                    self.assertEqual(r["r1_fixes"] + r["r1_kept_drex_wrong"] + r["r1_switched_to_another_wrong"], r["n"])

    def test_g2_populations_and_missingness(self):
        T2, D, meta = self.R["tables2"], self.R["D"], self.R["meta_g2"]
        self.assertEqual(meta["K"], 20)
        sz = meta["sizes"]
        g2 = next(r for r in self.R["T_old"]["F_groups_vs_R1"] if r["K"] == 20 and r["set"] == "S4"
                  and r["group"].startswith("2"))
        self.assertEqual((sz["A"] + sz["B"], sz["C"] + sz["D"], sz["A"]), (g2["n"], sz["B"], g2["r1_fixes"]))
        self.assertGreater(sz["B"], 0)
        for r in T2["g2_support"]:
            self.assertEqual(r["both_present"] + r["only_gold_missing"] + r["only_pick_missing"] + r["both_missing"], r["n"])
            self.assertEqual(r["rank501_compared"], r["n"] - r["both_missing"])
        for r in T2["g2_partition"]:
            self.assertEqual(r["r1_kept_drex_wrong_code"] + r["r1_switched_to_another_wrong_code"], r["n"])
            self.assertEqual(r["switched_gold_promoted_above_drex_pick_third_code_won"]
                             + r["switched_gold_not_above_drex_pick"], r["r1_switched_to_another_wrong_code"])
        for r in T2["g2_distributions"]:
            self.assertEqual(sum(v for k, v in r.items() if k not in ("population", "measure", "n")), r["n"], r["measure"])
        # C is B with at least two unfused sources favouring gold (rank-501), recomputed here
        gi = np.where((D["g_rank"] >= 1) & (D["g_rank"] <= 20), D["g_rank"] - 1, 0)
        ar = np.arange(D["n"])
        k = sum((1 / np.sqrt(D["ranks"][s][ar, gi]) > 1 / np.sqrt(D["ranks"][s][:, 0])).astype(int) for s in P1C.UNFUSED)
        r1 = self.R["F"]["picks"][("R1", 20)]
        g2m = (D["codes"][:, 0] != D["gold"]) & (D["g_rank"] <= 20) & (D["g_rank"] >= 2) & \
            np.any([self.R["P"][20]["code"][s] == D["gold"] for s in P1C.SOURCES], axis=0)
        self.assertEqual(sz["C"], int((g2m & (r1 != D["gold"]) & (k >= 2)).sum()))

    def test_score_reconstruction(self):
        meta = self.R["meta_g2"]
        self.assertEqual(meta["missing_fields"], [])
        self.assertLess(meta["max_decomposition_error"], P2.SCORE_TOL)
        self.assertLess(meta["max_full_score_error"], P2.SCORE_TOL)
        dec = self.R["tables2"]["g2_decomposition"]
        self.assertTrue(any(r["difference"] == "gold minus R1 winner" for r in dec))
        a = next(r for r in dec if r["population"] == "A" and r["difference"] == "gold minus R1 winner")
        self.assertEqual((a["total_mean"], a["total_median"]), (0.0, 0.0))      # in A gold is the winner

    def test_tampered_coefficient_stops(self):
        copy = self.W["root"] / "tamper_coef"
        shutil.copytree(self.exp, copy, ignore=shutil.ignore_patterns("phase1c_*"))
        fit = next(copy.glob("fit_*"))
        S = json.loads((fit / "summary.json").read_text())
        f0 = S["results"]["R1_K20"]["folds"][0]
        f0["w_raw"][3] += 0.5
        f0["w_std"][3] += 0.5 * f0["sd"][3]
        (fit / "summary.json").write_text(json.dumps(S))
        with self.assertRaises(P1C.Phase1CError):
            run2(copy, self.W["root"] / "out_tc", "--original-checks")
        fails = json.loads((self.W["root"] / "out_tc" / "parity_failures.json").read_text())["failures"]
        self.assertEqual({f["kind"] for f in fails}, {"score reconstruction"})
        self.assertFalse((self.W["root"] / "out_tc" / "report.md").exists())

    def test_tampered_probability_stops(self):
        root = self.W["root"] / "tamper_prob"
        shutil.copytree(self.exp, root / "exp", ignore=shutil.ignore_patterns("phase1c_*"))
        shutil.copytree(Path(json.loads((self.exp / "export_meta.json").read_text())["win_run"]), root / "run")
        rows = [json.loads(x) for x in (root / "run" / "predictions_DREX.jsonl").read_text().splitlines()]
        m = self.W["mentions"][0]
        pr = rows[0]["probabilities"]
        pr[m["codes"][0]], pr[m["codes"][1]] = pr[m["codes"][1]] * 0.5, pr[m["codes"][0]]
        (root / "run" / "predictions_DREX.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        meta = json.loads((root / "exp" / "export_meta.json").read_text())
        meta.update(win_run=str(root / "run"), win_predictions_sha256=P1C.sha256(root / "run" / "predictions_DREX.jsonl"))
        (root / "exp" / "export_meta.json").write_text(json.dumps(meta))
        with self.assertRaises(P1C.Phase1CError):
            run2(root / "exp", root / "out", "--original-checks")
        fails = {f["check"] for f in json.loads((root / "out" / "parity_failures.json").read_text())["failures"]}
        self.assertIn("saved probabilities differ from the export's p500", fails)
        self.assertTrue(any(f.startswith("Drex top 20 from the saved probabilities") for f in fails))

    def test_prior_mismatch_and_provenance(self):
        copy = self.W["root"] / "tamper_prior"
        shutil.copytree(self.exp, copy)
        pf = copy / "phase1c_20000101T000000Z" / "summary.json"
        S = json.loads(pf.read_text())
        S["tables"]["A_complementarity"][0]["OS"] += 1
        pf.write_text(json.dumps(S))
        with self.assertRaises(P1C.Phase1CError):
            run2(copy, self.W["root"] / "out_tp", "--original-checks")
        fails = json.loads((self.W["root"] / "out_tp" / "parity_failures.json").read_text())["failures"]
        self.assertEqual([f["check"] for f in fails],
                         [f"table A_complementarity: rows differing from the prior run "
                          f"({len(S['tables']['A_complementarity'])} rows)"])
        S2 = json.loads(pf.read_text())
        S2["provenance"]["options"]["ks"] = [5]
        pf.write_text(json.dumps(S2))
        with self.assertRaises(P1C.Phase1CError):              # an explicit folder must match by provenance
            run2(copy, self.W["root"] / "out_tp2", "--phase1c1-dir", str(pf.parent))

    def test_without_original_checks(self):
        out, R2 = run2(self.exp, self.W["root"] / "out_noorig")
        sk = [x for x in R2["parity"].items if x["ok"] is None]
        self.assertEqual(sorted({x["kind"] for x in sk}), ["original", "original audit"])
        self.assertNotIn("g4_presence", R2["tables2"])
        self.assertEqual(len(R2["tables2"]["paired_comparisons"]), 21)

    def test_historical_profile_separate(self):
        out = self.W["root"] / "out_hist"
        with self.assertRaises(P1C.Phase1CError):            # fictional data cannot match IH-CA history
            run2(self.exp, out, "--original-checks", "--validate-historical")
        fails = json.loads((out / "parity_failures.json").read_text())["failures"]
        self.assertTrue(fails)
        self.assertTrue({f["kind"] for f in fails} <= {"historical IH-CA", "historical IH-CA (1C.2)"})
        allc = json.loads((out / "parity_failures.json").read_text())["all_checks"]
        self.assertTrue(any(x["kind"] == "derived expectation" and x["ok"] is False for x in allc))

    def test_outputs_and_no_ids(self):
        names = {p.name for p in self.out.iterdir()}
        for f in ("summary.json", "report.md", "report_appendix.md", "report_phase1c1.md", "report_phase1c1_appendix.md",
                  "p1c2_paired_comparisons.csv", "p1c2_g2_decomposition.csv", "p1c2_g4_presence.csv", "p1c_H_ranking.csv",
                  "server_only"):
            self.assertIn(f, names)
        for f in ("p1c2_g2_mentions.csv", "p1c2_g4_mentions.csv", "p1c2_own_first_gaps.csv", "p1c_mentions.csv"):
            self.assertTrue((self.out / "server_only" / f).is_file(), f)
        ids = {m["case_id"] for m in self.W["mentions"]} | {m["note"] for m in self.W["mentions"]}
        for p in self.out.iterdir():
            if p.is_file():
                text = p.read_text()
                self.assertEqual([x for x in ids if x in text], [], p.name)
                self.assertNotIn("fictional option", text)                 # option text never written
        S = json.loads((self.out / "summary.json").read_text())
        for k in ("command", "scripts_sha256", "inputs_sha256", "original_files", "git", "numpy", "seed"):
            self.assertTrue(k in S["provenance"] or k in S["provenance"]["options"], k)
        with open(self.out / "p1c2_paired_comparisons.csv") as fh:
            hdr = next(csv.reader(fh))
        for c in ("first_correct", "second_correct", "first_accuracy", "second_accuracy", "fixes_vs_second",
                  "breaks_vs_second", "net", "diff_pp", "ci_low_pp", "ci_high_pp", "net_without_best_note",
                  "pp_without_best_note"):
            self.assertIn(c, hdr)

    def test_correction_tables(self):
        T2, T = self.R["tables2"], self.R["T_old"]
        for r in T2["corr2_r1_fixes_unfused_support"]:
            self.assertEqual(sum(r[f"favouring_{k}"] for k in range(4)), r["R1_fixes"])
        self.assertEqual({r["K"] for r in T2["corr2_r1_fixes_unfused_support"]}, {5, 10, 20})
        self.assertTrue(all(r["net"] > 0 for r in T2["corr1_positive_net_bands"]))
        self.assertEqual(len(T2["corr1_positive_net_bands"]), sum(1 for r in T["B_confidence"] if r["net"] > 0))
        meth = {r["method"] for r in T2["corr3_correct_by_K"]}
        self.assertTrue({"Drex", "R1", "R2", "R3"} <= meth)
        for r in T2["corr6_three_measures"]:
            self.assertEqual(r["fallback_correct"], r["correct_votes"] + r["drex_correct_on_abstentions"])
            self.assertLessEqual(r["accuracy_abstentions_wrong"], r["fallback_accuracy"])

    def test_import_has_no_side_effects(self):
        r = subprocess.run([sys.executable, "-c", "import ihca_phase1c2"], cwd=HERE, capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "", ""))


if __name__ == "__main__":
    unittest.main()
