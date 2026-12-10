#!/usr/bin/env python3
"""Failure analysis of the LLM picker: the retriever's top K against the decision models' (DMs') top K, entity by entity.

  python failure_analysis.py --retriever-dir PICKER_RESULTS_DIR/LLM15k_on_retriever_fusion \
      --dm-dir PICKER_RESULTS_DIR/LLM15k_on_DM_nonote --source rrf_csv+fsn+syn

Reads two finished picker folders of the same entities: one built with --candidates retriever, one with DM candidates
(DREX, MEDDECIDER31), plus the DM run the second was built from (for the DMs' probabilities) and the code descriptions.
Reads only; writes a new folder (--out-dir, default <dm-dir>/failure_analysis_<UTC time>) holding
  report.md          the analyses below, as tables with a short explanation each
  entity_table.csv   one row per entity: reference code, ranks, the DMs' top-1 and confidence, and per list and K the
                     LLM's pick, whether it is right, the positions of the pick and of the reference code
Prints only where it saved them. Codes, ids and counts only: never entity text, note text or descriptions.

The analyses (K = --ks, default 10,20 for 2-4; every K for 5):
  1  overview: each list x K, recall, LLM accuracy (95% Wilson interval), accuracy when the reference code is shown
  2  harder lists or harder entities: each pair of lists at the same K, on all entities and on the entities whose
     reference code is in both lists (2x2 table, exact McNemar test); entities whose code only one list holds; lists
     holding the same codes in another order; accuracy by the retriever's rank of the reference code (entity
     difficulty measured outside the lists); accuracy by the reference code's position in the list; how often the
     LLM keeps the list's first code
  3  what makes a list hard: per list, the codes close to the reference code (same 3-character category, parent or
     child, same chapter, same description, word overlap of the descriptions); the same measures paired on the
     entities in both lists; accuracy by those measures
  4  how the LLM goes wrong: a wrong pick against the reference code (parent = less specific, child = more specific,
     sibling, same chapter, other chapter, outside the list, no answer), next to the DMs' and the retriever's own
     wrong first codes; "unspecified" codes among the near misses
  5  when the LLM helps: fixed / broke by the DM's confidence (its top-1 probability), and a gate that keeps the DM's
     code when the DM is confident and takes the LLM's otherwise, with the threshold chosen on other notes
     (cross-validation by note_id, so no note is in both the choosing and the testing part)
  6  how similar the lists are: shared codes in the top 1/3/5/10/20, same first code, shared categories, Kendall's
     tau of the shared codes' order; Cohen's kappa of right/wrong (right code in the top K, first code right, LLM
     pick right); the LLM's accuracy on both lists by the share of codes they have in common
Standard library only.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from decision_eval import load_descriptions  # noqa: E402
from picker_report import chapter, dotless  # noqa: E402

RETRIEVER = "RETRIEVER"
SHOW = {"RETRIEVER": "Retriever", "DREX": "DM - Drex", "MEDDECIDER31": "DM - MedDecider", "MEDDECIDER27": "DM - MedDecider-27B",
        "ELEPHANT": "DM - Elephant", "CLEF": "DM - Clef", "BIODECISION": "DM - BioDecision"}
SHORT = {"RETRIEVER": "retr", "DREX": "drex", "MEDDECIDER31": "med31", "MEDDECIDER27": "med27", "ELEPHANT": "eleph",
         "CLEF": "clef", "BIODECISION": "biodec"}
STOP_WORDS = {"of", "the", "and", "or", "in", "a", "an", "to", "by", "for", "as", "on", "at"}
RELATIONS = ["parent (less specific)", "child (more specific)", "sibling (same category)", "same chapter",
             "other chapter", "outside the list", "no answer"]


def stop(msg):
    sys.exit(f"STOPPED: {msg}")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def show(lst):
    return SHOW.get(lst, lst)


# ---- statistics -------------------------------------------------------------------------------------------------------
def wilson(x, n, z=1.96):
    if not n:
        return None, None
    p, z2 = x / n, z * z
    den = 1 + z2 / n
    mid = (p + z2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def mcnemar(b, c):
    """Exact two-sided McNemar p-value from the discordant counts b and c (binomial, p = 0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def f3(x):
    return "N/A" if x is None else f"{x:.3f}"


def share(x, n):
    return "N/A" if not n else f"{x / n:.3f}"


def pval(p):
    return "N/A" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


def table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


# ---- inputs -----------------------------------------------------------------------------------------------------------
def load_picker(folder, source):
    """settings, counts, {list: {entity_id: truth row}}, {(list, k): {entity_id: prediction row}}, notes on configs."""
    folder = Path(folder).resolve()
    meta_path = folder / "build_meta.json"
    if not meta_path.is_file():
        stop(f"{folder} has no build_meta.json (is it a picker folder?)")
    meta = json.loads(meta_path.read_text())
    s = meta["settings"]
    if source not in s["sources"]:
        stop(f"{folder} was built without source {source} (it has {' '.join(s['sources'])})")
    truth = {}
    for line in open(folder / "truth.jsonl", encoding="utf8"):
        t = json.loads(line)
        if t["source"] == source:
            truth.setdefault(t["dm"], {})[t["entity_id"]] = t
    preds, absent, batch = {}, [], {}
    for c in meta["counts"]:
        if c["source"] != source:
            continue
        lst = c["dm"]
        for k in c["ks"]:
            path = folder / "predictions" / f"{source}__{lst}__k{k}.jsonl"
            if not path.is_file():
                absent.append(f"{lst} K={k}")
                continue
            rows = {}
            for line in open(path, encoding="utf8"):
                if line.strip():
                    p = json.loads(line)
                    if p["entity_id"] in rows:
                        stop(f"{path} lists entity {p['entity_id']} twice")
                    rows[p["entity_id"]] = p
            built = set(truth.get(lst, {}))
            if set(rows) != built:
                stop(f"{path} does not cover the built entities ({len(built - set(rows))} missing, "
                     f"{len(set(rows) - built)} extra); let that run finish or rerun it")
            preds[(lst, k)] = rows
            pmeta = path.with_name(path.name + ".meta.json")
            batch[(lst, k)] = json.loads(pmeta.read_text())["model"].get("batch_size", 1) if pmeta.is_file() else "unknown"
    return {"dir": folder, "settings": s, "counts": [c for c in meta["counts"] if c["source"] == source],
            "truth": truth, "preds": preds, "absent": absent, "batch": batch}


def request_ids(dm_folder, source, order, expected_sha):
    """entity_id -> request_id of the DM run's requests for this source and order, from its requests.jsonl (checked
    against the picker build). Only the ids are kept. The join picker_build.py uses: prediction rows of older DM runs
    hold no source or order of their own."""
    path = Path(dm_folder) / "requests.jsonl"
    if not path.is_file():
        stop(f"{path} not found (the DM run this picker folder was built from)")
    if sha256(path) != expected_sha:
        stop(f"{path} has changed since the picker build (sha256 differs)")
    out = {}
    for line in open(path, encoding="utf8"):
        if line.strip():
            r = json.loads(line)
            if r["source"] == source and r["order"] == order:
                out[r["entity_id"]] = r["request_id"]
    return out


def dm_confidence(dm_folder, dm, req_of, expected_sha):
    """entity_id -> (probabilities, top-1 probability, top-1 minus second) from the DM run's predictions_<DM>.jsonl,
    joined on request_id. A request run twice (a retry) keeps its last ok row, as picker_build.py does."""
    path = Path(dm_folder) / f"predictions_{dm}.jsonl"
    if not path.is_file():
        stop(f"{path} not found (the DM run this picker folder was built from)")
    if sha256(path) != expected_sha:
        stop(f"{path} has changed since the picker build (sha256 differs)")
    wanted = {rid: e for e, rid in req_of.items()}
    out = {}
    for line in open(path, encoding="utf8"):
        if not line.strip():
            continue
        p = json.loads(line)
        e = wanted.get(p.get("request_id"))
        if e is None or p.get("status") != "ok":
            continue
        vals = sorted(p["probabilities"].values(), reverse=True)
        out[e] = (p["probabilities"], vals[0], vals[0] - (vals[1] if len(vals) > 1 else 0.0))
    return out


def kappa(xa, xb):
    """Cohen's kappa of two yes/no ratings of the same items; None when chance agreement is 1."""
    n = len(xa)
    if not n:
        return None
    po = sum(x == y for x, y in zip(xa, xb)) / n
    pa, pb = sum(xa) / n, sum(xb) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return None if pe == 1 else (po - pe) / (1 - pe)


def kendall(la, lb):
    """Kendall's tau (tau-a) of the order of the codes both lists hold; None with fewer than 2 shared codes."""
    pos_b = {c: i for i, c in enumerate(lb)}
    shared = [pos_b[c] for c in la if c in pos_b]   # positions in B, in A's order
    m = len(shared)
    if m < 2:
        return None
    s = sum((shared[j] > shared[i]) - (shared[j] < shared[i]) for i in range(m) for j in range(i + 1, m))
    return s / (m * (m - 1) / 2)


def words(text):
    return frozenset(w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP_WORDS)


def jaccard(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


# ---- per-entity measures ----------------------------------------------------------------------------------------------
def relation(pick, gt, shown=None):
    """How a wrong code relates to the reference code; None when it is right."""
    if not pick:
        return "no answer"
    if pick == gt:
        return None
    if shown is not None and pick not in shown:
        return "outside the list"
    if gt.startswith(pick):
        return "parent (less specific)"
    if pick.startswith(gt):
        return "child (more specific)"
    if pick[:3] == gt[:3]:
        return "sibling (same category)"
    if chapter(pick) is not None and chapter(pick) == chapter(gt):
        return "same chapter"
    return "other chapter"


def closeness(shown, gt, desc_words):
    """Codes of a list that are close to the reference code (counted over the other codes of the list)."""
    others = [c for c in shown if c != gt]
    gw = desc_words.get(gt)
    jac = [jaccard(gw, desc_words[c]) for c in others if gw is not None and c in desc_words]
    return {"siblings": sum(c[:3] == gt[:3] for c in others),
            "parent_child": any(gt.startswith(c) or c.startswith(gt) for c in others),
            "same_chapter": sum(c[:3] != gt[:3] and chapter(c) is not None and chapter(c) == chapter(gt) for c in others),
            "same_desc": sum(gw is not None and desc_words.get(c) == gw for c in others),
            "max_overlap": max(jac) if jac else None}


def rank_bin(r):
    if r is None:
        return "not in the list"
    for hi, name in ((1, "1"), (3, "2-3"), (5, "4-5"), (10, "6-10"), (20, "11-20")):
        if r <= hi:
            return name
    return "21 and below"


RANK_BINS = ["1", "2-3", "4-5", "6-10", "11-20", "21 and below", "not in the list"]


def sib_bin(n):
    return "0" if n == 0 else "1" if n == 1 else "2" if n == 2 else "3-4" if n <= 4 else "5+"


SIB_BINS = ["0", "1", "2", "3-4", "5+"]


def overlap_bin(x):
    if x is None:
        return "no description"
    for hi, name in ((0.2, "<0.2"), (0.4, "0.2-0.4"), (0.6, "0.4-0.6"), (0.8, "0.6-0.8")):
        if x < hi:
            return name
    return ">=0.8"


OVERLAP_BINS = ["<0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", ">=0.8", "no description"]


# ---- the gate (analysis 5) --------------------------------------------------------------------------------------------
def best_threshold(rows):
    """rows: (confidence, dm_right, llm_right). The threshold t (LLM when confidence < t, else the DM) with the most
    right answers; a tie goes to the lower t (fewer overrides). -inf = always the DM, inf = always the LLM."""
    rows = sorted(rows)
    n = len(rows)
    llm_before = [0] * (n + 1)
    for i, (_, _, lr) in enumerate(rows):
        llm_before[i + 1] = llm_before[i] + lr
    dm_after = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        dm_after[i] = dm_after[i + 1] + rows[i][1]
    best_i, best = 0, -1
    for i in range(n + 1):
        if 0 < i < n and rows[i - 1][0] == rows[i][0]:
            continue   # a cut only between different confidences
        right = llm_before[i] + dm_after[i]
        if right > best:
            best_i, best = i, right
    return -math.inf if best_i == 0 else (rows[best_i][0] if best_i < n else math.inf)


def describe_thresholds(ts):
    """The thresholds chosen in the folds, in words."""
    finite = [t for t in ts if math.isfinite(t)]
    parts = [f"{min(finite):.3f}-{max(finite):.3f}" if len(finite) > 1 and min(finite) != max(finite)
             else f"{finite[0]:.3f}"] if finite else []
    for value, name in ((-math.inf, "always DM"), (math.inf, "always LLM")):
        if value in ts:
            parts.append(f"{name} in {ts.count(value)} of {len(ts)} folds")
    return "; ".join(parts)


def note_folds(note_of, folds, seed):
    """entity -> fold: whole notes are shuffled (seeded) and dealt round-robin, so no note is in two folds."""
    notes_sorted = sorted(set(note_of.values()), key=str)
    random.Random(seed).shuffle(notes_sorted)
    fold_note = {nid: i % folds for i, nid in enumerate(notes_sorted)}
    return {e: fold_note[nid] for e, nid in note_of.items()}


def gate_cv(ents, conf, dm_right, llm_right, fold_of, folds):
    """Cross-validated gate: per fold, the threshold chosen on the other folds. Returns per-entity right/override
    and the thresholds."""
    right, override, thresholds = {}, {}, []
    for f in range(folds):
        train = [(conf[e], dm_right[e], llm_right[e]) for e in ents if fold_of[e] != f]
        test = [e for e in ents if fold_of[e] == f]
        if not test:
            continue
        t = best_threshold(train)
        thresholds.append(t)
        for e in test:
            override[e] = conf[e] < t
            right[e] = llm_right[e] if override[e] else dm_right[e]
    return right, override, thresholds


# ---- main -------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retriever-dir", required=True, help="picker folder built with --candidates retriever")
    ap.add_argument("--dm-dir", required=True, help="picker folder built on DM candidates (DREX, MEDDECIDER31)")
    ap.add_argument("--source", default="rrf_csv+fsn+syn")
    ap.add_argument("--ks", default="10,20", help="the K values for analyses 2-4 (default 10,20); 5 uses every K")
    ap.add_argument("--folds", type=int, default=5, help="cross-validation folds for the gate (default 5)")
    ap.add_argument("--seed", type=int, default=0, help="seed for the note-to-fold assignment (default 0)")
    ap.add_argument("--out-dir", default=None, help="a new folder (default <dm-dir>/failure_analysis_<UTC time>)")
    args = ap.parse_args()
    try:
        main_ks = sorted({int(k) for k in args.ks.replace(" ", ",").split(",") if k})
    except ValueError:
        stop(f"--ks must be numbers such as 10,20 (got {args.ks!r})")
    if not main_ks or min(main_ks) < 1:
        stop("--ks needs at least one K of 1 or more")
    if args.folds < 2:
        stop("--folds must be 2 or more")

    R = load_picker(args.retriever_dir, args.source)
    D = load_picker(args.dm_dir, args.source)
    if R["settings"].get("candidates") != "retriever" or list(R["truth"]) != [RETRIEVER]:
        stop(f"{R['dir']} is not a --candidates retriever build")
    if D["settings"].get("candidates", "dm") != "dm":
        stop(f"{D['dir']} is not a build on DM candidates")
    dms = [d for d in D["settings"]["dms"] if d in D["truth"]]
    if not dms:
        stop(f"{D['dir']} has no DM entities for {args.source}")
    lists = [RETRIEVER] + dms
    truth = {RETRIEVER: R["truth"][RETRIEVER], **{d: D["truth"][d] for d in dms}}
    preds = {**R["preds"], **D["preds"]}
    batch = {**R["batch"], **D["batch"]}
    ks_of = {lst: sorted(k for (l2, k) in preds if l2 == lst) for lst in lists}
    if not any(ks_of.values()):
        stop("no finished predictions in either folder")

    # the same entities with the same reference code and the same retriever ranks in both folders (the same data)
    ents = sorted(set.intersection(*(set(truth[l]) for l in lists)))
    if not ents:
        stop("the two folders have no entity in common")
    lost = {l: len(truth[l]) - len(ents) for l in lists if len(truth[l]) != len(ents)}
    for e in ents:
        gts = {dotless(truth[l][e]["gt_code"]) for l in lists}
        if len(gts) != 1:
            stop(f"entity {e} has different reference codes in the two folders: are they built on the same data?")
        ranks = {truth[l][e]["retriever_rank"] for l in lists}
        if len(ranks) != 1:
            stop(f"entity {e} has different retriever ranks in the two folders: are they built on the same data?")
    gt = {e: dotless(truth[RETRIEVER][e]["gt_code"]) for e in ents}
    retr_rank = {e: truth[RETRIEVER][e]["retriever_rank"] for e in ents}

    # code descriptions (only their words are used, for the closeness measures; never written out)
    s = D["settings"]
    desc_path = Path(s["descriptions"])
    # the DM build's sha256, or the one picker_build.py checked when the file had changed since (descriptions_sha256_now)
    if not desc_path.is_file() or sha256(desc_path) not in {s["descriptions_sha256"], s.get("descriptions_sha256_now")}:
        stop(f"{desc_path} is missing or has changed since the picker build (sha256 differs)")
    desc_words, unspec = {}, {}
    for code, text in load_descriptions(desc_path).items():
        c = dotless(code)
        desc_words.setdefault(c, words(text))
        unspec.setdefault(c, "unspecified" in text.lower())

    # the DMs' confidence, from the DM run the picker folder was built from
    conf = {}
    req_of = request_ids(s["dm_run"], args.source, s["order"], s["requests_sha256"])
    for d in dms:
        c = dm_confidence(s["dm_run"], d, req_of, s["predictions_sha256"][d])
        missing = [e for e in ents if e not in c]
        if missing:
            stop(f"{len(missing)} entities have no {d} result in {s['dm_run']} (first: {missing[:3]})")
        for e in ents:
            probs, p1, _ = c[e]
            top1 = dotless(truth[d][e]["dm_top1"])
            got = next((v for k2, v in probs.items() if dotless(k2) == top1), None)
            if got is None or abs(got - p1) > 1e-12:
                stop(f"{d}'s top-1 for {e} in truth.jsonl is not its highest probability; report it as a bug")
        conf[d] = {e: c[e][1:] for e in ents}

    # per list x K x entity: the pick, right, positions, relation, closeness of the list
    cell = {}
    for (lst, k), rows in preds.items():
        cur = {}
        for e in ents:
            p = rows[e]
            if dotless(p["icd_code"]) != gt[e]:
                stop(f"{lst} K={k}: entity {e} has another reference code in its predictions; report it as a bug")
            shown = [dotless(c) for c in p["top_k"]]
            pick = dotless(p["llm_icd_code"])
            rank = truth[lst][e]["dm_rank"]
            gt_pos = shown.index(gt[e]) + 1 if gt[e] in shown else None
            if (gt_pos is not None) != (rank is not None and rank <= k) or (gt_pos is not None and gt_pos != rank):
                stop(f"{lst} K={k}: entity {e}: the list in the predictions does not match truth.jsonl; report it as a bug")
            cur[e] = {"shown": shown, "pick": pick, "right": pick == gt[e], "gt_pos": gt_pos,
                      "pick_pos": shown.index(pick) + 1 if pick in shown else None,
                      "rel": relation(pick, gt[e], set(shown)), "note_id": p.get("note_id", e)}
            if k in main_ks and gt_pos is not None:
                cur[e]["close"] = closeness(shown, gt[e], desc_words)
        cell[(lst, k)] = cur
    note_of = {e: next(iter(cell.values()))[e]["note_id"] for e in ents}
    dm_right = {d: {e: dotless(truth[d][e]["dm_top1"]) == gt[e] for e in ents} for d in dms}
    retr_right = {e: retr_rank[e] == 1 for e in ents}
    n = len(ents)

    out = Path(args.out_dir).resolve() if args.out_dir else \
        D["dir"] / f"failure_analysis_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if out.exists() and any(out.iterdir()):
        stop(f"{out} is not empty; use a new --out-dir")
    md = []

    # ---- header: what was compared ----
    md.append(f"# LLM picker failure analysis: {args.source}\n")
    md.append(f"Made {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by failure_analysis.py. "
              f"Entities: {n} (in both folders).\n")
    md.append(f"- Retriever folder: `{R['dir']}`\n- DM folder: `{D['dir']}` (DM run `{s['dm_run']}`, "
              f"DM order from the {s['order']} requests)")
    keys = ["note", "max_note_chars", "note_window", "notes_sha256", "entity_text", "max_new_tokens", "stop_tokens", "llm_model",
            "format", "descriptions_sha256"]
    rows = []
    for key in keys:
        a = R["settings"].get(key, "expanded" if key == "entity_text" else None)
        b = D["settings"].get(key, "expanded" if key == "entity_text" else None)
        short = (lambda v: (v[:12] + "...") if isinstance(v, str) and key.endswith("sha256") and v else v)
        rows.append([key, short(a), short(b), "same" if a == b else "**DIFFERENT**"])
    md.append("\n" + table(["LLM setting", "retriever folder", "DM folder", ""], rows))
    sizes = sorted({str(v) for v in batch.values()})
    warns = []
    if any(r[3] != "same" for r in rows):
        warns.append("the two folders differ in an LLM setting above: their differences are not only the list")
    if len(sizes) > 1:
        warns.append(f"the runs used different batch sizes ({', '.join(sizes)}); bf16 picks can differ between them")
    if lost:
        warns.append("entities left out (not in both folders): " + ", ".join(f"{show(l)} {v}" for l, v in lost.items()))
    absent = [f"retriever folder: {a}" for a in R["absent"]] + [f"DM folder: {a}" for a in D["absent"]]
    if absent:
        warns.append("configs without predictions yet (left out): " + ", ".join(absent))
    md.append("\nLLM batch size: " + ", ".join(sizes) + ".")
    if warns:
        md.append("\n**Warnings:**\n" + "\n".join(f"- {w}" for w in warns))
    md.append(f"\nWithout the LLM, the first code is right: Retriever {share(sum(retr_right.values()), n)}, "
              + ", ".join(f"{show(d)} {share(sum(dm_right[d].values()), n)}" for d in dms) + ".")
    md.append("\nTerms: *shown* = the reference code is among the K codes the LLM sees (recall@K); *acc* = the LLM's "
              "pick is the reference code (exact, dots ignored); *acc when shown* = acc among the shown entities.")

    # ---- 1 overview ----
    md.append("\n## 1. Overview\n")
    rows = []
    for lst in lists:
        for k in ks_of[lst]:
            c = cell[(lst, k)]
            x = sum(v["right"] for v in c.values())
            shown_n = sum(v["gt_pos"] is not None for v in c.values())
            lo, hi = wilson(x, n)
            rows.append([show(lst), k, share(shown_n, n), f"{x / n:.3f} ({lo:.3f}-{hi:.3f})",
                         share(sum(v["right"] for v in c.values() if v["gt_pos"] is not None), shown_n),
                         share(sum(v["pick"][:3] == gt[e][:3] for e, v in c.items() if v["pick"]), n),
                         share(sum(v["pick"] == v["shown"][0] for v in c.values() if v["shown"]), n)])
    md.append(table(["List", "K", "Recall@K", "LLM acc (95% CI)", "Acc when shown", "Right category (3 characters)",
                     "Pick = the list's first code"], rows))

    # ---- 2 harder lists or harder entities ----
    md.append("\n## 2. Harder lists or harder entities?\n")
    md.append("### 2a. The same entities on two lists\n")
    md.append("Each pair of lists at the same K. *Both shown* keeps only the entities whose reference code is in both "
              "lists, so recall is the same on both sides: a difference there comes from the lists themselves "
              "(their other codes and their order), not from which entities they hold. p = exact McNemar test on "
              "the entities only one side gets right.\n")
    rows = []
    for a, b in combinations(lists, 2):
        for k in sorted(set(ks_of[a]) & set(ks_of[b]) & set(main_ks)):
            ca, cb = cell[(a, k)], cell[(b, k)]
            for subset, sel in (("all", ents),
                                ("both shown", [e for e in ents if ca[e]["gt_pos"] and cb[e]["gt_pos"]])):
                m = len(sel)
                both = sum(ca[e]["right"] and cb[e]["right"] for e in sel)
                only_a = sum(ca[e]["right"] and not cb[e]["right"] for e in sel)
                only_b = sum(cb[e]["right"] and not ca[e]["right"] for e in sel)
                rows.append([f"{show(a)} vs {show(b)}", k, subset, m, share(sum(ca[e]["right"] for e in sel), m),
                             share(sum(cb[e]["right"] for e in sel), m), both, only_a, only_b,
                             m - both - only_a - only_b, pval(mcnemar(only_a, only_b) if m else None)])
    md.append(table(["Lists A vs B", "K", "Entities", "n", "Acc A", "Acc B", "Both right", "Only A right",
                     "Only B right", "Neither", "p"], rows) if rows else "No pair of lists shares one of these K.")

    md.append("\n### 2b. Entities whose reference code only one list holds\n")
    md.append("Where a list's extra recall goes: the entities only list A shows, and how often the LLM picks the "
              "reference code there.\n")
    rows = []
    for a, b in combinations(lists, 2):
        for k in sorted(set(ks_of[a]) & set(ks_of[b]) & set(main_ks)):
            ca, cb = cell[(a, k)], cell[(b, k)]
            for x, y, cx in ((a, b, ca), (b, a, cb)):
                cy = cb if cx is ca else ca
                sel = [e for e in ents if cx[e]["gt_pos"] and not cy[e]["gt_pos"]]
                rows.append([f"only {show(x)} (not {show(y)})", k, len(sel), share(sum(cx[e]["right"] for e in sel), len(sel)),
                             f"{statistics.median([cx[e]['gt_pos'] for e in sel]):g}" if sel else "N/A"])
    md.append(table(["Reference code shown by", "K", "Entities", "LLM acc on that list",
                     "Median position of the reference code"], rows) if rows else "No pair of lists shares one of these K.")

    md.append("\n### 2c. The same codes in another order\n")
    md.append("Entities whose two lists hold exactly the same codes (as MedDecider re-ranks the retriever's top 10). "
              "Any difference here comes from the order alone.\n")
    rows = []
    for a, b in combinations(lists, 2):
        for k in sorted(set(ks_of[a]) & set(ks_of[b])):
            ca, cb = cell[(a, k)], cell[(b, k)]
            sel = [e for e in ents if set(ca[e]["shown"]) == set(cb[e]["shown"])]
            if not sel:
                continue
            same_order = sum(ca[e]["shown"] == cb[e]["shown"] for e in sel)
            only_a = sum(ca[e]["right"] and not cb[e]["right"] for e in sel)
            only_b = sum(cb[e]["right"] and not ca[e]["right"] for e in sel)
            rows.append([f"{show(a)} vs {show(b)}", k, len(sel), same_order, share(sum(ca[e]["right"] for e in sel), len(sel)),
                         share(sum(cb[e]["right"] for e in sel), len(sel)),
                         share(sum(ca[e]["pick"] == cb[e]["pick"] for e in sel), len(sel)), only_a, only_b,
                         pval(mcnemar(only_a, only_b))])
    md.append(table(["Lists A vs B", "K", "Same codes", "Of those, same order", "Acc A", "Acc B", "Same pick",
                     "Only A right", "Only B right", "p"], rows) if rows else "No two lists hold the same codes.")

    md.append("\n### 2d. Accuracy by the retriever's rank of the reference code\n")
    md.append("The retriever's rank measures how hard an entity is without looking at the list the LLM got. If two "
              "lists give the same accuracy within each row, their overall difference comes from which entities "
              "they hold, not from the lists.\n")
    cols = [(lst, k) for k in main_ks for lst in lists if k in ks_of[lst]]
    rows = []
    for bin_ in RANK_BINS:
        sel = [e for e in ents if rank_bin(retr_rank[e]) == bin_]
        if sel:
            rows.append([bin_, len(sel)] + [share(sum(cell[c][e]["right"] for e in sel), len(sel)) for c in cols])
    md.append(table(["Retriever rank", "n"] + [f"{show(l)} K={k}" for l, k in cols], rows))

    md.append("\n### 2e. Accuracy by the position of the reference code in the list the LLM saw\n")
    rows = []
    for lst, k in cols:
        c = cell[(lst, k)]
        row = [show(lst), k]
        for bin_ in RANK_BINS[:5]:
            sel = [e for e in ents if c[e]["gt_pos"] is not None and rank_bin(c[e]["gt_pos"]) == bin_]
            row.append(f"{share(sum(c[e]['right'] for e in sel), len(sel))} ({len(sel)})")
        rows.append(row)
    md.append(table(["List", "K"] + [f"position {b} (n)" for b in RANK_BINS[:5]], rows))

    md.append("\n### 2f. Does the LLM keep the list's first code?\n")
    md.append("*Keeps first* = the pick is the list's first code. *First right, moved* = the list's first code was "
              "right and the LLM chose another (it broke a right answer); *first wrong, moved to right* = it fixed one.\n")
    rows = []
    for lst in lists:
        for k in ks_of[lst]:
            c = cell[(lst, k)]
            keep = [e for e in ents if c[e]["pick_pos"] == 1]
            first_right = [e for e in ents if c[e]["gt_pos"] == 1]
            first_wrong = [e for e in ents if c[e]["gt_pos"] != 1]
            moved_bad = sum(c[e]["pick_pos"] != 1 for e in first_right)
            fixed = sum(c[e]["right"] for e in first_wrong)
            rows.append([show(lst), k, share(len(keep), n), share(len(first_right), n), share(moved_bad, len(first_right)),
                         f"{fixed} / {len(first_wrong)}", share(sum(c[e]['gt_pos'] is not None for e in first_wrong),
                                                                 len(first_wrong))])
    md.append(table(["List", "K", "Keeps first", "First is right", "First right, moved (share)",
                     "First wrong, moved to right", "First wrong, reference shown lower"], rows))

    # ---- 3 what makes a list hard ----
    md.append("\n## 3. What makes a list hard?\n")
    md.append("Over the other codes of each list whose reference code is shown: *siblings* share its 3-character "
              "category; *parent/child* = a code that is a shorter or longer form of it; *same chapter* = other "
              "categories of its chapter; *same description* = a code with the same description words; *overlap* "
              "= the highest word overlap (Jaccard) of its description with another code's.\n")
    md.append("### 3a. Closeness of the lists\n")
    rows = []
    for lst, k in cols:
        cl = [v["close"] for v in cell[(lst, k)].values() if "close" in v]
        if not cl:
            continue
        ov = [x["max_overlap"] for x in cl if x["max_overlap"] is not None]
        rows.append([show(lst), k, len(cl), f"{statistics.mean(x['siblings'] for x in cl):.2f}",
                     share(sum(x["siblings"] > 0 for x in cl), len(cl)), share(sum(x["parent_child"] for x in cl), len(cl)),
                     f"{statistics.mean(x['same_chapter'] for x in cl):.2f}", share(sum(x["same_desc"] > 0 for x in cl), len(cl)),
                     f3(statistics.mean(ov)) if ov else "N/A", f3(statistics.median(ov)) if ov else "N/A"])
    md.append(table(["List", "K", "Shown", "Siblings (mean)", "Any sibling", "Parent/child", "Same chapter (mean)",
                     "Same description", "Overlap (mean)", "Overlap (median)"], rows))

    md.append("\n### 3b. The same entities, paired\n")
    md.append("Entities whose reference code both lists show: list B minus list A for each entity.\n")
    rows = []
    for a, b in combinations(lists, 2):
        for k in sorted(set(ks_of[a]) & set(ks_of[b]) & set(main_ks)):
            ca, cb = cell[(a, k)], cell[(b, k)]
            sel = [e for e in ents if "close" in ca[e] and "close" in cb[e]]
            if not sel:
                continue
            d_sib = [cb[e]["close"]["siblings"] - ca[e]["close"]["siblings"] for e in sel]
            d_ov = [cb[e]["close"]["max_overlap"] - ca[e]["close"]["max_overlap"] for e in sel
                    if ca[e]["close"]["max_overlap"] is not None and cb[e]["close"]["max_overlap"] is not None]
            rows.append([f"{show(a)} → {show(b)}", k, len(sel), f"{statistics.mean(d_sib):+.2f}",
                         share(sum(x > 0 for x in d_sib), len(sel)), share(sum(x < 0 for x in d_sib), len(sel)),
                         f"{statistics.mean(d_ov):+.3f}" if d_ov else "N/A",
                         share(sum(ca[e]["gt_pos"] > cb[e]["gt_pos"] for e in sel), len(sel))])
    md.append(table(["A → B", "K", "Both shown", "Siblings B−A (mean)", "B has more siblings", "B has fewer",
                     "Overlap B−A (mean)", "B puts the reference code higher"], rows) if rows else "No pair to compare.")

    md.append("\n### 3c. Accuracy (when shown) by the number of siblings in the list\n")
    rows = []
    for bin_ in SIB_BINS:
        row = [bin_]
        for c in cols:
            sel = [v for v in cell[c].values() if "close" in v and sib_bin(v["close"]["siblings"]) == bin_]
            row.append(f"{share(sum(v['right'] for v in sel), len(sel))} ({len(sel)})")
        rows.append(row)
    md.append(table(["Siblings"] + [f"{show(l)} K={k} (n)" for l, k in cols], rows))

    md.append("\n### 3d. Accuracy (when shown) by the highest description overlap\n")
    rows = []
    for bin_ in OVERLAP_BINS:
        row = [bin_]
        for c in cols:
            sel = [v for v in cell[c].values() if "close" in v and overlap_bin(v["close"]["max_overlap"]) == bin_]
            row.append(f"{share(sum(v['right'] for v in sel), len(sel))} ({len(sel)})")
        rows.append(row)
    md.append(table(["Overlap"] + [f"{show(l)} K={k} (n)" for l, k in cols], rows))

    md.append("\n### 3e. Retriever vs DM on the same entities, within each sibling count\n")
    md.append("Both shown, grouped by the siblings in the *retriever's* list. If the gap between the lists stays "
              "within each row, siblings do not explain it.\n")
    rows = []
    for d in dms:
        for k in sorted(set(ks_of[RETRIEVER]) & set(ks_of[d]) & set(main_ks)):
            ca, cb = cell[(RETRIEVER, k)], cell[(d, k)]
            for bin_ in SIB_BINS:
                sel = [e for e in ents if "close" in ca[e] and "close" in cb[e]
                       and sib_bin(ca[e]["close"]["siblings"]) == bin_]
                if sel:
                    rows.append([show(d), k, bin_, len(sel), share(sum(ca[e]["right"] for e in sel), len(sel)),
                                 share(sum(cb[e]["right"] for e in sel), len(sel)),
                                 f"{statistics.mean(cb[e]['close']['siblings'] for e in sel):.2f}"])
    md.append(table(["DM", "K", "Siblings (retriever list)", "n", "Acc on retriever list", "Acc on DM list",
                     "Siblings in DM list (mean)"], rows) if rows else "No pair to compare.")

    # ---- 4 how the LLM goes wrong ----
    md.append("\n## 4. How the LLM goes wrong\n")
    md.append("Each wrong pick against the reference code, as a share of the wrong picks. *Parent* = the pick is a "
              "shorter form of the reference code (less specific); *child* = a longer form (more specific). The "
              "first-code rows are the same measure for each list's own first code (without the LLM).\n")
    rows = []

    def rel_row(name, k, rels):
        wrong = [r for r in rels if r is not None]
        return [name, k, len(wrong)] + [share(sum(r == x for r in wrong), len(wrong)) for x in RELATIONS]

    for lst, k in cols:
        rows.append(rel_row(f"LLM on {show(lst)}", k, [v["rel"] for v in cell[(lst, k)].values()]))
    rows.append(rel_row("Retriever's first code", "-", [None if retr_right[e] else relation(dotless(truth[RETRIEVER][e]["dm_top1"]), gt[e]) for e in ents]))
    for d in dms:
        rows.append(rel_row(f"{show(d)}'s first code", "-", [relation(dotless(truth[d][e]["dm_top1"]), gt[e]) for e in ents]))
    md.append(table(["Picker", "K", "Wrong"] + RELATIONS, rows))

    md.append("\n### 4b. \"Unspecified\" codes among the near misses\n")
    md.append("Wrong picks in the reference code's category (parent, child or sibling): is the pick a code whose "
              "description says \"unspecified\", while the reference code's does not, or the other way? The picker "
              "prompt tells the LLM to prefer the unspecified code for general terms.\n")
    rows = []

    def unspec_row(name, k, pairs):
        near = [(p, g) for p, g in pairs if p and p != g and p[:3] == g[:3]]
        m = len(near)
        return [name, k, m, share(sum(unspec.get(p, False) and not unspec.get(g, False) for p, g in near), m),
                share(sum(unspec.get(g, False) and not unspec.get(p, False) for p, g in near), m),
                share(sum(len(p) < len(g) for p, g in near), m), share(sum(len(p) > len(g) for p, g in near), m)]

    for lst, k in cols:
        rows.append(unspec_row(f"LLM on {show(lst)}", k, [(v["pick"], gt[e]) for e, v in cell[(lst, k)].items()]))
    rows.append(unspec_row("Retriever's first code", "-", [(dotless(truth[RETRIEVER][e]["dm_top1"]), gt[e]) for e in ents]))
    for d in dms:
        rows.append(unspec_row(f"{show(d)}'s first code", "-", [(dotless(truth[d][e]["dm_top1"]), gt[e]) for e in ents]))
    md.append(table(["Picker", "K", "Near misses", "Pick unspecified, reference not", "Reference unspecified, pick not",
                     "Pick shorter code", "Pick longer code"], rows))
    md.append(f"\nReference codes with \"unspecified\" in the description: {share(sum(unspec.get(gt[e], False) for e in ents), n)} "
              f"of the {n} entities.")

    # ---- 5 when the LLM helps ----
    md.append("\n## 5. When does the LLM help?\n")
    md.append("### 5a. Fixed and broke by the DM's confidence\n")
    md.append("Entities in five equal groups by the DM's top-1 probability (low to high). *Fixed* = the DM's first "
              "code was wrong and the LLM's pick (on that DM's list) is right; *broke* = the other way.\n")
    for d in dms:
        order = sorted(ents, key=lambda e: (conf[d][e][0], e))
        groups = [order[i * n // 5:(i + 1) * n // 5] for i in range(5)]
        rows = []
        for gi, grp in enumerate(groups, 1):
            if not grp:
                continue
            row = [f"{gi} ({conf[d][grp[0]][0]:.3f}-{conf[d][grp[-1]][0]:.3f})", len(grp),
                   share(sum(dm_right[d][e] for e in grp), len(grp))]
            for k in ks_of[d]:
                c = cell[(d, k)]
                row.append(f"{share(sum(c[e]['right'] for e in grp), len(grp))} "
                           f"(+{sum(c[e]['right'] and not dm_right[d][e] for e in grp)} "
                           f"−{sum(dm_right[d][e] and not c[e]['right'] for e in grp)})")
            rows.append(row)
        md.append(f"**{show(d)}** (LLM acc, then +fixed −broke)\n")
        md.append(table(["Confidence group (range)", "n", f"{show(d)} acc"] + [f"LLM K={k}" for k in ks_of[d]], rows) + "\n")

    md.append("### 5b. A confidence gate: keep the DM's code when it is confident, else take the LLM's\n")
    md.append(f"The threshold is chosen on {args.folds - 1} of {args.folds} groups of notes and tested on the "
              f"remaining group, in turn (seed {args.seed}), so no note is in both parts. *Best in-sample* chooses "
              "the threshold on all entities and is an optimistic upper bound. *Either right* = the DM or the LLM "
              "is right (the most any choice between them can reach). p = exact McNemar test of the gate against "
              "the DM alone.\n")
    fold_of = note_folds({e: note_of[e] for e in ents}, args.folds, args.seed)
    rows = []
    for d in dms:
        for lst in (d, RETRIEVER):
            for k in ks_of[lst]:
                llm_right = {e: cell[(lst, k)][e]["right"] for e in ents}
                for measure, idx in (("top-1 probability", 0), ("top-1 minus second", 1)):
                    cf = {e: conf[d][e][idx] for e in ents}
                    right, override, ts = gate_cv(ents, cf, dm_right[d], llm_right, fold_of, args.folds)
                    t_all = best_threshold([(cf[e], dm_right[d][e], llm_right[e]) for e in ents])
                    insample = sum(llm_right[e] if cf[e] < t_all else dm_right[d][e] for e in ents)
                    better = sum(right[e] and not dm_right[d][e] for e in ents)
                    worse = sum(dm_right[d][e] and not right[e] for e in ents)
                    rows.append([show(d), f"LLM on {show(lst)}", k, measure, share(sum(dm_right[d].values()), n),
                                 share(sum(llm_right.values()), n), share(sum(right.values()), n),
                                 f"+{better} −{worse}", pval(mcnemar(better, worse)), share(sum(override.values()), n),
                                 describe_thresholds(ts), share(insample, n),
                                 share(sum(dm_right[d][e] or llm_right[e] for e in ents), n)])
    md.append(table(["DM", "LLM pick", "K", "Confidence", "DM alone", "LLM alone", "Gate (cross-validated)",
                     "Gate vs DM", "p", "Overridden", "Thresholds chosen", "Best in-sample", "Either right"], rows))

    # ---- 6 how similar are the lists ----
    md.append("\n## 6. How similar are the two lists?\n")
    md.append("### 6a. Shared codes\n")
    md.append("Per entity, then averaged. *Top d shared* = the share of the codes in the first d of list A that are "
              "also in the first d of list B (1 = the same codes, 0 = none in common). *Same first code* = both lists "
              "start with the same code. *Shared categories* = the share of 3-character categories the two lists "
              "have in common (of all the categories in either). *Order of shared codes* = Kendall's tau over the codes "
              "both lists hold: +1 = the same order, 0 = unrelated, -1 = reversed (entities with 2 or more shared codes).\n")
    rows = []
    for a, b in combinations(lists, 2):
        for k in sorted(set(ks_of[a]) & set(ks_of[b]) & set(main_ks)):
            ca, cb = cell[(a, k)], cell[(b, k)]
            depths = [d_ for d_ in (1, 3, 5, 10, 20) if d_ <= k]
            row = [f"{show(a)} vs {show(b)}", k]
            for d_ in depths:
                row.append(f3(statistics.mean(len(set(ca[e]["shown"][:d_]) & set(cb[e]["shown"][:d_])) / d_ for e in ents)))
            row += ["-"] * (5 - len(depths))
            row.append(share(sum(bool(ca[e]["shown"]) and ca[e]["shown"][:1] == cb[e]["shown"][:1] for e in ents), n))
            row.append(f3(statistics.mean(jaccard({c[:3] for c in ca[e]["shown"]}, {c[:3] for c in cb[e]["shown"]})
                                          for e in ents)))
            taus = [t for t in (kendall(ca[e]["shown"], cb[e]["shown"]) for e in ents) if t is not None]
            row += [f"{statistics.mean(taus):+.3f} ({len(taus)})" if taus else "N/A"]
            rows.append(row)
    md.append(table(["Lists A vs B", "K", "Top 1 shared", "Top 3 shared", "Top 5 shared", "Top 10 shared",
                     "Top 20 shared", "Same first code", "Shared categories", "Order of shared codes (n)"], rows)
              if rows else "No pair of lists shares one of these K.")

    md.append("\n### 6b. Agreement on right and wrong (Cohen's kappa)\n")
    md.append("For each entity, each side is right or not. *Agree* = both right or both wrong. *Kappa* = agreement "
              "beyond what chance would give: 1 = full agreement, 0 = no more than chance. When one answer is very "
              "common (for example the right code is in the top 20 for 95% of entities), kappa stays low even when "
              "the two sides agree on almost every entity; read it next to *agree*.\n")
    rows = []

    def agree_row(what, a_name, b_name, xa, xb):
        both = sum(x and y for x, y in zip(xa, xb))
        only_a = sum(x and not y for x, y in zip(xa, xb))
        only_b = sum(y and not x for x, y in zip(xa, xb))
        kp = kappa(xa, xb)
        return [what, f"{a_name} vs {b_name}", both, only_a, only_b, len(xa) - both - only_a - only_b,
                share(both + len(xa) - both - only_a - only_b, len(xa)), f3(kp)]

    for a, b in combinations(lists, 2):
        for k in sorted(set(ks_of[a]) & set(ks_of[b]) & set(main_ks)):
            ca, cb = cell[(a, k)], cell[(b, k)]
            rows.append(agree_row(f"right code in the top {k}", show(a), show(b),
                                  [ca[e]["gt_pos"] is not None for e in ents], [cb[e]["gt_pos"] is not None for e in ents]))
            rows.append(agree_row(f"LLM pick right (K={k})", show(a), show(b),
                                  [ca[e]["right"] for e in ents], [cb[e]["right"] for e in ents]))
    first_right = {RETRIEVER: retr_right, **dm_right}
    for a, b in combinations(lists, 2):
        rows.append(agree_row("first code right (no LLM)", show(a), show(b),
                              [first_right[a][e] for e in ents], [first_right[b][e] for e in ents]))
    for d in dms:
        for k in ks_of[d]:
            if k in main_ks:
                rows.append(agree_row(f"right: DM's first code vs LLM on its list (K={k})", show(d), "LLM",
                                      [dm_right[d][e] for e in ents], [cell[(d, k)][e]["right"] for e in ents]))
    md.append(table(["What", "A vs B", "Both", "Only A", "Only B", "Neither", "Agree", "Kappa"], rows))

    md.append("\n### 6c. Does the LLM gap grow when the lists differ more?\n")
    md.append("Entities whose right code both lists show, grouped by the share of codes the two lists have in common. "
              "If the LLM's loss on the DM's list comes from the codes the DM adds, the gap should grow as the shared "
              "share falls.\n")
    rows = []
    for a, b in combinations(lists, 2):
        for k in sorted(set(ks_of[a]) & set(ks_of[b]) & set(main_ks)):
            ca, cb = cell[(a, k)], cell[(b, k)]
            sel_all = [e for e in ents if ca[e]["gt_pos"] and cb[e]["gt_pos"]]
            for lo_, hi_, name in ((0, 0.5, "less than half"), (0.5, 0.75, "half to 3/4"), (0.75, 1.0, "3/4 or more, not all"),
                                   (1.0, 1.01, "all")):
                sel = [e for e in sel_all if lo_ <= len(set(ca[e]["shown"]) & set(cb[e]["shown"])) / k < hi_]
                if not sel:
                    continue
                only_a = sum(ca[e]["right"] and not cb[e]["right"] for e in sel)
                only_b = sum(cb[e]["right"] and not ca[e]["right"] for e in sel)
                rows.append([f"{show(a)} vs {show(b)}", k, name, len(sel), share(sum(ca[e]["right"] for e in sel), len(sel)),
                             share(sum(cb[e]["right"] for e in sel), len(sel)), only_a, only_b, pval(mcnemar(only_a, only_b))])
    md.append(table(["Lists A vs B", "K", "Codes in common", "n", "Acc A", "Acc B", "Only A right", "Only B right", "p"],
                    rows) if rows else "No pair to compare.")

    # ---- write ----
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf8")
    head = ["entity_id", "note_id", "gt_code", "gt_chapter", "gt_unspecified", "retriever_rank", "retriever_top1"]
    for d in dms:
        head += [f"{SHORT.get(d, d)}_rank", f"{SHORT.get(d, d)}_top1", f"{SHORT.get(d, d)}_p1", f"{SHORT.get(d, d)}_margin"]
    for lst in lists:
        for k in ks_of[lst]:
            p = f"llm_{SHORT.get(lst, lst)}_k{k}"
            head += [f"{p}_pick", f"{p}_right", f"{p}_gt_pos", f"{p}_pick_pos", f"{p}_relation"]
            if k in main_ks:
                head += [f"{p}_siblings", f"{p}_parent_child", f"{p}_max_overlap"]
    with open(out / "entity_table.csv", "x", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for e in ents:
            row = [e, note_of[e], gt[e], chapter(gt[e]) or "", int(unspec.get(gt[e], False)), retr_rank[e] or "",
                   dotless(truth[RETRIEVER][e]["dm_top1"])]
            for d in dms:
                row += [truth[d][e]["dm_rank"] or "", dotless(truth[d][e]["dm_top1"]), f"{conf[d][e][0]:.6f}",
                        f"{conf[d][e][1]:.6f}"]
            for lst in lists:
                for k in ks_of[lst]:
                    v = cell[(lst, k)][e]
                    row += [v["pick"], int(v["right"]), v["gt_pos"] or "", v["pick_pos"] or "", v["rel"] or "correct"]
                    if k in main_ks:
                        cl = v.get("close")
                        row += ([cl["siblings"], int(cl["parent_child"]), "" if cl["max_overlap"] is None else
                                 f"{cl['max_overlap']:.3f}"] if cl else ["", "", ""])
            w.writerow(row)
    print(f"saved {out / 'report.md'}")
    print(f"saved {out / 'entity_table.csv'}")


if __name__ == "__main__":
    main()
