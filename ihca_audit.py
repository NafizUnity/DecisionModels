#!/usr/bin/env python3
"""IH-CA ranker, Phase 0: read-only audit of the two Drex runs the ranker would learn from (IHCA_experiments.md).

  python3 ihca_audit.py --win-run RESULTS_DIR/gemini500/drex_med_desc_notewin500 \
                        --nonote-run RESULTS_DIR/gemini500/dm_desc [--source rrf_csv+fsn+syn] [--dm DREX]

Reads requests.jsonl, predictions_<DM>.jsonl and build_meta.json of both runs, and the files build_meta.json names
(the entity file, the code index, the notes), each checked against the sha256 the build recorded. Writes nothing.
Prints codes, counts and rates only: never entity, query or note text, and never note or entity ids, so the output can
leave the server.

  A  provenance: both runs built from the same entity file and index, the window run with a +-500 note window
  B  the join: same entities, references, note links and option lists (in order) in both runs
  C  predictions: one ok result per request, probabilities over exactly the options, sums, ties, the stored pick
  D  the baseline: hit@k, MRR, category@1 / chapter@1 for both runs; no note -> window fixes and breaks
  E  expansion: how many mentions have query_text != entity_text, under three equality rules
  F  source ranks: the three unfused sources (500-code lists in the entity file) for the window run's top 20
  G  the unspecified flag ('unspecified' in the long description, as in drex_errors.py) for references and candidates
  H  spans: note[start:end] against entity_text; repeated spans; identical mentions with different references
  I  notes and grouping: fields present, mentions and errors per note, notes that share text (a sign of one patient)
Standard library only. Uses the repo's own loaders and ranking rule (ties go to the earlier shown option).
"""
import argparse
import collections
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402
from decision_eval import load_descriptions, load_notes, merged_context  # noqa: E402
from drex_errors import chapter, dotless  # noqa: E402
from run_decision_model import rank_options  # noqa: E402

RAW_SOURCES = ("csv_dense", "snomed_fsn", "snomed_syn")
KS = (1, 2, 3, 5, 10, 20)
TOPN = 20          # candidates per mention whose source ranks are checked (the largest K of the planned sensitivity runs)
SHINGLE = 8        # words per shingle for note overlap


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stop(msg):
    sys.exit(f"STOPPED: {msg}")


def pct(a, b):
    return f"{a}/{b} ({a / b:.3f})" if b else f"{a}/0"


def load_run(run, source, order, dm):
    run = Path(run).resolve()
    req_path, meta_path, pred_path = run / "requests.jsonl", run / "build_meta.json", run / f"predictions_{dm}.jsonl"
    for f in (req_path, meta_path, pred_path):
        if not f.is_file():
            stop(f"{f} not found")
    build = json.loads(meta_path.read_text())
    reqs_all = lh_core.read_jsonl_readonly(req_path)[0]
    pmeta = pred_path.with_name(pred_path.name + ".meta.json")
    req_sha = sha(req_path)
    sha_ok = (json.loads(pmeta.read_text()).get("requests_sha256") == req_sha) if pmeta.is_file() else None
    rows = lh_core.read_jsonl_readonly(pred_path)[0]
    reqs = {r["request_id"]: r for r in reqs_all if r["source"] == source and r["order"] == order}
    if not reqs:
        stop(f"{run.name}: no requests for source {source}, order {order}")
    ok, err, n_ok_rows = {}, collections.Counter(), collections.Counter()
    for p in rows:
        if p.get("request_id") not in reqs:
            continue
        if p.get("status") == "ok":
            ok[p["request_id"]] = p          # a later ok row for the same request wins (as the report does)
            n_ok_rows[p["request_id"]] += 1
        else:
            err[p.get("failure_class") or p.get("error_type") or "error"] += 1
    by_entity = {}
    for rid, r in reqs.items():
        by_entity[r["entity_id"]] = (r, ok.get(rid))
    return {"run": run, "build": build, "reqs": reqs, "ok": ok, "err": err, "multi_ok": sum(v > 1 for v in n_ok_rows.values()),
            "sha_ok": sha_ok, "by_entity": by_entity}


def ranking(r, p):
    """Codes from most to least likely, ties to the earlier shown option (the worker's and the report's rule)."""
    shown = list(r["record"]["questions"][lh_core.QUESTION_ID]["criteria"])
    rank = rank_options(shown, p["probabilities"])
    return sorted(shown, key=rank.get)


def section(title):
    print(f"\n== {title}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--win-run", required=True, help="the Drex run with the +-500 note window")
    ap.add_argument("--nonote-run", required=True, help="the Drex run without a note, same entity file and index")
    ap.add_argument("--source", default="rrf_csv+fsn+syn")
    ap.add_argument("--order", default="original")
    ap.add_argument("--dm", default="DREX")
    args = ap.parse_args()

    W = load_run(args.win_run, args.source, args.order, args.dm)
    N = load_run(args.nonote_run, args.source, args.order, args.dm)
    bw, bn = W["build"], N["build"]

    section("A provenance")
    print(f"window run: {W['run'].name} | no-note run: {N['run'].name} | source {args.source} | order {args.order} | {args.dm}")
    for key in ("src_sha256", "descriptions_sha256", "option_text", "top", "synonyms"):
        print(f"  {key}: same in both runs: {bw.get(key) == bn.get(key)}" + ("" if bw.get(key) is not None else " (empty)"))
    print(f"  window run: note_mode {bw.get('note_mode')}, note_window {bw.get('note_window')}, standards/rules "
          f"{bool(bw.get('standards') or bw.get('rules'))}, prompt {bw.get('prompt', 'default')}")
    print(f"  no-note run: note_mode {bn.get('note_mode')}, standards/rules {bool(bn.get('standards') or bn.get('rules'))}")
    print(f"  questions differ between runs (expected: note vs no-note wording): {bw.get('question') != bn.get('question')}")
    for name, R in (("window", W), ("no-note", N)):
        print(f"  {name}: predictions made from this requests.jsonl: {R['sha_ok']} (None = no .meta.json)")
    files = {}
    for key, skey in (("src", "src_sha256"), ("descriptions", "descriptions_sha256"), ("notes", "notes_sha256")):
        path = bw.get(key)
        if not path or not Path(path).is_file():
            print(f"  {key}: {'not recorded' if not path else 'file not found'}; checks that need it are skipped")
            continue
        same = sha(path) == bw.get(skey)
        print(f"  {key}: file found, sha256 matches the build: {same}")
        if same:
            files[key] = path

    section("B join (entity by entity)")
    ew, en = set(W["by_entity"]), set(N["by_entity"])
    print(f"  entities: window {len(ew)}, no-note {len(en)}, in both {len(ew & en)}")
    ents = sorted(ew & en)
    diff = collections.Counter()
    for e in ents:
        rw, rn = W["by_entity"][e][0], N["by_entity"][e][0]
        diff["reference"] += rw["gt_code"] != rn["gt_code"]
        diff["note link"] += any(rw.get(k) != rn.get(k) for k in ("note_id", "start", "end"))
        diff["option list (codes in order)"] += rw["codes"] != rn["codes"]
        diff["option descriptions"] += (rw["record"]["questions"][lh_core.QUESTION_ID]["criteria"]
                                        != rn["record"]["questions"][lh_core.QUESTION_ID]["criteria"])
        diff["duplicate codes in list"] += len(set(rw["codes"])) != len(rw["codes"])
    for k, v in diff.items():
        print(f"  mentions where {k} differs between runs (or is bad): {v}")
    nopt = [W["by_entity"][e][0]["n_options"] for e in ents]
    print(f"  options per list: min {min(nopt)}, median {statistics.median(nopt)}, max {max(nopt)}; lists < 255: "
          f"{sum(n < 255 for n in nopt)}")
    keyfmt = collections.Counter(("dotted" if "." in c else "dotless") for e in ents for c in W["by_entity"][e][0]["codes"][:5])
    print(f"  option code format (first 5 per list): {dict(keyfmt)}; references with a dot: "
          f"{sum('.' in W['by_entity'][e][0]['gt_code'] for e in ents)}")

    section("C predictions")
    for name, R in (("window", W), ("no-note", N)):
        missing = sum(R["by_entity"][e][1] is None for e in ents)
        bad_keys = bad_sum = ties = stored = 0
        sums = []
        for e in ents:
            r, p = R["by_entity"][e]
            if p is None:
                continue
            shown = list(r["record"]["questions"][lh_core.QUESTION_ID]["criteria"])
            bad_keys += set(p["probabilities"]) != set(shown)
            s = sum(p["probabilities"].values())
            sums.append(s)
            bad_sum += abs(s - 1) > 1e-6
            top = max(p["probabilities"].values())
            ties += sum(v == top for v in p["probabilities"].values()) > 1
            stored += ranking(r, p)[0] != p.get("prediction_code")
        print(f"  {name}: ok {len(ents) - missing}/{len(ents)}, errors {dict(R['err']) or 0}, requests with several ok rows "
              f"{R['multi_ok']}, option keys != shown {bad_keys}, |sum-1| > 1e-6 {bad_sum} (range {min(sums):.9f}-"
              f"{max(sums):.9f}), tied first place {ties}, stored pick != recomputed {stored}")
    ents = [e for e in ents if W["by_entity"][e][1] is not None and N["by_entity"][e][1] is not None]

    desc = load_descriptions(files["descriptions"]) if "descriptions" in files else {}
    unspec = {}
    for code, text in desc.items():
        unspec.setdefault(dotless(code), "unspecified" in text.lower())

    section("D baseline (all mentions in the denominator)")
    ranks = {}
    for name, R in (("window", W), ("no-note", N)):
        rk, cat1 = [], 0
        ch1 = 0
        for e in ents:
            r, p = R["by_entity"][e]
            order = ranking(r, p)
            g = r["gt_code"]
            rk.append(order.index(g) + 1 if g in order else None)
            cat1 += dotless(order[0])[:3] == dotless(g)[:3]
            ch1 += chapter(order[0]) is not None and chapter(order[0]) == chapter(g)
        ranks[name] = dict(zip(ents, rk))
        n = len(ents)
        notes = len({W["by_entity"][e][0].get("note_id") for e in ents})
        print(f"  {name}: mentions {n}, notes {notes}, in list {sum(x is not None for x in rk)}, MRR "
              f"{sum(1 / x for x in rk if x) / n:.4f}, category@1 {cat1 / n:.3f}, chapter@1 {ch1 / n:.3f}")
        print("    " + "  ".join(f"hit@{k} {sum(x is not None and x <= k for x in rk)} ({sum(x is not None and x <= k for x in rk) / n:.3f})"
                                for k in KS))
    rw_, rn_ = ranks["window"], ranks["no-note"]
    fix = sum(rw_[e] == 1 and rn_[e] != 1 for e in ents)
    brk = sum(rw_[e] != 1 and rn_[e] == 1 for e in ents)
    print(f"  no note -> window: fixes {fix}, breaks {brk}, net {fix - brk}; either right {sum(rw_[e] == 1 or rn_[e] == 1 for e in ents)}")
    print("  where the reference sits in the window run (mentions): " + ", ".join(
        f"{lab} {sum(lo <= (rw_[e] or 10 ** 9) <= hi for e in ents)}"
        for lab, lo, hi in (("1", 1, 1), ("2-3", 2, 3), ("4-5", 4, 5), ("6-20", 6, 20), ("21-255", 21, 255),
                            ("not in list", 10 ** 9, 10 ** 9))))
    for name, R in (("window", W), ("no-note", N)):
        p1 = [max(R["by_entity"][e][1]["probabilities"].values()) for e in ents]
        bands = ((0, .5), (.5, .7), (.7, .9), (.9, .97), (.97, 1.01))
        print(f"  {name} accuracy by top probability: " + ", ".join(
            f"[{lo:.2f},{min(hi, 1):.2f}) {sum(lo <= q < hi for q in p1)} / "
            f"{(sum(lo <= q < hi and ranks[name][e] == 1 for q, e in zip(p1, ents)) / max(1, sum(lo <= q < hi for q in p1))):.2f}"
            for lo, hi in bands))

    data = None
    if "src" in files:
        data = {str(d["entity_id"]): d for d in json.load(open(files["src"], encoding="utf8"))}
        section("E expansion (query_text vs entity_text)")
        rules = {"build rule (strip, case-insensitive)": lambda a, b: a.strip().lower() == b.strip().lower(),
                 "exact": lambda a, b: a == b,
                 "whitespace and case squashed": lambda a, b: " ".join(a.lower().split()) == " ".join(b.lower().split())}
        missing_q = sum(not (data[e].get("query_text") or "") for e in ents if e in data)
        print(f"  entities in the entity file: {sum(e in data for e in ents)}/{len(ents)}; empty or missing query_text {missing_q}")
        for lab, eq in rules.items():
            changed = sum(not eq(data[e]["entity_text"], data[e].get("query_text") or "") for e in ents if e in data)
            print(f"  changed under '{lab}': {changed}, unchanged {len(ents) - changed}")
        state_rule = sum(merged_context(data[e]["entity_text"], data[e].get("query_text") or "") != data[e]["entity_text"].strip()
                         for e in ents if e in data)
        print(f"  mentions whose model input shows '(expanded: ...)': {state_rule}")

        section(f"F source ranks for the window run's top {TOPN} (unfused 500-code lists in the entity file)")
        lens = {s: [len(data[e]["rankings"].get(s) or []) for e in ents if e in data] for s in RAW_SOURCES + (args.source,)}
        for s, L in lens.items():
            print(f"  {s}: list length min {min(L)}, median {statistics.median(L)}, max {max(L)}")
        prefix_bad = sum(data[e]["rankings"][args.source][:255] != W["by_entity"][e][0]["codes"] for e in ents if e in data)
        print(f"  {args.source}: requests' option list != the entity file's first 255 codes: {prefix_bad}")
        for s in RAW_SOURCES:
            absent = {k: 0 for k in (1, 3, 5, 10, 20)}
            for e in ents:
                if e not in data:
                    continue
                pos = {c: i for i, c in enumerate(data[e]["rankings"].get(s) or [])}
                top = ranking(*W["by_entity"][e])[:TOPN]
                for k in absent:
                    absent[k] += sum(c not in pos for c in top[:k])
            print(f"  {s}: top-k candidates absent from its list (would get rank 501): "
                  + ", ".join(f"top{k} {v}" for k, v in absent.items()))
        g_in = {s: sum(data[e]["ground_truth_codes"][0] in (data[e]["rankings"].get(s) or []) for e in ents if e in data)
                for s in RAW_SOURCES}
        print(f"  reference anywhere in each source's list: {g_in}")

    section("G unspecified flag ('unspecified' in the long description)")
    if desc:
        codes_seen = {c for e in ents for c in ranking(*W["by_entity"][e])[:TOPN]} | {W["by_entity"][e][0]["gt_code"] for e in ents}
        dl = collections.defaultdict(set)
        for code, text in desc.items():
            dl[dotless(code)].add("unspecified" in text.lower())
        print(f"  index codes {len(desc)}; dotless codes with conflicting flags {sum(len(v) > 1 for v in dl.values())}; "
              f"candidate/reference codes missing from the index {sum(dotless(c) not in unspec for c in codes_seen)}")
        ref_u = [e for e in ents if unspec.get(dotless(W["by_entity"][e][0]["gt_code"]))]
        ref_s = [e for e in ents if e not in set(ref_u)]
        for lab, sel in (("unspecified", ref_u), ("specific", ref_s)):
            print(f"  references {lab}: {len(sel)}; window right {pct(sum(rw_[e] == 1 for e in sel), len(sel))}, "
                  f"no-note right {pct(sum(rn_[e] == 1 for e in sel), len(sel))}")
        ends9 = sum(dotless(c)[-1:] == "9" and not unspec.get(dotless(c)) for c in codes_seen)
        word_not9 = sum(unspec.get(dotless(c)) and dotless(c)[-1:] != "9" for c in codes_seen)
        print(f"  among candidate/reference codes: ending in 9 but not 'unspecified' {ends9}; 'unspecified' but not "
              f"ending in 9 {word_not9} (why the final digit is not used)")
    else:
        print("  skipped: index not available")

    notes = load_notes(files["notes"]) if "notes" in files else None
    section("H spans and references")
    if notes is not None:
        c = collections.Counter()
        for e in ents:
            r = W["by_entity"][e][0]
            nid, s0, s1 = r.get("note_id"), r.get("start"), r.get("end")
            if nid not in notes:
                c["note missing"] += 1
                continue
            note = notes[nid]
            ent = data[e]["entity_text"] if data and e in data else None
            span = note[s0:s1]
            if s1 > len(note):
                c["end past the note"] += 1
            if ent is None:
                continue
            if span == ent:
                c["exact"] += 1
            elif span.lower() == ent.lower():
                c["case only"] += 1
            elif " ".join(span.lower().split()) == " ".join(ent.lower().split()):
                c["whitespace (and case) only"] += 1
            elif any(note[s0 + d:s1 + d].lower() == ent.lower() for d in (-2, -1, 1, 2)) or \
                    any(note[s0:s1 + d].lower() == ent.lower() for d in (-2, -1, 1, 2)):
                c["off by 1-2 characters"] += 1
            else:
                c["other mismatch"] += 1
            c["span text occurs more than once in its note"] += note.lower().count(span.lower()) > 1 if span else 0
        print("  note[start:end] vs entity_text: " + ", ".join(f"{k} {v}" for k, v in c.items()))
    else:
        print("  skipped: notes not available")
    if data:
        by_text = collections.defaultdict(set)
        by_pair = collections.defaultdict(set)
        for e in ents:
            d = data[e]
            t = " ".join(d["entity_text"].lower().split())
            by_text[t].add(d["ground_truth_codes"][0])
            by_pair[(t, " ".join((d.get("query_text") or "").lower().split()))].add(d["ground_truth_codes"][0])
        for lab, grp in (("entity text", by_text), ("entity + expansion", by_pair)):
            multi = [k for k, v in grp.items() if len(v) > 1]
            n_m = sum(1 for e in ents if (" ".join(data[e]["entity_text"].lower().split()) if lab == "entity text" else
                                          (" ".join(data[e]["entity_text"].lower().split()),
                                           " ".join((data[e].get("query_text") or "").lower().split()))) in set(multi))
            print(f"  identical {lab}: {len(grp)} distinct, {sum(len(v) == 1 for v in grp.values())} with one reference, "
                  f"{len(multi)} with several references ({n_m} mentions)")
        spans = collections.Counter((data[e].get("note_id"), data[e].get("start"), data[e].get("end")) for e in ents)
        print(f"  mentions sharing the exact same note span with another mention: {sum(v for v in spans.values() if v > 1)}")

    section("I notes and grouping")
    if data:
        print(f"  entity file fields: {sorted({k for e in ents for k in data[e]})}")
    if notes is not None and "notes" in files:
        fields = collections.Counter()
        with open(files["notes"], encoding="utf8") as fh:
            for line in fh:
                if line.strip():
                    fields.update(json.loads(line).keys())
        print(f"  notes file fields (records having each): {dict(fields)}; notes in file {len(notes)}")
    note_of = {e: W["by_entity"][e][0].get("note_id") for e in ents}
    per = collections.Counter(note_of.values())
    errs = collections.Counter(note_of[e] for e in ents if rw_[e] != 1)
    sizes = sorted(per.values())
    print(f"  notes {len(per)}; mentions per note min {sizes[0]}, median {statistics.median(sizes)}, max {sizes[-1]}")
    worst = sorted(per, key=lambda n: (-errs[n], -per[n]))[:10]
    print(f"  10 notes with most window errors: {pct(sum(errs[n] for n in worst), sum(errs.values()))} of errors, "
          f"{pct(sum(per[n] for n in worst), len(ents))} of mentions; error rate there "
          f"{sum(errs[n] for n in worst) / sum(per[n] for n in worst):.3f} vs elsewhere "
          f"{(sum(errs.values()) - sum(errs[n] for n in worst)) / max(1, len(ents) - sum(per[n] for n in worst)):.3f}")
    shapes = collections.Counter(re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", str(n))) for n in per)
    print(f"  note id shapes (digits -> 9, letters -> A): {dict(shapes.most_common(5))}")
    parts = [re.split(r"[_\-.:/|]", str(n)) for n in per]
    if parts and all(len(p) >= 2 for p in parts):
        print(f"  note ids split into parts: distinct first parts {len({p[0] for p in parts})} for {len(parts)} notes")
    if notes is not None:
        ids = sorted(per)
        sh = {}
        for n in ids:
            w = notes.get(n, "").lower().split()
            sh[n] = {" ".join(w[i:i + SHINGLE]) for i in range(max(0, len(w) - SHINGLE + 1))}
        pairs = []
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                if sh[a] and sh[b]:
                    pairs.append((len(sh[a] & sh[b]) / min(len(sh[a]), len(sh[b])), a, b))
        for t in (0.05, 0.1, 0.3, 0.5, 0.9):
            print(f"  note pairs sharing >= {t:.2f} of the shorter note's {SHINGLE}-word shingles: {sum(x >= t for x, _, _ in pairs)}")
        parent = {n: n for n in ids}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for x, a, b in pairs:
            if x >= 0.1:
                parent[find(a)] = find(b)
        comp = collections.Counter(find(n) for n in ids)
        big = sorted((v for v in comp.values() if v > 1), reverse=True)
        print(f"  notes linked by >= 0.10 shared shingles: {len(comp)} groups; groups with several notes {big or 'none'}")
        dup = collections.Counter(notes[n] for n in ids if n in notes)
        print(f"  notes with identical text: {sum(v for v in dup.values() if v > 1)}")


if __name__ == "__main__":
    main()
