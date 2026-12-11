#!/usr/bin/env python3
"""Same-input check for stage 2: Drex's stage-2 build and the LLM picker's build must give every entity the same
content (GeminiOps/cihi_stage2_plan.md, section 5). Read-only; run before any GPU run, in the LLM env.

  python3 stage2_check.py --drex-run RESULTS_DIR/<Drex stage-2 run, built with --prompt stage2>
                          --picker-dir PICKER_RESULTS_DIR/<picker folder built with --prompt stage2>
                          [--source rrf_csv+fsn+syn] [--dm DREX] [--k 20]

Per entity, the Drex request (the source's 'original' order) against the LLM's prompt as llm_picker.py builds it:
  entity       the <entity> section is the same text
  note         the <note> section is the same text
  codes        the same codes in the same order (Drex's undotted, the LLM's dotted: compared without dots)
  descriptions each code's description is the same
  standards    the same directions chosen, in the same order and numbering; Drex's block is the one cihi_block.py
               builds for its codes, the LLM's the one it builds for its codes (only the code format differs)
  question     Drex's question is stage2_prompt.question(block shown); the LLM's system prompt has rule 5 exactly when
               it is shown a block
Both builds must use the same standards file, levels and character limit (or both none). Prints counts and PASS/FAIL
only: no entity, note or code text.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cihi_block  # noqa: E402
import lh_core  # noqa: E402
import stage2_prompt  # noqa: E402

CHECKS = ("entity", "note", "codes", "descriptions", "standards", "question")


def choice(sel):
    return [(d["title"], d["level"], d["direction"], d["shown"], d["n"], d["best_rank"]) for d in sel]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drex-run", required=True)
    ap.add_argument("--picker-dir", required=True)
    ap.add_argument("--source", default="rrf_csv+fsn+syn")
    ap.add_argument("--dm", default="DREX")
    ap.add_argument("--k", type=int, default=20)
    args = ap.parse_args()
    import llm_picker as lp   # yaml, tqdm: the LLM env

    drex = Path(args.drex_run).resolve()
    dmeta = json.loads((drex / "build_meta.json").read_text())
    if dmeta.get("prompt") != "stage2":
        sys.exit(f"STOPPED: {drex} was not built with --prompt stage2")
    cfg = Path(args.picker_dir).resolve() / "configs" / f"{args.source}__{args.dm.upper()}__k{args.k}.yaml"
    if not cfg.is_file():
        sys.exit(f"STOPPED: {cfg} not found (another source, DM or K?)")
    pmeta = json.loads((cfg.parent.parent / "build_meta.json").read_text())["settings"]
    (entities, notes, descriptions), run, _m, _r, std_path, _o, k, _p = lp.load_config(cfg)
    if run.get("prompt") != "stage2":
        sys.exit(f"STOPPED: {cfg.name} was not built with --prompt stage2")

    # the same standards on both sides (or none)
    d_std = (dmeta.get("standards_sha256"), dmeta.get("standards_levels"), dmeta.get("standards_max_chars"),
             dmeta.get("standards_block_version"))
    p_cs = run.get("coding_standards") or {}
    p_std = (pmeta.get("standards_sha256"), p_cs.get("levels"), p_cs.get("max_chars"),
             pmeta.get("standards_block_version"))
    if d_std != p_std:
        sys.exit(f"STOPPED: the builds use different standards (sha256, levels, limit, block version): Drex "
                 f"{d_std[0] and d_std[0][:12]}, {d_std[1]}, {d_std[2]}, {d_std[3]}; LLM {p_std[0] and p_std[0][:12]}, "
                 f"{p_std[1]}, {p_std[2]}, {p_std[3]}")
    if d_std[0] and dmeta.get("standards_top") != k:
        sys.exit(f"STOPPED: Drex's block covers its first {dmeta.get('standards_top')} codes, the LLM's its first {k}")
    rows = cihi_block.load_standards(std_path, p_cs["levels"]) if d_std[0] else []
    max_chars = p_cs.get("max_chars", 6000)

    qid = lh_core.QUESTION_ID
    reqs = {}
    for line in open(drex / "requests.jsonl", encoding="utf8"):
        r = json.loads(line)
        if r["source"] == args.source and r["order"] == "original":
            reqs[r["entity_id"]] = r
    bad, n, first = collections.Counter(), 0, {}
    missing = [e["entity_id"] for e in entities if e["entity_id"] not in reqs]
    for e in entities:
        r = reqs.get(e["entity_id"])
        if r is None:
            continue
        n += 1
        cands = e["candidate_codes"][:k]
        block_llm = cihi_block.standards_block(cands, rows, max_chars)[0] if rows else ""
        system, user = lp.build_prompts(e["entity_text"], [{"code": c, "description": descriptions.get(c, "")}
                                                           for c in cands],
                                        lp.note_for(e, notes), run["max_note_chars"], block_llm,
                                        run.get("use_note", True), "stage2")
        llm = stage2_prompt.parse_context(user)
        drx = stage2_prompt.parse_context(r["record"]["state"])
        codes = r["codes"]
        crit = r["record"]["questions"][qid]["criteria"]
        result = {}
        if llm is None or drx is None:
            result = {c: False for c in CHECKS}
        else:
            result["entity"] = drx[2] == llm[2] == e["entity_text"]
            result["note"] = drx[0] == llm[0]
            result["codes"] = [lp.dotless(c) for c in codes] == [lp.dotless(c) for c in cands]
            result["descriptions"] = result["codes"] and all(crit[c] == descriptions.get(lp.to_dotted(c))
                                                             for c in codes)
            if rows:
                drex_block = cihi_block.standards_block(codes, rows, max_chars)[0]
                result["standards"] = (drx[1] == drex_block and llm[1] == block_llm and
                                       choice(cihi_block.select_standards(codes, rows, max_chars)) ==
                                       choice(cihi_block.select_standards(cands, rows, max_chars)))
            else:
                result["standards"] = drx[1] == llm[1] == ""
            shown = bool(drx[1])
            result["question"] = (r["record"]["questions"][qid]["instructions"] == stage2_prompt.question(shown)
                                  and (stage2_prompt.RULE_STANDARDS in system) == bool(llm[1]) == shown)
        for c in CHECKS:
            if not result[c]:
                bad[c] += 1
                first.setdefault(c, e["entity_id"])

    print(f"same-input check: {n} entities in both ({Path(args.drex_run).name} vs {cfg.parent.parent.name}, "
          f"{args.source}, K={k}; standards: {'none' if not rows else f'{len(rows)} directions, {max_chars} characters'})")
    if missing:
        print(f"  {len(missing)} picker entities have no Drex request (first: {missing[:3]})")
    extra = len(set(reqs) - {e['entity_id'] for e in entities})
    if extra:
        print(f"  {extra} Drex entities are not in the picker folder (a --limit build?)")
    for c in CHECKS:
        print(f"  {c:<13} {n - bad[c]}/{n} identical" + (f"  (first differing entity id: {first[c]})" if bad[c] else ""))
    ok = n > 0 and not bad and not missing
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
