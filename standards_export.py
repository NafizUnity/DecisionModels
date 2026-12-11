#!/usr/bin/env python3
"""The CIHI directions the LLM picker will be shown, one JSONL line per entity, for a team review. Read-only.

  python3 standards_export.py --picker-dir PICKER_RESULTS_DIR/<picker folder built with --standards> --out FILE.jsonl
        [--source rrf_csv+fsn+syn] [--dm DREX] [--k 20] [--all] [--with-entity-text]

Reads the folder's own picker config (the one llm_picker.py runs) and calls llm_picker.py's select_standards /
standards_block on each entity's shown candidates, so the file holds exactly what the prompt will hold. Each line:
  entity_id, note_id, reference_code, reference_rank (its rank in the DM's list; null: not in it), dm_top1,
  candidates [{rank, code, description}] as shown, block_chars, n_shown, n_left_out (over the character limit),
  directions [{n (its number in the prompt; null if left out), title, level, applies_to (shown candidates it covers),
  best_rank (rank of the first of them), covers_reference, covers_dm_top1, identifiers and sheet_rows (the English
  sheet rows behind it), shown, direction}] (shown ones in the block's order, then those left out),
  prompt_block (the exact block text; "" when nothing applies: after the candidate list with the original/v2/cihi
  prompts, in the <coding_standards> section before <entity> with --prompt stage2; the meta records the prompt).
Only entities shown at least one direction are written, unless --all. FILE.meta.json records the folder, standards
file (sha256), levels, character limit and counts.
No entity or note text unless --with-entity-text (adds entity_text: patient data; keep that file on the server).
Code descriptions and direction text are ICD-10-CA's and CIHI's.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cihi_block  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picker-dir", required=True, help="a picker folder built with --standards")
    ap.add_argument("--out", required=True, help="the JSONL to write (must not exist)")
    ap.add_argument("--source", default="rrf_csv+fsn+syn")
    ap.add_argument("--dm", default="DREX")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--all", action="store_true", help="also write entities shown no direction")
    ap.add_argument("--with-entity-text", action="store_true", help="add the entity text (patient data)")
    args = ap.parse_args()
    import llm_picker as lp   # yaml, tqdm: run it in the LLM env, as picker_build.py

    out = Path(args.out)
    if out.exists() or out.with_name(out.name + ".meta.json").exists():
        sys.exit(f"STOPPED: {out} (or its .meta.json) exists; choose a new file")
    folder = Path(args.picker_dir).resolve()
    cfg = folder / "configs" / f"{args.source}__{args.dm.upper()}__k{args.k}.yaml"
    if not cfg.is_file():
        sys.exit(f"STOPPED: {cfg} not found (another source, DM or K?)")
    (entities, _notes, descriptions), run, _model, _rid, std_path, _o, k, _pool = lp.load_config(cfg)
    if not run.get("coding_standards") or std_path is None:
        sys.exit(f"STOPPED: {cfg.name} has no CIHI standards (build the folder with --standards)")
    levels, max_chars = run["coding_standards"]["levels"], run["coding_standards"].get("max_chars", 6000)
    rows = lp.load_standards(std_path, levels)
    truth = {}
    for line in open(folder / "truth.jsonl", encoding="utf8"):
        t = json.loads(line)
        if t["source"] == args.source and t["dm"] == args.dm.upper():
            truth[t["entity_id"]] = t

    written = with_block = left_out_ents = 0
    with open(out, "w", encoding="utf8") as fh:
        for e in entities:
            cands = e["candidate_codes"][:k]
            sel = lp.select_standards(cands, rows, max_chars)
            block, n_shown, n_left = lp.standards_block(cands, rows, max_chars)
            with_block += n_shown > 0
            left_out_ents += n_left > 0
            if not sel and not args.all:
                continue
            t = truth.get(e["entity_id"], {})
            ref = lp.dotless(e["ground_truth_codes"][0])
            top1 = lp.dotless(t.get("dm_top1") or (cands[0] if cands else ""))
            dirs = []
            for d in sel:
                cov = {lp.dotless(c) for c in d["applies_to"]}
                dirs.append({"n": d["n"], "title": d["title"], "level": d["level"],
                             "applies_to": d["applies_to"], "best_rank": d["best_rank"],
                             "covers_reference": ref in cov, "covers_dm_top1": top1 in cov,
                             "identifiers": d["identifiers"], "sheet_rows": d["sheet_rows"], "shown": d["shown"],
                             "direction": d["direction"]})
            rec = {"entity_id": e["entity_id"], "note_id": e["note_id"],
                   **({"entity_text": e["entity_text"]} if args.with_entity_text else {}),
                   "reference_code": ref, "reference_rank": t.get("dm_rank"), "dm_top1": top1,
                   "candidates": [{"rank": i, "code": c, "description": descriptions.get(c, "")}
                                  for i, c in enumerate(cands, 1)],
                   "block_chars": len(block), "n_shown": n_shown, "n_left_out": n_left, "directions": dirs,
                   "prompt_block": block}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
    meta = {"picker_dir": str(folder), "config": cfg.name, "standards": str(std_path),
            "standards_sha256": hashlib.sha256(Path(std_path).read_bytes()).hexdigest(), "levels": levels,
            "block_version": cihi_block.BLOCK_VERSION, "prompt": run.get("prompt", "original"),
            "max_chars": max_chars, "k": k, "entities": len(entities), "with_block": with_block,
            "with_directions_left_out": left_out_ents, "written": written, "entity_text": args.with_entity_text}
    out.with_name(out.name + ".meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf8")
    print(f"wrote {out}: {written} entities ({with_block} of {len(entities)} shown at least one direction; "
          f"{left_out_ents} with directions left out over {max_chars} characters); levels {','.join(levels)}"
          + ("; WITH entity text (patient data: keep on the server)" if args.with_entity_text else "; no entity text"))


if __name__ == "__main__":
    main()
