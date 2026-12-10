"""How the LLM's replies were parsed, for every prediction file of a picker folder. Counts only: never prints reply,
entity or note text, so the output can leave the server.

  python3 reply_check.py --picker-dir PICKER_RESULTS_DIR/<picker folder>

Each prediction row holds the reply as the picker read it ("raw": the final answer after the model's thought block,
first 2000 characters) and the pick llm_picker.parse_pick took from it. parse_pick reads the "LLM_chosen_code" key of
a JSON reply (inside a ``` fence if there is one); when the reply is not JSON it takes the FIRST code-like string in
the reply, which may be a code the reply only mentions. This sorts the replies:

  clean JSON          the reply is one JSON object with exactly Reason, Entity, LLM_chosen_code
  fenced JSON         the same inside a ``` fence
  JSON, other keys    a JSON object with missing or extra keys (no LLM_chosen_code: no pick)
  not JSON: one code  parse_pick fell back to the regex, and the reply holds a single distinct code (safe)
  not JSON: 2+ codes  the regex took the first of several codes: the pick may not be the one the model chose
  no code             nothing to pick (status no_answer)
and, for JSON replies, whether LLM_chosen_code is a bare code, whether "Entity" repeats the entity text, and whether
the stored reply reached the 2000-character cut (then it cannot be checked whole).
Reads only. Standard library only.
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

CODE_RE = re.compile(r"[A-Z]\d{2}(?:\.\d{1,4})?")   # as llm_picker.CODE_RE
FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)   # as llm_picker.parse_pick
KEYS = {"Reason", "Entity", "LLM_chosen_code"}
BARE = re.compile(r"[A-Z]\d{2}(?:\.?\w{1,4})?")


def classify(raw):
    raw = (raw or "").strip()
    fence = FENCE_RE.search(raw)
    body = fence.group(1).strip() if fence else raw
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        codes = set(CODE_RE.findall(raw))
        return ("no code" if not codes else "not JSON: one code" if len(codes) == 1 else "not JSON: 2+ codes"), None
    if not isinstance(obj, dict):
        return "JSON, not an object", None
    if set(obj) != KEYS:
        return "JSON, other keys", obj
    return ("fenced JSON" if fence else "clean JSON"), obj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--picker-dir", required=True)
    args = ap.parse_args()
    files = sorted((Path(args.picker_dir).resolve() / "predictions").glob("*.jsonl"))
    if not files:
        sys.exit(f"STOPPED: no predictions/*.jsonl in {args.picker_dir}")
    order = ["clean JSON", "fenced JSON", "JSON, other keys", "JSON, not an object", "not JSON: one code",
             "not JSON: 2+ codes", "no code"]
    for path in files:
        kinds, extra, status = collections.Counter(), collections.Counter(), collections.Counter()
        n = 0
        for line in open(path, encoding="utf8"):
            if not line.strip():
                continue
            p = json.loads(line)
            n += 1
            status[p.get("status", "?")] += 1
            kind, obj = classify(p.get("raw"))
            kinds[kind] += 1
            if len(p.get("raw") or "") >= 2000:
                extra["stored reply at the 2000-character cut"] += 1
            if obj is not None and "LLM_chosen_code" in obj:
                code = str(obj["LLM_chosen_code"]).strip()
                extra["JSON: LLM_chosen_code is a bare code" if BARE.fullmatch(code)
                      else "JSON: LLM_chosen_code is not a bare code"] += 1
                if "Entity" in obj:
                    same = str(obj["Entity"]).strip() == (p.get("entity_text") or "").strip()
                    loose = str(obj["Entity"]).strip().lower() == (p.get("entity_text") or "").strip().lower()
                    extra["JSON: Entity repeats the entity text" if same else
                          "JSON: Entity repeats it up to case" if loose else "JSON: Entity differs from the entity text"] += 1
        print(f"\n{path.name}: {n} replies; status " + ", ".join(f"{k} {v}" for k, v in sorted(status.items())))
        for k in order:
            if kinds[k]:
                print(f"  {k:<44} {kinds[k]:6}  ({kinds[k] / n:.3f})")
        for k, v in sorted(extra.items()):
            print(f"  {k:<44} {v:6}")


if __name__ == "__main__":
    main()
