#!/usr/bin/env python3
"""How long a DM run's requests are in a model's own tokens, before any GPU run: do they fit the 16,000-token limit?
Works for Drex and Osler-9B (both wrap a request the same way); give the model's weights folder for its tokenizer.
Read-only; run in that model's env (realdata-drex or realdata-osler; both have transformers).

  python3 drex_tokens.py --run-dir RESULTS_DIR/<run> --weights MODELS/drex-max-v1|MODELS/osler-9b
                         [--source rrf_csv+fsn+syn] [--limit 16000] [--margin 100]

Counts, per request of the source's 'original' order, the user turn as both models render it:
  "State:\\n<context>\\n\\nQuestion:\\n<question>\\n\\nOptions:\\n" + one line per option "<letter>: <code>: <description>"
  (the letters in the checkpoint's decision_config.json "codes", which both runtimes check against the tokenizer at
  load) + the closing line,
plus --margin for the model's system sentence and chat-template tokens (about 60; default 100). Prints the distribution,
how many requests are above --limit, and the context length in characters of those, so a --note-cap can be chosen.
A list longer than the letters (builds already cap lists at 255) is counted on its first 255 codes, as the worker
shows it. A model that reads fewer than 255 options is not modelled. Counts only: no text.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402

CLOSING = "\n\nReturn only the letter code of the best option."   # Drex's; Osler's ("Reply with only the code ...") is as long


def letters(weights):
    """The option letters the model uses: decision_config.json "codes" (Drex and Osler both store them)."""
    codes = json.loads((Path(weights) / "decision_config.json").read_text())["codes"]
    if not (isinstance(codes, list) and 1 <= len(codes) <= 255 and all(isinstance(c, str) and c for c in codes)):
        sys.exit(f"STOPPED: {weights}/decision_config.json has no usable 'codes' list")
    return codes


def user_turn(state, instructions, criteria, codes):
    lines = [f"{L}: {c}" if d is None else f"{L}: {c}: {d}" for L, (c, d) in zip(codes, criteria.items())]
    return f"State:\n{state}\n\nQuestion:\n{instructions}\n\nOptions:\n" + "\n".join(lines) + CLOSING


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--weights", required=True, help="the model's weights folder (its tokenizer is read from it)")
    ap.add_argument("--source", default="rrf_csv+fsn+syn")
    ap.add_argument("--limit", type=int, default=16000)
    ap.add_argument("--margin", type=int, default=100, help="tokens for the system sentence and chat template (default 100)")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.weights)
    codes = letters(args.weights)

    qid = lh_core.QUESTION_ID
    lens, risky, cut = [], [], 0
    for line in open(Path(args.run_dir) / "requests.jsonl", encoding="utf8"):
        r = json.loads(line)
        if r["source"] != args.source or r["order"] != "original":
            continue
        q = r["record"]["questions"][qid]
        criteria = q["criteria"]
        if len(criteria) > len(codes):   # original order = retriever order: its first codes are what the worker shows
            criteria, cut = dict(list(criteria.items())[:len(codes)]), cut + 1
        text = user_turn(r["record"]["state"], q["instructions"], criteria, codes)
        n = len(tok(text, add_special_tokens=False)["input_ids"]) + args.margin
        lens.append(n)
        if n > args.limit:   # n already holds the margin
            risky.append((n, len(r["record"]["state"])))
    if not lens:
        sys.exit(f"STOPPED: no '{args.source}' requests in {args.run_dir}")
    s = sorted(lens)
    print(f"{len(s)} requests ({args.source}, original order), tokens incl. {args.margin} for the system sentence and template "
          f"({Path(args.weights).name}): median {statistics.median(s):g}, p90 {s[int(0.9 * (len(s) - 1))]}, "
          f"p99 {s[int(0.99 * (len(s) - 1))]}, max {s[-1]}")
    print(f"  above {args.limit} (with the margin): {len(risky)} of {len(s)}"
          + (f"; {cut} lists longer than {len(codes)} counted on their first {len(codes)} codes" if cut else ""))
    if risky:
        ctx = sorted(c for _, c in risky)
        print(f"  their context length in characters: min {ctx[0]}, median {statistics.median(ctx):g}, max {ctx[-1]}")


if __name__ == "__main__":
    main()
