#!/usr/bin/env python3
"""How long a DM run's requests are in Drex's own tokens, before any GPU run (decision B of
GeminiOps/cihi_stage2_plan.md: does the full note fit Drex's 16,000-token limit?). Read-only; run in the realdata-drex env.

  python3 drex_tokens.py --run-dir RESULTS_DIR/<run> --weights MODELS/drex-max-v1 [--source rrf_csv+fsn+syn]
                         [--limit 16000] [--margin 500]

Counts, per request of the source's 'original' order: the tokens of the context, the question and every option
("<code>: <description>"), plus --margin for Drex's own template (not reproduced here). Prints the distribution, how
many requests are above --limit (content + margin: likely 'overlong' for Drex), and the context length in characters
of those, so a --note-cap can be chosen. Counts only: no text.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lh_core  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--weights", required=True, help="Drex's weights folder (its tokenizer is read from it)")
    ap.add_argument("--source", default="rrf_csv+fsn+syn")
    ap.add_argument("--limit", type=int, default=16000)
    ap.add_argument("--margin", type=int, default=500, help="tokens added for Drex's template (default 500)")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.weights)
    count = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])  # noqa: E731

    qid = lh_core.QUESTION_ID
    lens, risky = [], []
    for line in open(Path(args.run_dir) / "requests.jsonl", encoding="utf8"):
        r = json.loads(line)
        if r["source"] != args.source or r["order"] != "original":
            continue
        q = r["record"]["questions"][qid]
        n = (count(r["record"]["state"]) + count(q["instructions"])
             + sum(count(f"{c}: {d or ''}") for c, d in q["criteria"].items()) + args.margin)
        lens.append(n)
        if n > args.limit:   # n already holds the margin
            risky.append((n, len(r["record"]["state"])))
    if not lens:
        sys.exit(f"STOPPED: no '{args.source}' requests in {args.run_dir}")
    s = sorted(lens)
    print(f"{len(s)} requests ({args.source}, original order), Drex tokens incl. {args.margin} for the template: "
          f"median {statistics.median(s):g}, p90 {s[int(0.9 * (len(s) - 1))]}, p99 {s[int(0.99 * (len(s) - 1))]}, "
          f"max {s[-1]}")
    print(f"  above {args.limit} (with the margin): {len(risky)} of {len(s)}")
    if risky:
        ctx = sorted(c for _, c in risky)
        print(f"  their context length in characters: min {ctx[0]}, median {statistics.median(ctx):g}, max {ctx[-1]}")


if __name__ == "__main__":
    main()
