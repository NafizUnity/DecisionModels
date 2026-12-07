#!/usr/bin/env python3
"""What the SNOMED synonyms in icd_snomed_index.jsonl look like, to decide how many to add to each option.

  python3 inspect_synonyms.py --index /path/icd_snomed_index.jsonl [--src fused_rankings.json --source rrf_csv+fsn+syn
                              --top 20] [--examples 8] [--seed 0]

Reads only; writes nothing. Standard library only. The index is public reference terminology (no patient data); the
ranking file (--src) is read for its code lists only: no entity, query or note text is printed.

  A. records, and SNOMED maps (concepts) per ICD code
  B. value counts of the mapping fields (match, mapping_mode, rule types, map categories, acceptability, ...)
  C. synonyms per code, after removing duplicates and those that repeat the code's own description
  D. is the first synonym the preferred one? fully specified name tags ("(disorder)", "(finding)", ...)
  E. how many characters an option gets with 0 / 1 / 3 / 5 / all synonyms added
  F. (--src) the same for the codes that appear in the chosen lists, and the size of a whole request
  G. (--examples N) N random codes with 2 or more synonyms, every map shown
"""
import argparse
import collections
import json
import random
import re
import statistics
import sys

NS = (0, 1, 3, 5, None)   # synonyms added per option in section E/F (None = all)


def norm(text):
    return " ".join((text or "").split())


def key(text):
    return norm(text).lower()


def dotless(code):
    return (code or "").replace(".", "").replace(" ", "").upper()


def counter_line(title, c, top=15):
    total = sum(c.values())
    print(f"  {title} ({total} values, {len(c)} distinct):")
    for v, n in c.most_common(top):
        print(f"      {n:>8}  {n / total:6.1%}  {v!r}")
    if len(c) > top:
        print(f"      ... {len(c) - top} more")


def dist_line(title, values, bins=(0, 1, 2, 3, 4, 5, 10, 20, 50)):
    """'0: n, 1: n, 2: n, ... 6-10: n, >50: n' plus min/median/p90/max."""
    if not values:
        print(f"  {title}: none")
        return
    cnt, parts, lo = collections.Counter(values), [], None
    edges = list(bins)
    for i, b in enumerate(edges):
        start = 0 if i == 0 else edges[i - 1] + 1
        n = sum(v for k, v in cnt.items() if start <= k <= b)
        parts.append(f"{start if start == b else f'{start}-{b}'}: {n}")
    parts.append(f">{edges[-1]}: {sum(v for k, v in cnt.items() if k > edges[-1])}")
    s = sorted(values)
    print(f"  {title}: min {s[0]}, median {statistics.median(s):g}, p90 {s[int(0.9 * (len(s) - 1))]}, max {s[-1]}")
    print("      " + " | ".join(parts))


def code_terms(rec):
    """The code's SNOMED terms: (synonyms [(term, acceptability, concept)], FSNs [(term, concept)]) in file order,
    duplicates (case and spacing ignored) and terms equal to the code's own descriptions removed."""
    own = {key(rec.get("long_description")), key(rec.get("short_description"))}
    seen, syns, fsns = set(own), [], []
    for m in rec.get("snomed_maps") or []:
        sn = (m or {}).get("snomed") or {}
        cid = sn.get("referencedComponentId")
        terms = sn.get("ca_terms") or {}
        for f in terms.get("fully_specified_name") or []:
            fsns.append((norm(f.get("term")), cid))
        for s in terms.get("synonyms") or []:
            t = norm(s.get("term"))
            if t and key(t) not in seen:
                seen.add(key(t))
                syns.append((t, s.get("acceptability_type"), cid))
    return syns, fsns


def option_text(rec, syns, n):
    desc = norm(rec.get("long_description")) or norm(rec.get("short_description"))
    chosen = [t for t, _, _ in (syns if n is None else syns[:n])]
    return desc + (f" (also: {'; '.join(chosen)})" if chosen else "")


def size_table(title, recs):
    print(f"  {title}: characters per option (description + ' (also: syn1; syn2; ...)')")
    print(f"      {'synonyms added':<16} {'median':>8} {'p90':>8} {'max':>8}   options that change")
    base = [len(option_text(r, s, 0)) for r, s in recs]
    for n in NS:
        L = [len(option_text(r, s, n)) for r, s in recs]
        srt = sorted(L)
        changed = sum(a != b for a, b in zip(L, base))
        print(f"      {('all' if n is None else n):<16} {statistics.median(srt):>8g} {srt[int(0.9 * (len(srt) - 1))]:>8} "
              f"{srt[-1]:>8}   {changed} of {len(L)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", required=True, help="icd_snomed_index.jsonl")
    ap.add_argument("--src", help="optional: the fused ranking file, to look only at codes in its lists")
    ap.add_argument("--source", default="rrf_csv+fsn+syn", help="with --src: which ranking (default rrf_csv+fsn+syn)")
    ap.add_argument("--top", type=int, default=None, help="with --src: only each list's first K codes (default: all)")
    ap.add_argument("--examples", type=int, default=5, help="random example codes to print in full (default 5; 0: none)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    recs, bad = {}, 0
    with open(args.index, encoding="utf8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(r, dict) and r.get("code"):
                recs.setdefault(r["code"], r)
    if not recs:
        sys.exit(f"STOPPED: no records with a code in {args.index}")

    # ---- A
    print(f"A. {len(recs)} codes in {args.index}" + (f" ({bad} lines not JSON, skipped)" if bad else ""))
    n_maps = [len(r.get("snomed_maps") or []) for r in recs.values()]
    dist_line("SNOMED maps (concepts) per code", n_maps)
    print(f"  codes with no map: {sum(n == 0 for n in n_maps)}")

    # ---- B
    print("\nB. value counts of the mapping fields")
    C = collections.defaultdict(collections.Counter)
    target_rule = collections.Counter()      # the rule type of the rule that points at THIS code
    target_cat = collections.Counter()
    for code, r in recs.items():
        for m in r.get("snomed_maps") or []:
            m = m or {}
            sn = m.get("snomed") or {}
            C["match"][m.get("match")] += 1
            C["snomed.mapping_mode"][sn.get("mapping_mode")] += 1
            C["snomed.groups_count"][sn.get("groups_count")] += 1
            for g in sn.get("groups_summary") or []:
                C["groups_summary.mapping_mode"][g.get("mapping_mode")] += 1
                for t in g.get("mapRule_types") or []:
                    C["groups_summary.mapRule_types"][t] += 1
                for t in g.get("mapAdvice_types") or []:
                    C["groups_summary.mapAdvice_types"][t] += 1
            hit = False
            for g in sn.get("groups_full") or []:
                for rule in g.get("rules") or []:
                    C["rules.mapCategoryTerm"][rule.get("mapCategoryTerm")] += 1
                    C["rules.active"][rule.get("active")] += 1
                    if dotless(rule.get("mapTarget")) == dotless(code):
                        hit = True
                        target_rule[((rule.get("mapRule") or {}).get("type"), rule.get("mapPriority"))] += 1
                        target_cat[rule.get("mapCategoryTerm")] += 1
            if not hit:
                target_rule[("no rule targets this code", None)] += 1
            terms = sn.get("ca_terms") or {}
            C["fully_specified_name per concept"][len(terms.get("fully_specified_name") or [])] += 1
            C["synonyms per concept (raw)"][len(terms.get("synonyms") or [])] += 1
            for s in terms.get("synonyms") or []:
                C["synonym acceptability_type"][s.get("acceptability_type")] += 1
                C["synonym caseSignificance"][s.get("caseSignificance")] += 1
    for name, c in C.items():
        counter_line(name, c)
    counter_line("rule pointing at this code: (mapRule type, mapPriority)", target_rule)
    counter_line("rule pointing at this code: mapCategoryTerm", target_cat)

    # ---- C
    terms = {code: code_terms(r) for code, r in recs.items()}
    print("\nC. synonyms per code (all its concepts together; duplicates and copies of its own description removed)")
    raw = [sum(len(((m or {}).get("snomed") or {}).get("ca_terms", {}).get("synonyms") or [])
               for m in r.get("snomed_maps") or []) for r in recs.values()]
    dist_line("raw synonym entries per code", raw)
    dist_line("unique new synonyms per code", [len(s) for s, _ in terms.values()])
    same = sum(1 for r in recs.values() for m in r.get("snomed_maps") or []
               for s in (((m or {}).get("snomed") or {}).get("ca_terms") or {}).get("synonyms") or []
               if key(s.get("term")) == key(r.get("long_description")))
    print(f"  synonym entries identical to the code's long description (removed): {same}")
    L = [len(t) for s, _ in terms.values() for t, _, _ in s]
    if L:
        L.sort()
        print(f"  synonym length (characters): median {statistics.median(L):g}, p90 {L[int(0.9 * (len(L) - 1))]}, max {L[-1]}")

    # ---- D
    print("\nD. order and tags")
    first_acc = collections.Counter()
    for r in recs.values():
        for m in r.get("snomed_maps") or []:
            syn = ((((m or {}).get("snomed") or {}).get("ca_terms") or {}).get("synonyms") or [])
            if syn:
                first_acc[syn[0].get("acceptability_type")] += 1
    counter_line("acceptability of each concept's FIRST synonym", first_acc)
    tags = collections.Counter(m.group(1) for f in terms.values() for t, _ in f[1]
                               for m in [re.search(r"\(([^()]*)\)\s*$", t)] if m)
    counter_line("fully specified name tag (text in the final brackets)", tags)

    # ---- E
    print("\nE. option size, all codes in the index")
    size_table("all codes", [(r, terms[c][0]) for c, r in recs.items()])

    # ---- F
    if args.src:
        data = json.load(open(args.src, encoding="utf8"))
        lists = [list((d.get("rankings") or {}).get(args.source) or [])[:args.top] for d in data]
        if not any(lists):
            sys.exit(f"STOPPED: no '{args.source}' rankings in {args.src}")
        by_dotless = {dotless(c): c for c in recs}
        used = collections.Counter(c for L in lists for c in L)
        found = {c: by_dotless.get(dotless(c)) for c in used}
        miss = [c for c, f in found.items() if f is None]
        print(f"\nF. codes in the '{args.source}' lists of {args.src}" + (f" (first {args.top} per list)" if args.top else ""))
        print(f"  {len(data)} entities, {len(used)} distinct codes, {len(miss)} not in the index")
        hits = [len(terms[f][0]) for c, f in found.items() if f]
        dist_line("unique new synonyms per listed code", hits)
        weighted = [len(terms[found[c]][0]) for L in lists for c in L if found.get(c)]
        print(f"  share of list entries (weighted by how often a code is listed) with >= 1 synonym: "
              f"{sum(x > 0 for x in weighted) / max(1, len(weighted)):.1%}")
        size_table("listed codes", [(recs[f], terms[f][0]) for f in found.values() if f])
        print("  characters of ALL options of one request (one list), ~tokens = characters / 4:")
        print(f"      {'synonyms added':<16} {'median':>8} {'p90':>8} {'max':>8}")
        for n in NS:
            tot = sorted(sum(len(option_text(recs[found[c]], terms[found[c]][0], n)) for c in L if found.get(c))
                         for L in lists if L)
            print(f"      {('all' if n is None else n):<16} {statistics.median(tot):>8g} {tot[int(0.9 * (len(tot) - 1))]:>8} "
                  f"{tot[-1]:>8}")

    # ---- G
    if args.examples > 0:
        pool = sorted(c for c, (s, _) in terms.items() if len(s) >= 2)
        pick = random.Random(args.seed).sample(pool, min(args.examples, len(pool)))
        print(f"\nG. {len(pick)} random codes with 2 or more synonyms (of {len(pool)}; seed {args.seed})")
        for code in pick:
            r = recs[code]
            print(f"\n  {code}: {norm(r.get('long_description'))}")
            for m in r.get("snomed_maps") or []:
                m = m or {}
                sn = m.get("snomed") or {}
                rules = [(((x.get("mapRule") or {}).get("type")), x.get("mapPriority"), x.get("mapCategoryTerm"))
                         for g in sn.get("groups_full") or [] for x in g.get("rules") or []
                         if dotless(x.get("mapTarget")) == dotless(code)]
                fsn = "; ".join(norm(f.get("term")) for f in (sn.get("ca_terms") or {}).get("fully_specified_name") or [])
                print(f"    concept {sn.get('referencedComponentId')}  match={m.get('match')!r}  "
                      f"mode={sn.get('mapping_mode')!r}  groups={sn.get('groups_count')}  rule for this code={rules}")
                print(f"      FSN: {fsn}")
                for s in (sn.get("ca_terms") or {}).get("synonyms") or []:
                    print(f"      - {norm(s.get('term'))}  [{s.get('acceptability_type')}]")
            print(f"    -> kept after removing duplicates: {[t for t, _, _ in terms[code][0]]}")


if __name__ == "__main__":
    main()
