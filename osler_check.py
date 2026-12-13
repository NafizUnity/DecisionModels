"""Can a decision model find an obvious code in long option lists? Made-up requests only (no data, no patient text).

Runs the same adapter the real runs use (model_osler.py or model_drex.py: same loading, same request format) on
made-up coding questions whose answer is obvious: 6 short diagnosis statements, lists of 10 to 255 options, and the
right option first, in the middle or last. Options are real ICD-10 codes with their usual descriptions (a fixed pool
of 60); lists longer than 60 are padded with numbered "Other condition" options. With --index, every wrong option is
instead a random code from the code index (no padding; codes in the six answers' own and related categories left out),
and the answers take the index's code format and descriptions.

  --model OSLER | DREX   Drex is the control: it reads the same lists (one run per conda env).
  --no-fla               block flash-linear-attention before transformers loads, so the Gated DeltaNet layers run
                         transformers' PyTorch reference (slow): tells a kernel problem from a model limit.
  --lengths 60,70,...    the list lengths to try (default: 10 to 255).
  --index INDEX          draw wrong options from the code index (icd_snomed_index.jsonl, INDEX in realdata.conf): no
                         made-up padding past 60 options. Prints a few wrong picks with their descriptions.
  --context-words N      put about N words of made-up, unrelated clinical text before each statement (as a long note
                         does): tells a limit on the number of options from a limit on prompt length.

Prints one line per list length (right answers by position of the right option, mean p(right), and where the wrong
picks sat), then a summary.

    cd ~/DecisionModels/RealData
    env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 ~/DecisionModels/miniforge3/envs/realdata-osler/bin/python \
        osler_check.py --model OSLER --project-dir ~/DecisionModels/models
"""
import argparse
import random
import statistics
import sys
from pathlib import Path

POOL = {   # real ICD-10 codes, usual descriptions; a made-up option pool (no data from any dataset)
    "E119": "Type 2 diabetes mellitus without complications", "I10": "Essential (primary) hypertension",
    "J459": "Asthma, unspecified", "N390": "Urinary tract infection, site not specified",
    "K359": "Acute appendicitis, unspecified", "S7200": "Fracture of neck of femur, closed",
    "J189": "Pneumonia, unspecified", "I489": "Atrial fibrillation and atrial flutter, unspecified",
    "M545": "Low back pain", "F329": "Depressive episode, unspecified", "G439": "Migraine, unspecified",
    "D649": "Anaemia, unspecified", "E039": "Hypothyroidism, unspecified",
    "K219": "Gastro-oesophageal reflux disease without oesophagitis", "N189": "Chronic kidney disease, unspecified",
    "I500": "Congestive heart failure", "J449": "Chronic obstructive pulmonary disease, unspecified",
    "A099": "Gastroenteritis and colitis of unspecified origin", "L039": "Cellulitis, unspecified",
    "R509": "Fever, unspecified", "I219": "Acute myocardial infarction, unspecified",
    "I639": "Cerebral infarction, unspecified", "G409": "Epilepsy, unspecified", "G20": "Parkinson disease",
    "G309": "Alzheimer disease, unspecified", "F209": "Schizophrenia, unspecified",
    "F419": "Anxiety disorder, unspecified", "F100": "Mental and behavioural disorders due to use of alcohol, "
    "acute intoxication", "K802": "Calculus of gallbladder without cholecystitis", "K590": "Constipation",
    "K297": "Gastritis, unspecified", "K509": "Crohn disease, unspecified", "K519": "Ulcerative colitis, unspecified",
    "K746": "Other and unspecified cirrhosis of liver", "N200": "Calculus of kidney", "N40": "Hyperplasia of prostate",
    "N959": "Menopausal and perimenopausal disorder, unspecified", "O800": "Spontaneous vertex delivery",
    "M179": "Gonarthrosis, unspecified", "M069": "Rheumatoid arthritis, unspecified", "M109": "Gout, unspecified",
    "M810": "Postmenopausal osteoporosis", "L409": "Psoriasis, unspecified", "L209": "Atopic dermatitis, unspecified",
    "H269": "Cataract, unspecified", "H409": "Glaucoma, unspecified", "H669": "Otitis media, unspecified",
    "J029": "Acute pharyngitis, unspecified", "J019": "Acute sinusitis, unspecified", "J101": "Influenza with other "
    "respiratory manifestations, seasonal influenza virus identified", "B349": "Viral infection, unspecified",
    "A419": "Sepsis, unspecified", "C509": "Malignant neoplasm of breast, unspecified",
    "C61": "Malignant neoplasm of prostate", "C349": "Malignant neoplasm of bronchus or lung, unspecified",
    "C189": "Malignant neoplasm of colon, unspecified", "E669": "Obesity, unspecified",
    "E785": "Hyperlipidaemia, unspecified", "E559": "Vitamin D deficiency, unspecified",
    "I802": "Phlebitis and thrombophlebitis of other deep vessels of lower extremities",
}
CASES = [  # (statement, the obvious code)
    ("Patient with poorly controlled type 2 diabetes.", "E119"),
    ("History of high blood pressure, on amlodipine.", "I10"),
    ("Known asthmatic, uses salbutamol inhaler.", "J459"),
    ("Dysuria and positive urine culture: urinary tract infection.", "N390"),
    ("Right lower quadrant pain; CT shows acute appendicitis.", "K359"),
    ("Hip fracture after a fall: fractured neck of femur.", "S7200"),
]
QUESTION = "Which ICD-10-CA code best matches the diagnosis described above?"
LENGTHS = (10, 20, 26, 27, 30, 45, 60, 120, 255)
FILLER = [  # made-up, unrelated to every case's diagnosis (no data from any dataset)
    "Vital signs were stable on the ward.", "The patient ate breakfast and walked in the corridor.",
    "Skin was warm and dry with no rash.", "Pupils were equal and reactive to light.",
    "Family visited in the afternoon.", "Physiotherapy reviewed mobility and gait.",
    "No new medications were started today.", "The patient slept well overnight.",
    "Bowel sounds were present in all quadrants.", "Discharge planning was discussed with the social worker.",
]


def context(words, rng):
    """About `words` words of shuffled filler sentences, or '' for none."""
    out, n = [], 0
    while n < words:
        line = rng.choice(FILLER)
        out.append(line)
        n += len(line.split())
    return " ".join(out)


# categories (first 3 characters, no dot) left out of --index draws: the six answers' own and close relatives
RELATED = {"E10", "E11", "E12", "E13", "E14", "O24", "I10", "I11", "I12", "I13", "I15", "J45", "J46", "N39", "N30",
           "K35", "K36", "K37", "S72", "S79", "M84"}


def load_index(path):
    """The index's codes and descriptions (decision_eval.load_descriptions), the six answers in the index's format,
    and the pool of wrong options: every other code outside RELATED."""
    import decision_eval
    desc = decision_eval.load_descriptions(path)
    plain = {c.replace(".", ""): c for c in desc}
    dotted = sum("." in c for c in desc) > len(desc) / 2
    golds = {}
    for _, g in CASES:
        c = plain.get(g) or (f"{g[:3]}.{g[3:]}" if dotted and len(g) > 3 else g)
        golds[g] = (c, desc.get(c, POOL[g]))
    pool = sorted(c for c in desc if c.replace(".", "")[:3] not in RELATED)
    return desc, golds, pool


def question_for(gold, n, where, rng, index=None):
    if index is not None:
        desc, golds, pool = index
        code, text = golds[gold]
        items = [(c, desc[c]) for c in rng.sample(pool, n - 1)]
        pos = {"first": 0, "middle": (n - 1) // 2, "last": n - 1}[where]
        items.insert(pos, (code, text))
        return {"type": "choice", "instructions": QUESTION, "criteria": dict(items)}, pos, code
    others = [c for c in POOL if c != gold]
    rng.shuffle(others)
    items = [(c, POOL[c]) for c in others[: n - 1]]
    items += [(f"Z{990 + i // 100}{i % 100:02d}", f"Other condition, number {i + 1}") for i in range(n - 1 - len(items))]
    pos = {"first": 0, "middle": (n - 1) // 2, "last": n - 1}[where]
    items.insert(pos, (gold, POOL[gold]))
    return {"type": "choice", "instructions": QUESTION, "criteria": dict(items)}, pos, gold


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=("OSLER", "DREX"))
    ap.add_argument("--project-dir", required=True, help="the models folder (MODELS in realdata.conf)")
    ap.add_argument("--no-fla", action="store_true", help="run the Gated DeltaNet layers without flash-linear-attention")
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)), help="comma-separated list lengths (2-255)")
    ap.add_argument("--index", help="code index (icd_snomed_index.jsonl): wrong options drawn from it, no padding")
    ap.add_argument("--context-words", type=int, default=0, help="words of made-up filler before each statement")
    ap.add_argument("--gpu", default="0")
    args = ap.parse_args()
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    if not lengths or min(lengths) < 2 or max(lengths) > 255:
        sys.exit("--lengths: list lengths must be between 2 and 255")
    if args.no_fla:   # before anything imports transformers: find_spec('fla') -> None, import fla -> ImportError
        sys.modules["fla"] = None
    import importlib
    import lh_core
    index = load_index(args.index) if args.index else None
    if index:
        print(f"options from {args.index}: {len(index[2])} codes to draw from; answers as "
              f"{', '.join(c for c, _ in index[1].values())}")
    adapter_mod = importlib.import_module(lh_core.MODELS_INFO[args.model]["file"][:-3])
    spec = {"config": {"max_tokens": 16000, "seed": 0}, "device": f"cuda:{args.gpu}",
            "project_dir": str(Path(args.project_dir).expanduser())}
    adapter = adapter_mod.Adapter(spec)
    adapter.check_environment()
    adapter.load()   # Osler: includes the 3-option self-check
    if args.model == "OSLER":
        print(f"kernels: {adapter.model.kernels}")

    tag = (f"{args.model}{' no-fla' if args.no_fla else ''}{' index' if index else ''}"
           f"{f' ctx{args.context_words}' if args.context_words else ''}")
    rng, rows = random.Random(0), []
    for n in lengths:
        for state, gold in CASES:
            for where in ("first", "middle", "last"):
                question, pos, right = question_for(gold, n, where, rng, index)
                note = context(args.context_words, rng)
                record = {"state": f"{note}\n\n{state}" if note else state, "questions": {lh_core.QUESTION_ID: question}}
                p = adapter.predict(record)
                keys = list(question["criteria"])
                top = max(p, key=p.get)
                rows.append({"n": n, "where": where, "right": top == right, "p": p[right],
                             "wrong_pos": None if top == right else keys.index(top) + 1,
                             "pick": None if top == right else f"{right} -> {top}: {question['criteria'][top]}"})
        cell = [r for r in rows if r["n"] == n]
        by = {w: sum(r["right"] for r in cell if r["where"] == w) for w in ("first", "middle", "last")}
        wrong = sorted(r["wrong_pos"] for r in cell if r["wrong_pos"])
        print(f"{tag} | {n:>3} options | right: first {by['first']}/6, "
              f"middle {by['middle']}/6, last {by['last']}/6 | mean p(right) {statistics.mean(r['p'] for r in cell):.3f}"
              f" | wrong picks at positions {wrong if wrong else '-'}", flush=True)
        for r in [r for r in cell if r["pick"]][:3]:
            print(f"    e.g. {r['where']}: {r['pick'][:110]}")
    total = sum(r["right"] for r in rows)
    print(f"\n{tag}: {total}/{len(rows)} right overall")


if __name__ == "__main__":
    main()
