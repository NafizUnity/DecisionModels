"""Does Osler-9B answer obvious questions right in this env? Made-up requests only (no data, no patient text).

Loads the checkpoint's own d3_runtime.D3 exactly as model_osler.py does (max_length 16000, batch 1, local folder) and
asks made-up coding questions whose answer is obvious, with the right option at different positions and lists of 3 to
120 options. Each case runs under three attention-backend settings of PyTorch's SDPA:
  default    whatever PyTorch picks (on recent NVIDIA GPUs this can be cuDNN attention);
  no_cudnn   cuDNN attention switched off (what Drex's own runtime does: torch.backends.cuda.enable_cudnn_sdp(False));
  math       the plain reference implementation only (slow, but no fused kernel).
A working model puts most probability on the obvious option. Prints one line per case and setting, then a verdict.

    env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 ~/DecisionModels/miniforge3/envs/realdata-osler/bin/python \
        osler_check.py --weights ~/DecisionModels/models/osler-9b
"""
import argparse
import importlib
import random
import sys
from pathlib import Path

# made-up option pool: real ICD-10-CA style codes with their usual descriptions (no data from any dataset)
POOL = {
    "E119": "Type 2 diabetes mellitus without complications",
    "I10": "Essential (primary) hypertension",
    "J459": "Asthma, unspecified",
    "N390": "Urinary tract infection, site not specified",
    "J189": "Pneumonia, unspecified",
    "I489": "Atrial fibrillation and atrial flutter, unspecified",
    "K359": "Acute appendicitis, unspecified",
    "M545": "Low back pain",
    "F329": "Depressive episode, unspecified",
    "G439": "Migraine, unspecified",
    "D649": "Anaemia, unspecified",
    "E039": "Hypothyroidism, unspecified",
    "K219": "Gastro-oesophageal reflux disease without oesophagitis",
    "N189": "Chronic kidney disease, unspecified",
    "I500": "Congestive heart failure",
    "J449": "Chronic obstructive pulmonary disease, unspecified",
    "S7200": "Fracture of neck of femur, closed",
    "A099": "Gastroenteritis and colitis of unspecified origin",
    "L039": "Cellulitis, unspecified",
    "R509": "Fever, unspecified",
}
CASES = [  # (state, the obvious code)
    ("Patient with poorly controlled type 2 diabetes.", "E119"),
    ("History of high blood pressure, on amlodipine.", "I10"),
    ("Known asthmatic, uses salbutamol inhaler.", "J459"),
    ("Dysuria and positive urine culture: urinary tract infection.", "N390"),
    ("Right lower quadrant pain; CT shows acute appendicitis.", "K359"),
    ("Hip fracture after a fall: fractured neck of femur.", "S7200"),
]
QUESTION = "Which ICD-10-CA code best matches the diagnosis described above?"


def filler(n, rng):
    """n made-up extra options (code-like keys, plain descriptions) to make long lists."""
    return {f"Z{900 + i:03d}{i % 10}": f"Unrelated condition number {i} ({rng.choice(['left', 'right', 'bilateral'])})"
            for i in range(n)}


def build(state, gold, n_options, position, rng):
    others = [c for c in POOL if c != gold]
    rng.shuffle(others)
    keys = others[: max(0, n_options - 1)]
    extra = filler(max(0, n_options - 1 - len(keys)), rng)
    items = [(k, POOL[k]) for k in keys] + list(extra.items())
    items.insert(min(position, len(items)), (gold, POOL[gold]))
    return {"type": "choice", "instructions": QUESTION, "criteria": dict(items[:n_options])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True, help="the Osler checkpoint folder (models/osler-9b)")
    ap.add_argument("--max-length", type=int, default=16000)
    args = ap.parse_args()
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    weights = Path(args.weights).expanduser()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(weights))
    d3 = importlib.import_module("d3_runtime")
    model = d3.D3.from_pretrained(str(weights), device="cuda:0", batch_size=1, verify="fast",
                                  local_files_only=True, max_length=args.max_length)
    print(f"GPU {torch.cuda.get_device_name(0)} | torch {torch.__version__} | cudnn {torch.backends.cudnn.version()} | "
          f"kernels {getattr(model, 'kernels', {})} | attention mode {model.attention_mode}")

    rng = random.Random(0)
    plan = []   # (label, state, question, gold)
    for i, (state, gold) in enumerate(CASES):
        for n, pos in ((3, i % 3), (20, (5 * i) % 20), (120, (37 * i) % 120)):
            plan.append((f"case{i + 1} n={n:<3} gold at {pos + 1:<3}", state, build(state, gold, n, pos, rng), gold))

    settings = {
        "default": None,
        "no_cudnn": [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
        "math": [SDPBackend.MATH],
    }
    right = {s: 0 for s in settings}
    for label, state, question, gold in plan:
        cells = []
        for s, backends in settings.items():
            with (sdpa_kernel(backends) if backends else torch.no_grad()):
                p = model.system_one(state=state, questions={"q": question})["answers"]["q"]["probabilities"]
            top = max(p, key=p.get)
            right[s] += top == gold
            cells.append(f"{s}: p(gold) {p[gold]:.3f} top {'OK ' if top == gold else top:<6}")
        print(f"{label} | " + " | ".join(cells), flush=True)

    n = len(plan)
    print("\nright answers: " + ", ".join(f"{s} {right[s]}/{n}" for s in settings))
    good = {s for s in settings if right[s] >= 0.9 * n}
    if good == set(settings):
        print("VERDICT: Osler answers the obvious cases under every setting: the model and env work; look at the inputs.")
    elif not good:
        print("VERDICT: Osler fails even with the reference attention (math): the weights, kernels (flash-linear-attention)"
              " or the runtime do not work in this env.")
    else:
        print(f"VERDICT: Osler works only with {sorted(good)}: an attention backend breaks it; the run must force a good one.")


if __name__ == "__main__":
    main()
