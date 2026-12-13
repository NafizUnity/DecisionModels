"""Osler-9B worker (abhinand/Osler-9B, a d3 code-readout decision model on Qwen3.5-9B). Runs in the `realdata-osler`
conda env (an unchanged copy of realdata-drex: flash-linear-attention 0.6.0; the model's requirements.txt pins 0.5.2,
whose kernels do not load on that env's triton 3.9).

Same request format as Drex: the record's state and its one choice question (instructions, criteria {code: description})
go to the model's own runtime unchanged. The runtime shows each option as "<answer letter>: <code>: <description>",
scores the answer letters at the last prompt position (a 255-way readout; we give it at most 30 options, see lh_core) and returns a probability
per option keyed by our codes, after its own calibration temperature (which never changes the top option).

Loaded through the checkpoint's d3_runtime.D3 (not AutoModel): AutoModel's loader drops max_length, and the runtime has
no input limit by default. Here: the run's max_tokens (16,000, as Drex), batch size 1 (one question per forward pass, no
padding), integrity check "fast" against the checkpoint's MODEL_MANIFEST.json, local folder only (no Hub access).
"""
import gc
import hashlib
import importlib
import sys
from importlib import metadata
from pathlib import Path

import lh_core
from lh_core import EnvironmentMismatch, OverlongInput

INFO = lh_core.MODELS_INFO["OSLER"]
RUNTIME_FILES = ("d3_runtime.py", "d3_format.py", "decision_config.json", "readout.safetensors", "MODEL_MANIFEST.json")


class Adapter:
    name = "OSLER"
    quantization = "native"   # BF16 backbone, FP32 readout (fixed by the checkpoint)
    min_free_vram_gb = INFO["min_vram_gb"]

    def __init__(self, spec):
        self.spec, self.cfg, self.device = spec, spec["config"], spec["device"]
        self.weights = Path(spec["project_dir"]) / INFO["weights_dir"]
        self.max_tokens = int(self.cfg["max_tokens"])

    def check_environment(self):
        import torch
        if sys.version_info[:2] != (3, 12):
            raise EnvironmentMismatch(f"expected Python 3.12 (realdata-osler), found {sys.version.split()[0]}")
        if metadata.version("transformers") != "5.17.0":
            raise EnvironmentMismatch(f"Osler pins transformers 5.17.0, found {metadata.version('transformers')}")
        try:
            fla = metadata.version("flash-linear-attention")
        except metadata.PackageNotFoundError as exc:
            raise EnvironmentMismatch("flash-linear-attention is not installed; rerun setup") from exc
        if fla != "0.6.0":
            raise EnvironmentMismatch(f"realdata-osler uses Drex's flash-linear-attention 0.6.0, found {fla}")
        if not torch.cuda.is_available():
            raise EnvironmentMismatch("CUDA is not available")
        missing = [f for f in RUNTIME_FILES if not (self.weights / f).is_file()]
        if missing:
            raise EnvironmentMismatch(f"{self.weights} lacks {missing}; run realdata_setup.sh")

    def load(self):
        import torch
        torch.manual_seed(self.cfg["seed"])
        sys.dont_write_bytecode = True           # the checkpoint folder may be a link into a shared, read-only cache
        sys.path.insert(0, str(self.weights))    # after lh_core was imported
        d3 = importlib.import_module("d3_runtime")
        # compare folders, not files: in a Hugging Face cache each snapshot file links to blobs/<hash>
        if Path(d3.__file__).parent.resolve() != self.weights.resolve():
            raise EnvironmentMismatch(f"imported {d3.__file__}, not the pinned copy in {self.weights}")
        self.code_sha256 = hashlib.sha256(Path(d3.__file__).read_bytes()).hexdigest()
        self.model = d3.D3.from_pretrained(str(self.weights), device=self.device, batch_size=1, verify="fast",
                                           local_files_only=True, max_length=self.max_tokens)
        if self.model.max_length != self.max_tokens or self.model.batch_size != 1 or self.model.permutation_average:
            raise EnvironmentMismatch("the runtime did not take max_length / batch_size 1 / single order")
        diff = self._self_check()   # stops the run if the obvious made-up answer does not win
        lh_core.log(f"OSLER: loaded {self.model.model_name} | input limit {self.model.max_length} tokens | batch 1 | "
                    f"choice temperature {self.model.temperatures.get('choice', self.model.temperature)} | fast path: "
                    f"{'on' if self.model.fast is not None else 'off (' + str(self.model.fast_skipped) + ')'} | "
                    f"d3_runtime.py sha256 {self.code_sha256[:12]} | self-check: max diff {diff:.1e}")

    def _answer(self, state, question):
        out = self.model.system_one(state=state, questions={lh_core.QUESTION_ID: question})
        answer = out["answers"][lh_core.QUESTION_ID]
        if "error" in answer:
            if answer["error"] == "max_length_exceeded":
                raise OverlongInput(answer.get("message", "max_length_exceeded"))
            raise ValueError(f"Osler: {answer['error']}: {answer.get('message', '')}")
        return answer["probabilities"]

    def _self_check(self):
        """A made-up request (no data): one probability per code, keyed by our codes, summing to 1; the same answer
        twice; and the runtime's own rendering shows "<letter>: <code>: <description>" for each option."""
        state = "Patient with poorly controlled type 2 diabetes."
        question = {"type": "choice", "instructions": "Which ICD-10-CA code best matches the diagnosis described above?",
                    "criteria": {"E119": "Type 2 diabetes mellitus without complications",
                                 "I10": "Essential (primary) hypertension", "J459": "Asthma, unspecified"}}
        first, second = self._answer(state, question), self._answer(state, question)
        if list(first) != list(question["criteria"]) or abs(sum(first.values()) - 1) > 1e-4:
            raise EnvironmentMismatch(f"self-check: unexpected answer keys or sum {list(first)}")
        # the obvious answer must win clearly: a model whose forward pass is broken in this env (attention backend,
        # kernels, weights) still returns well-formed probabilities, so form checks alone pass (seen 2026-12-13)
        if max(first, key=first.get) != "E119" or first["E119"] < 0.5:
            raise EnvironmentMismatch("self-check: Osler does not pick the obvious option (p(E119) "
                                      f"{first['E119']:.3f}); the model does not work in this env, see osler_check.py")
        diff = max(abs(first[k] - second[k]) for k in first)
        if diff > 1e-4:
            raise EnvironmentMismatch(f"self-check: the same request gave different probabilities (max diff {diff:.1e})")
        text = self.model.text(state, question)
        for i, (code, desc) in enumerate(question["criteria"].items()):
            if f"{self.model.codes[i]}: {code}: {desc}" not in text:
                raise EnvironmentMismatch(f"self-check: option {code} is not rendered as '<letter>: <code>: <description>'")
        return diff

    def predict(self, record):
        question = record["questions"][lh_core.QUESTION_ID]
        return self._answer(record["state"], question)

    def cleanup_after_failure(self):
        import torch
        gc.collect()
        torch.cuda.empty_cache()

    def reset_peak_vram(self):
        import torch
        torch.cuda.reset_peak_memory_stats()

    def peak_vram_gb(self):
        import torch
        return torch.cuda.max_memory_allocated() / 1024 ** 3

    def gpu_name(self):
        import torch
        return torch.cuda.get_device_name(0)


if __name__ == "__main__":
    lh_core.worker_main(Adapter)
