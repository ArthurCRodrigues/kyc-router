"""Whole-card extraction with an instruction-following vision-language model.

The model receives the canonical card and a prompt asking for the seven v1
fields as JSON. Its text is parsed strictly, then passed through the same
normalization and validators as the OCR and Donut paths. A reply that is not a
single JSON object is a structural failure, recorded rather than repaired.

No dataset loading, reference input, fallback, or serving logic lives here.
Use load_vlm_pipeline for verified, manifest-described artifacts.
"""

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import re
import time

import torch

from .geometry import check_rgb
from .normalization import normalize_document_values
from .schema import REQUIRED_FIELDS
from .validation import validate_document_values

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def parse_json_fields(text: str) -> dict:
    """Parse one JSON object; never guess. Returns fields or a failure reason.

    Accepted: optional surrounding whitespace and one Markdown code fence, which
    instruction-tuned models commonly emit. Everything else must be one JSON
    object whose values are strings (or null). Keys are kept as produced so
    missing and extra keys remain visible to scoring.
    """
    body = text.strip()
    fenced = _FENCE.match(body)
    if fenced:
        body = fenced.group(1).strip()
    try:
        value = json.loads(body)
    except json.JSONDecodeError as error:
        return {"fields": None, "structural_failure": True, "reason": f"invalid_json: {error.msg}"}
    if not isinstance(value, dict):
        return {"fields": None, "structural_failure": True, "reason": "not_an_object"}
    if any(v is not None and not isinstance(v, str) for v in value.values()):
        return {"fields": None, "structural_failure": True, "reason": "non_string_value"}
    return {"fields": value, "structural_failure": False, "reason": None}


def build_prompt(template: str) -> str:
    """The frozen prompt text; the JSON skeleton lists the canonical keys."""
    skeleton = json.dumps({field: "" for field in REQUIRED_FIELDS}, indent=2)
    return template.replace("{schema}", skeleton)


class VlmPipeline:
    """One loaded chat VLM, one canonical whole image per call; sequential use."""

    def __init__(self, processor, model, *, prompt: str, generation: Mapping, device="cuda:0",
                 canonical_size=(1084, 680)):
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"}:
            raise ValueError("Only CPU and CUDA devices are supported.")
        self.processor = processor
        self.model = model.to(self.device).eval()
        self.prompt = prompt
        self.generation = dict(generation)
        self.canonical_size = tuple(canonical_size)

    def _synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def extract(self, canonical_rgb) -> dict:
        """Return seven normalized fields plus the unmodified reply and parse evidence.

        Same boundary as Donut: chat templating, image preprocessing, generation,
        decoding, parsing, normalization, and validation are all inside latency_ms.
        """
        from PIL import Image

        check_rgb(canonical_rgb, self.canonical_size)
        self._synchronize()
        start = time.perf_counter()
        messages = [{"role": "user", "content": [
            {"type": "image", "image": Image.fromarray(canonical_rgb)},
            {"type": "text", "text": self.prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        self._synchronize()
        inference_start = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, **self.generation)
        self._synchronize()
        inference_ms = (time.perf_counter() - inference_start) * 1000
        ids = generated[0, prompt_tokens:].detach().cpu().tolist()
        reply = self.processor.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        parsed = parse_json_fields(reply)
        raw = parsed["fields"]
        fields = normalize_document_values({f: None if raw is None else raw.get(f) for f in REQUIRED_FIELDS})
        validation = validate_document_values(fields)
        missing = sorted(set(REQUIRED_FIELDS) - set(raw or {}))
        extra = sorted(set(raw or {}) - set(REQUIRED_FIELDS))
        schema_valid = not parsed["structural_failure"] and not missing and not extra
        validation.update(schema_is_valid=schema_valid, missing_fields=tuple(missing), unexpected_fields=tuple(extra))
        validation["is_valid"] = validation["is_valid"] and schema_valid
        eos_ids = self.generation.get("eos_token_id")
        eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
        eos = any(i in eos_ids for i in ids)
        self._synchronize()
        return {
            "fields": fields, "raw_fields": raw, "raw_sequence": reply, "generated_token_ids": ids,
            "parse": parsed, "validation": validation, "prompt_tokens": prompt_tokens,
            "eos_emitted": eos,
            "length_limit_reached_without_eos": not eos and len(ids) >= self.generation["max_new_tokens"],
            "inference_latency_ms": inference_ms, "latency_ms": (time.perf_counter() - start) * 1000,
        }


def load_vlm_pipeline(manifest_path, *, device="cuda:0", artifact_root=None) -> VlmPipeline:
    """Verify every weight file against the manifest, then load without network access."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("pipeline_version") != "vlm_v1":
        raise ValueError("Unsupported VLM pipeline manifest version.")
    if tuple(manifest["required_fields"]) != REQUIRED_FIELDS or manifest["canonical_size"] != [1084, 680]:
        raise ValueError("Manifest schema or canonical size differs from the v1 contract.")
    root = Path(artifact_root).resolve() if artifact_root is not None else manifest_path.parent.parent
    checkpoint = root / manifest["checkpoint_relative_path"]
    for filename, expected in manifest["checkpoint_files_sha256"].items():
        if Path(filename).name != filename:
            raise ValueError(f"Invalid checkpoint filename: {filename!r}")
        path = checkpoint / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing VLM artifact: {path}")
        with path.open("rb") as artifact:
            if hashlib.file_digest(artifact, "sha256").hexdigest() != expected:
                raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[manifest["precision"]]
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True, **manifest.get("processor_kwargs", {}))
    model = AutoModelForImageTextToText.from_pretrained(checkpoint, local_files_only=True, dtype=dtype)
    adapter = manifest.get("adapter_relative_path")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, root / adapter).merge_and_unload()
    generation = dict(manifest["generation"])
    if generation.get("eos_token_id") is None:
        generation["eos_token_id"] = model.generation_config.eos_token_id
    generation.setdefault("pad_token_id", processor.tokenizer.pad_token_id)
    return VlmPipeline(processor, model, prompt=build_prompt(manifest["prompt_template"]),
                       generation=generation, device=device, canonical_size=manifest["canonical_size"])
