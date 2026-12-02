"""MIDV adapter and observation plan for the Phase 5 benchmark.

This is research code, not package code: it knows MIDV paths, the split
manifest, the published capture table, and how references are read.

Sealing rule: test images may be loaded so the frozen pipelines can run on
them, but test ground-truth ``value`` strings are never read here. Scoring test
rows is a later, explicitly authorized step (see docs/guides/benchmark-usage.md).
"""

import hashlib

import cv2
import numpy as np
import pandas as pd

from kyc_router.canonical import canonical_photo, canonical_template
from kyc_router.degradation import FAMILIES, degrade
from kyc_router.geometry import rectangles_from_template
from kyc_router.normalization import normalize_document_values
from kyc_router.schema import RAW_TO_CANONICAL
from .donut_workshop import ROOT, read_json

DOCUMENT_TYPE = "alb_id"

# Published MIDV-2020 still-photo capture table, decoded in notebook 01 (cell 42).
CAPTURE_RANGES = (
    (0, 9, "iPhone XR", "projective distortion"),
    (10, 19, "Samsung Galaxy S10", "projective distortion"),
    (20, 24, "iPhone XR", "text background"),
    (25, 29, "Samsung Galaxy S10", "text background"),
    (30, 34, "iPhone XR", "keyboard background"),
    (35, 39, "Samsung Galaxy S10", "keyboard background"),
    (40, 44, "iPhone XR", "outdoors"),
    (45, 49, "Samsung Galaxy S10", "outdoors"),
    (50, 54, "iPhone XR", "table background"),
    (55, 59, "Samsung Galaxy S10", "table background"),
    (60, 64, "iPhone XR", "highlights/reflections"),
    (65, 69, "Samsung Galaxy S10", "highlights/reflections"),
    (70, 79, "iPhone XR", "low light"),
    (80, 89, "Samsung Galaxy S10", "low light"),
    (90, 94, "iPhone XR", "cloth background"),
    (95, 99, "Samsung Galaxy S10", "cloth background"),
)


def capture_metadata(sample_id: str) -> dict:
    number = int(sample_id)
    matches = [(d, c) for lo, hi, d, c in CAPTURE_RANGES if lo <= number <= hi]
    if len(matches) != 1:
        raise ValueError(f"No unique capture entry for sample {sample_id!r}.")
    return {"capture_device": matches[0][0], "capture_condition": matches[0][1]}


def read_manifest() -> pd.DataFrame:
    manifest = pd.read_csv(ROOT / "splits/alb_id_v1.csv", dtype={"sample_id": "string"})
    assert manifest.identity_key.is_unique
    assert manifest.split.value_counts().to_dict() == {"train": 70, "validation": 15, "test": 15}
    return manifest.sort_values("identity_key").reset_index(drop=True)


def pixel_sha256(image: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def load_bases(splits, *, read_truth: bool) -> list[dict]:
    """Return one record per identity with canonical template/photo pixels.

    ``read_truth`` must be False whenever ``test`` is requested.
    """
    splits = tuple(splits)
    if not set(splits) <= {"train", "validation", "test"}:
        raise ValueError(f"Unknown split in {splits}.")
    if read_truth and "test" in splits:
        raise PermissionError("Test references stay sealed in Phase 5.")
    manifest = read_manifest()
    chosen = manifest.loc[manifest.split.isin(splits)]
    root = ROOT / "data/raw"
    wanted = {f"{s}.jpg" for s in chosen.sample_id}
    records = {}
    for source in ("templates", "photo"):
        meta = read_json(root / source / f"annotations/{DOCUMENT_TYPE}.json")["_via_img_metadata"]
        records[source] = {r["filename"]: r for r in meta.values() if r["filename"] in wanted}
        assert len(records[source]) == len(chosen)

    def region(record, name):
        matches = [r for r in record["regions"] if r["region_attributes"].get("field_name") == name]
        assert len(matches) == 1, name
        return matches[0]

    bases = []
    for row in chosen.itertuples():
        name = f"{row.sample_id}.jpg"
        template, photo = records["templates"][name], records["photo"][name]
        template_bgr = cv2.imread(str(root / "templates/images" / DOCUMENT_TYPE / name))
        photo_bgr = cv2.imread(str(root / "photo/images" / DOCUMENT_TYPE / name))
        assert template_bgr is not None and photo_bgr is not None
        quad = region(photo, "doc_quad")["shape_attributes"]
        corners = list(zip(quad["all_points_x"], quad["all_points_y"]))
        height, width = template_bgr.shape[:2]
        base = {
            "identity_key": row.identity_key, "sample_id": row.sample_id, "split": row.split,
            "template": canonical_template(template_bgr), "photo": canonical_photo(photo_bgr, corners),
            # Geometry only: rectangles_from_template never reads value strings.
            "rectangles": rectangles_from_template(template, width, height),
            **capture_metadata(row.sample_id),
        }
        if read_truth:
            raw = {canonical: region(template, raw_name)["region_attributes"]["value"]
                   for raw_name, canonical in RAW_TO_CANONICAL.items()}
            base["truth_raw"], base["truth"] = raw, normalize_document_values(raw)
        bases.append(base)
    return bases


def observation_plan(identity_key: str) -> list[dict]:
    """27 observations per identity: clean template, 5x5 synthetic, one photo."""
    plan = [{"base_source": "template", "family": "none", "severity": 0}]
    plan += [{"base_source": "template", "family": f, "severity": s} for f in FAMILIES for s in range(1, 6)]
    plan.append({"base_source": "photo", "family": "none", "severity": 0})
    for item in plan:
        item["identity_key"] = identity_key
        item["observation_id"] = f"{identity_key}/{item['base_source']}/{item['family']}/{item['severity']}"
    return plan


def render(base: dict, item: dict, degradation_config) -> tuple[np.ndarray, dict]:
    """Deterministically produce one observation's pixels and its metadata."""
    if item["base_source"] == "photo":
        meta = {"degradation_family": "none", "exposure_direction": None, "severity": 0,
                "parameter_values": {}, "random_seed": None,
                "transform_version": degradation_config["transform_version"]}
        return base["photo"], meta
    if item["family"] == "none":
        return degrade(base["template"], "blur", 0, degradation_config)
    return degrade(base["template"], item["family"], item["severity"], degradation_config)
