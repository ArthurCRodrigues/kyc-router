"""Freeze the dark/bright pixel cut-offs before any Phase 5 pipeline outcome exists.

    PYTHONPATH=src .venv/bin/python -m experiments.calibrate_quality_features

Rule (declared before running, label-free): "very dark" is at or below the 1st
percentile, and "nearly saturated" at or above the 99th percentile, of pooled
grayscale values from clean rectified *training* photographs. Those 70 real
captures define ordinary acquisition variation. Validation photographs only check
that the percentiles are stable; templates and synthetic ladders only check that
the resulting features respond to exposure. Test pixels are never opened.

The script proposes values and saves evidence. The frozen values are copied into
configs/quality_features_v1.json by hand, so a rerun cannot silently change them.
"""

import cv2
import numpy as np
import pandas as pd

from kyc_router.degradation import load_degradation_config
from kyc_router.quality import quality_features
from .benchmark_data import load_bases, render
from .donut_workshop import ROOT, environment, new_run, setup, sha, write_json

LOW_PERCENTILE, HIGH_PERCENTILE = 1.0, 99.0


def pooled_gray(images):
    return np.concatenate([cv2.cvtColor(i, cv2.COLOR_RGB2GRAY).ravel() for i in images])


def main():
    setup(2026)
    run = new_run("phase5_calibration")
    degradation = load_degradation_config(ROOT / "configs/controlled_degradations_v1.json")
    bases = load_bases(("train", "validation"), read_truth=False)
    by_split = {s: [b for b in bases if b["split"] == s] for s in ("train", "validation")}
    assert len(by_split["train"]) == 70 and len(by_split["validation"]) == 15

    percentiles = {}
    for split, group in by_split.items():
        for source in ("photo", "template"):
            gray = pooled_gray([b[source] for b in group])
            percentiles[f"{split}_{source}"] = {
                "pixels": int(gray.size),
                "p1": float(np.percentile(gray, LOW_PERCENTILE)),
                "p99": float(np.percentile(gray, HIGH_PERCENTILE)),
            }
    dark = int(np.floor(percentiles["train_photo"]["p1"]))
    bright = int(np.ceil(percentiles["train_photo"]["p99"]))

    # Response check: features on clean, exposure ladders, and photos (no outcomes).
    rows = []
    for split, group in by_split.items():
        for base in group:
            for family in ("underexposure", "overexposure"):
                for severity in range(6):
                    image, _ = render(base, {"base_source": "template", "family": family, "severity": severity}, degradation)
                    rows.append({"split": split, "identity_key": base["identity_key"], "source": "template",
                                 "family": family, "severity": severity,
                                 **quality_features(image, dark_threshold=dark, bright_threshold=bright)})
            rows.append({"split": split, "identity_key": base["identity_key"], "source": "photo",
                         "family": "none", "severity": 0, "capture_condition": base["capture_condition"],
                         **quality_features(base["photo"], dark_threshold=dark, bright_threshold=bright)})
    features = pd.DataFrame(rows)
    features.to_csv(run / "calibration_features.csv", index=False)
    ladder = (features.loc[features.source == "template"]
              .groupby(["split", "family", "severity"])[["mean_brightness", "dark_pixel_fraction", "bright_pixel_fraction"]]
              .median().reset_index())
    ladder.to_csv(run / "exposure_ladder_medians.csv", index=False)
    photos = (features.loc[features.source == "photo"]
              .groupby(["split", "capture_condition"])[["mean_brightness", "dark_pixel_fraction", "bright_pixel_fraction"]]
              .median().reset_index())
    photos.to_csv(run / "photo_condition_medians.csv", index=False)

    proposal = {
        "rule": f"dark = floor(P{LOW_PERCENTILE:g}), bright = ceil(P{HIGH_PERCENTILE:g}) of pooled grayscale, clean rectified training photographs",
        "dark_threshold": dark, "bright_threshold": bright,
        "percentiles": percentiles,
        "validation_shift": {
            "p1": percentiles["validation_photo"]["p1"] - percentiles["train_photo"]["p1"],
            "p99": percentiles["validation_photo"]["p99"] - percentiles["train_photo"]["p99"],
        },
        "pipeline_outcomes_used": False, "test_opened": False,
        "sources_sha256": {p: sha(ROOT / p) for p in [
            "experiments/calibrate_quality_features.py", "experiments/benchmark_data.py",
            "src/kyc_router/quality.py", "src/kyc_router/canonical.py", "src/kyc_router/degradation.py",
            "configs/controlled_degradations_v1.json", "splits/alb_id_v1.csv"]},
    }
    write_json(run / "proposal.json", proposal)
    write_json(run / "environment.json", environment())
    print("RUN", run.relative_to(ROOT))
    print(pd.Series({k: v for k, v in proposal.items() if k in ("dark_threshold", "bright_threshold")}).to_string())
    print(pd.DataFrame(percentiles).T.to_string())
    print(ladder.loc[ladder.split == "validation"].to_string(index=False))
    print(photos.to_string(index=False))


if __name__ == "__main__":
    main()
