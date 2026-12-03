"""Export the 200 canonical base images (no reference values) for remote rendering.

    PYTHONPATH=src:. .venv/bin/python -m experiments.export_bases
    .venv/bin/modal volume put kyc-router-data outputs/benchmark_bases/<run> /bases/<run>

Remote GPU workers re-create every Phase 5 observation from these bases with the
unchanged benchmark_data.render code and check each result against the pixel
hash recorded in Phase 5. Uploading 200 lossless bases (instead of 2,700 rendered
observations) keeps the transfer small and makes any rendering drift detectable.

Only geometry and pixels leave the machine: ground-truth value strings are never
read (load_bases(read_truth=False)), so the sealed test references stay sealed.
"""

import json

import cv2

from .benchmark_data import load_bases, pixel_sha256
from .donut_workshop import ROOT, new_run, write_json


def main():
    run = new_run("benchmark_bases")
    (run / "images").mkdir()
    bases = load_bases(("train", "validation", "test"), read_truth=False)
    assert len(bases) == 100
    index = []
    for base in bases:
        entry = {k: base[k] for k in ("identity_key", "sample_id", "split", "capture_device",
                                      "capture_condition", "rectangles")}
        for source in ("template", "photo"):
            name = f"images/{base['sample_id']}_{source}.png"
            ok, png = cv2.imencode(".png", cv2.cvtColor(base[source], cv2.COLOR_RGB2BGR))
            assert ok
            (run / name).write_bytes(png.tobytes())
            back = cv2.cvtColor(cv2.imdecode(png, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            assert pixel_sha256(back) == pixel_sha256(base[source]), name  # lossless round trip
            entry[f"{source}_png"] = name
            entry[f"{source}_pixel_sha256"] = pixel_sha256(base[source])
        index.append(entry)
    write_json(run / "bases.json", index)
    print("RUN", run.relative_to(ROOT), "identities", len(index))


if __name__ == "__main__":
    main()
