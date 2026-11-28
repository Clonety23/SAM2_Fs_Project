import csv
from pathlib import Path

import numpy as np
from PIL import Image

from data_preprocessing.build_manifest import build_manifest, parse_args


def _save_pair(image_dir: Path, mask_dir: Path, stem: str):
    image_dir.mkdir(exist_ok=True); mask_dir.mkdir(exist_ok=True)
    Image.fromarray(np.zeros((8, 10, 3), dtype=np.uint8)).save(image_dir / f"{stem}.png")
    mask = np.zeros((8, 10), dtype=np.uint8); mask[2:5, 3:7] = 255
    Image.fromarray(mask).save(mask_dir / f"{stem}.png")


def test_builds_expected_splits_and_hides_unlabeled_masks(tmp_path):
    hqi, hqm, lqi, lqm = [tmp_path / name for name in ("hqi", "hqm", "lqi", "lqm")]
    for i in range(10): _save_pair(hqi, hqm, f"h{i:02}")
    for i in range(8): _save_pair(lqi, lqm, f"l{i:02}")
    output = tmp_path / "data" / "manifest.csv"
    args = parse_args(["--hq-images", str(hqi), "--hq-masks", str(hqm),
                       "--lq-images", str(lqi), "--lq-masks", str(lqm),
                       "--output", str(output), "--lq-fewshot-count", "2",
                       "--lq-calibration-count", "2",
                       "--lq-test-count", "2", "--verify-images"])
    summary = build_manifest(args)
    assert summary["counts"] == {"HQ/test": 2, "HQ/val": 1, "HQ/train": 7,
                                  "LQ/test": 2, "LQ/calibration": 2,
                                  "LQ/fewshot": 2, "LQ/unlabeled": 2}
    with output.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all(not row["mask_path"] for row in rows if row["split"] == "unlabeled")
    assert all(row["mask_path"] for row in rows if row["split"] != "unlabeled")


def test_unpaired_lq_images_are_unlabeled(tmp_path):
    hqi, hqm, lqi, lqm = [tmp_path / name for name in ("hqi", "hqm", "lqi", "lqm")]
    _save_pair(hqi, hqm, "h0")
    for i in range(3):
        _save_pair(lqi, lqm, f"l{i}")
    lqi.mkdir(exist_ok=True)
    Image.fromarray(np.zeros((8, 10, 3), dtype=np.uint8)).save(lqi / "l_unpaired.png")
    output = tmp_path / "data" / "manifest.csv"
    args = parse_args(["--hq-images", str(hqi), "--hq-masks", str(hqm),
                       "--lq-images", str(lqi), "--lq-masks", str(lqm),
                       "--output", str(output), "--lq-test-count", "1",
                       "--lq-fewshot-count", "1", "--lq-calibration-count", "1"])
    summary = build_manifest(args)
    assert summary["counts"]["LQ/unlabeled"] == 1
    with output.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    unpaired = next(row for row in rows if row["sample_id"] == "lq_l_unpaired")
    assert unpaired["split"] == "unlabeled"
    assert unpaired["mask_path"] == ""
