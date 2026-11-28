from pathlib import Path

import pytest

from meibosam.data import Sample, SegmentationDataset, validate_manifest


def sample(tmp_path: Path, sid: str, patient: str, split: str) -> Sample:
    image = tmp_path / f"{sid}.png"; image.touch()
    mask = tmp_path / f"{sid}_mask.png"; mask.touch()
    return Sample(sid, patient, image, mask, "HQ", split)


def test_patient_leakage_is_rejected(tmp_path):
    rows = [sample(tmp_path, "a", "patient-1", "train"), sample(tmp_path, "b", "patient-1", "test")]
    with pytest.raises(ValueError, match="patient leakage"):
        validate_manifest(rows)


def test_duplicate_sample_is_rejected(tmp_path):
    rows = [sample(tmp_path, "a", "p1", "train"), sample(tmp_path, "a", "p2", "val")]
    with pytest.raises(ValueError, match="duplicate"):
        validate_manifest(rows)


def test_random_crop_training_does_not_resize(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image
    image_path = tmp_path / "image.png"
    mask_path = tmp_path / "mask.png"
    Image.fromarray(np.zeros((20, 30, 3), dtype=np.uint8)).save(image_path)
    Image.fromarray(np.zeros((20, 30), dtype=np.uint8)).save(mask_path)
    row = Sample("x", "p", image_path, mask_path, "HQ", "train")
    def forbidden(*args, **kwargs):
        raise AssertionError("interpolate must not be called for crop training")
    monkeypatch.setattr("torch.nn.functional.interpolate", forbidden)
    item = SegmentationDataset([row], (16, 16), "random_crop")[0]
    assert item["image"].shape == (3, 16, 16)
    assert item["mask"].shape == (1, 16, 16)
