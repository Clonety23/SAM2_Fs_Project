from pathlib import Path

import pytest

from meibosam.config import ProjectConfig


def test_pseudo_ablation_requires_manifest(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("""
data: {manifest: manifest.csv}
ablation:
  use_hq_gt: true
  use_pseudo_labels: true
""", encoding="utf-8")
    with pytest.raises(ValueError, match="pseudo_manifest"):
        ProjectConfig.from_yaml(path)


def test_ablation_paths_resolve_relative_to_config(tmp_path: Path):
    path = tmp_path / "experiment.yaml"
    path.write_text("""
output_dir: result
data: {manifest: manifest.csv}
ablation:
  use_hq_gt: true
  initial_checkpoint: weights/base.pt
""", encoding="utf-8")
    cfg = ProjectConfig.from_yaml(path)
    assert Path(cfg.output_dir) == tmp_path / "result"
    assert Path(cfg.ablation.initial_checkpoint) == tmp_path / "weights" / "base.pt"


def test_formal_config_enables_documented_training_path():
    cfg = ProjectConfig.from_yaml(Path(__file__).parents[1] / "configs" / "formal_train.yaml")
    assert cfg.inference.window_size == (1024, 1024)
    assert cfg.inference.tta_enabled
    assert cfg.model.decoder_type == "medical_multiscale"
    assert not cfg.model.freeze_image_encoder
    assert cfg.model.normalization == "minus_one_one"
    assert cfg.train.deep_supervision
    assert cfg.train.deep_supervision_weights == (0.1, 0.2, 0.3, 0.4)
    assert cfg.data.vertical_flip_probability == 0.25
    assert cfg.data.shift_scale_rotate_probability == 0.5
    assert cfg.data.gaussian_noise_probability == 0.15
    assert not cfg.data.color_augmentation
