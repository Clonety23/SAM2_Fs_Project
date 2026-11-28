from pathlib import Path
import runpy

import pytest
import torch

from meibosam.architectures import UNet
from meibosam.config import ProjectConfig


def test_unet_preserves_odd_image_shape():
    model = UNet(in_channels=3, base_channels=4).eval()
    with torch.inference_mode():
        output = model(torch.randn(1, 3, 65, 61))
    assert output.shape == (1, 1, 65, 61)


def test_sam2_variant_selects_official_config(tmp_path: Path):
    path = tmp_path / "small.yaml"
    path.write_text("""
data: {manifest: manifest.csv}
model:
  name: sam2.1_hiera_small
  checkpoint: weights/small.pt
  input_size: 1024
inference: {mode: sliding_window, window_size: [1024, 1024]}
""", encoding="utf-8")
    cfg = ProjectConfig.from_yaml(path)
    assert cfg.model.sam2_config == "configs/sam2.1/sam2.1_hiera_s.yaml"
    assert Path(cfg.model.checkpoint) == tmp_path / "weights" / "small.pt"


def test_unknown_model_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("data: {manifest: manifest.csv}\nmodel: {name: made_up}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported model"):
        ProjectConfig.from_yaml(path)


def test_weight_catalog_contains_all_supported_pretrained_models():
    script = Path(__file__).parents[1] / "model_weights" / "download_weights.py"
    catalog = runpy.run_path(str(script))["WEIGHTS"]
    assert {
        "sam2.1_hiera_tiny", "sam2.1_hiera_small", "sam2.1_hiera_base_plus",
        "sam2.1_hiera_large", "fcn_resnet50", "deeplabv3_resnet50",
        "lraspp_mobilenet_v3_large",
    } <= set(catalog)
