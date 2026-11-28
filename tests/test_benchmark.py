import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from meibosam.benchmark import BenchmarkSpec, run_benchmark
from meibosam.models import TinySegmenter


def test_benchmark_compares_multiple_checkpoints(tmp_path: Path):
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[4:12, 5:11] = 180
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:12, 5:11] = 255
    Image.fromarray(image).save(tmp_path / "image.png")
    Image.fromarray(mask).save(tmp_path / "mask.png")
    (tmp_path / "manifest.csv").write_text(
        "sample_id,patient_id,image_path,mask_path,quality,split\n"
        "case,p1,image.png,mask.png,HQ,test\n",
        encoding="utf-8",
    )
    config = tmp_path / "model.yaml"
    config.write_text("""
device: cpu
output_dir: model_output
data: {manifest: manifest.csv, image_size: [16, 16], num_workers: 0}
model: {name: tiny}
train: {threshold: 0.5, amp: false}
inference: {mode: resize, window_size: [16, 16], overlap: 0.25, batch_size: 1}
""", encoding="utf-8")
    checkpoint = tmp_path / "tiny.pt"
    torch.save({"model": TinySegmenter().state_dict()}, checkpoint)
    spec = tmp_path / "benchmark.yaml"
    spec.write_text(f"""
output_dir: benchmark
reference: first
qualities: [HQ]
models:
  - {{id: first, config: model.yaml, checkpoint: {checkpoint.name}}}
  - {{id: second, config: model.yaml, checkpoint: {checkpoint.name}}}
""", encoding="utf-8")
    parsed = BenchmarkSpec.from_yaml(spec)
    assert parsed.reference == "first"
    run_benchmark(spec)
    summary = list(csv.DictReader((tmp_path / "benchmark" / "benchmark_summary.csv").open(
        encoding="utf-8-sig"
    )))
    assert len(summary) == 2
    assert float(summary[1]["delta_dice"]) == 0.0
    assert (tmp_path / "benchmark" / "comparison_panels" / "hq" / "case.png").is_file()

