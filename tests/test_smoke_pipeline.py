import csv
from pathlib import Path

import numpy as np
from PIL import Image

from meibosam.config import ProjectConfig
from meibosam.pipeline import Pipeline


def _write_case(root: Path, sid: str, quality: str, split: str, index: int):
    image = np.zeros((24, 32, 3), dtype=np.uint8)
    mask = np.zeros((24, 32), dtype=np.uint8)
    x = 3 + index % 8
    image[3:21, x:x + 4] = 220
    mask[3:21, x:x + 4] = 255
    image_path = root / f"{sid}.png"; Image.fromarray(image).save(image_path)
    mask_path = root / f"{sid}_mask.png"
    if split != "unlabeled": Image.fromarray(mask).save(mask_path)
    return {"sample_id": sid, "patient_id": f"p-{sid}", "image_path": image_path.name,
            "mask_path": "" if split == "unlabeled" else mask_path.name,
            "quality": quality, "split": split}


def test_end_to_end_pipeline(tmp_path):
    rows = [
        _write_case(tmp_path, "htrain1", "HQ", "train", 1),
        _write_case(tmp_path, "htrain2", "HQ", "train", 2),
        _write_case(tmp_path, "hval", "HQ", "val", 3),
        _write_case(tmp_path, "htest", "HQ", "test", 4),
        _write_case(tmp_path, "lfew", "LQ", "fewshot", 5),
        _write_case(tmp_path, "lunlab", "LQ", "unlabeled", 6),
        _write_case(tmp_path, "ltest", "LQ", "test", 7),
    ]
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    config = tmp_path / "config.yaml"
    config.write_text(f"""
seed: 1
device: cpu
output_dir: output
data:
  manifest: manifest.csv
  image_size: [16, 16]
model:
  name: tiny
train:
  epochs: 1
  batch_size: 2
  learning_rate: 0.001
  early_stopping_patience: 1
inference:
  mode: sliding_window
  window_size: [16, 16]
  overlap: 0.25
  batch_size: 2
pseudo:
  confidence_threshold: 0.0
  min_foreground_ratio: 0.0
  max_foreground_ratio: 1.0
  max_components: 100
""", encoding="utf-8")
    pipeline = Pipeline(ProjectConfig.from_yaml(config))
    validation_batch = next(iter(pipeline._validation_loader(
        [sample for sample in pipeline.samples if sample.sample_id == "hval"])))
    assert validation_batch["image"].shape[-2:] == (24, 32)
    pipeline.train_hq()
    pipeline.evaluate("hq")
    pipeline.train_few_shot()
    pipeline.generate_pseudo_labels()
    pipeline.self_train()
    pipeline.evaluate("final")
    pipeline.generate_report(tmp_path / "output" / "hq_best.pt")
    expected = ["hq_best.pt", "metrics_hq.json", "fewshot_best.pt", "pseudo_manifest.csv", "final_best.pt", "metrics_final.json"]
    assert all((tmp_path / "output" / name).is_file() for name in expected)
    visualizations = tmp_path / "output" / "visualizations"
    assert (visualizations / "hq" / "training" / "history.csv").is_file()
    assert (visualizations / "hq" / "training" / "loss_dice_curves.png").is_file()
    assert (visualizations / "hq" / "gradcam" / "hval.png").is_file()
    import json
    history = json.loads((visualizations / "hq" / "training" / "history.json").read_text())
    assert {"train_loss", "val_loss", "train_dice", "val_dice"} <= history[0].keys()
    assert (tmp_path / "output" / "test" / "per_case_metrics.csv").is_file()
    assert (tmp_path / "output" / "test" / "summary_metrics.md").is_file()
    assert (tmp_path / "output" / "gradcam" / "manifest.json").is_file()
    assert (tmp_path / "output" / "evaluation_metadata.json").is_file()
    assert (tmp_path / "output" / "training" / "training_curves.pdf").is_file()


def test_ablation_hq_plus_one_shot(tmp_path):
    rows = [
        _write_case(tmp_path, "htrain", "HQ", "train", 1),
        _write_case(tmp_path, "hval", "HQ", "val", 2),
        _write_case(tmp_path, "htest", "HQ", "test", 3),
        _write_case(tmp_path, "lfew1", "LQ", "fewshot", 4),
        _write_case(tmp_path, "lfew2", "LQ", "fewshot", 5),
        _write_case(tmp_path, "ltest", "LQ", "test", 6),
    ]
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    config = tmp_path / "ablation.yaml"
    config.write_text("""
seed: 7
device: cpu
output_dir: ablation_output
data: {manifest: manifest.csv, image_size: [16, 16]}
model: {name: tiny}
train: {epochs: 1, batch_size: 2, learning_rate: 0.001, early_stopping_patience: 1}
inference: {mode: resize, window_size: [16, 16]}
ablation:
  name: hq_plus_1shot
  use_hq_gt: true
  use_lq_fewshot_gt: true
  use_pseudo_labels: false
  fewshot_k: 1
""", encoding="utf-8")
    pipeline = Pipeline(ProjectConfig.from_yaml(config))
    pipeline.run_ablation()
    output = tmp_path / "ablation_output"
    assert (output / "ablation_best.pt").is_file()
    assert (output / "metrics_ablation.json").is_file()
    import json
    record = json.loads((output / "experiment_manifest.json").read_text(encoding="utf-8"))
    assert record["sources"] == {"hq_gt": 1, "lq_fewshot_gt": 1}
    assert len(record["fewshot_sample_ids"]) == 1
