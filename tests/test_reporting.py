import csv

import torch

from meibosam.architectures import UNet
from meibosam.visualization import sliding_window_gradcam

from meibosam.reporting import representative_ids, summarize_metrics, write_metric_tables


def _rows():
    return [
        {"sample_id": "worst", "dice": 0.5, "iou": 0.4, "hd95": 8.0,
         "precision": 0.6, "recall": 0.5, "specificity": 0.9, "f1": 0.5,
         "accuracy": 0.8, "asd": 4.0},
        {"sample_id": "median", "dice": 0.7, "iou": 0.6, "hd95": 5.0,
         "precision": 0.7, "recall": 0.7, "specificity": 0.92, "f1": 0.7,
         "accuracy": 0.85, "asd": 2.0},
        {"sample_id": "best", "dice": 0.9, "iou": 0.82, "hd95": 2.0,
         "precision": 0.9, "recall": 0.9, "specificity": 0.97, "f1": 0.9,
         "accuracy": 0.94, "asd": 1.0},
    ]


def test_statistical_summary_and_representative_selection(tmp_path):
    rows = _rows()
    summary = summarize_metrics(rows, bootstrap=False)
    assert all(row["ci_method"] == "Student t interval" for row in summary)
    assert all(row["ci95_lower"] <= row["mean"] <= row["ci95_upper"] for row in summary)
    assert representative_ids(rows) == ["best", "median", "worst"]
    write_metric_tables(rows, summary, tmp_path)
    assert (tmp_path / "per_case_metrics.csv").is_file()
    assert (tmp_path / "summary_metrics.csv").is_file()
    assert (tmp_path / "summary_metrics.md").is_file()
    with (tmp_path / "per_case_metrics.csv").open(encoding="utf-8-sig") as handle:
        assert len(list(csv.DictReader(handle))) == 3


def test_sliding_window_gradcam_is_full_resolution_and_finite():
    model = UNet(in_channels=3, base_channels=4)
    image = torch.rand(3, 31, 43)
    probability, cam, layer = sliding_window_gradcam(
        model, image, (16, 16), overlap=0.25, smooth_sigma=0)
    assert probability.shape == cam.shape == (31, 43)
    assert torch.isfinite(probability).all() and torch.isfinite(cam).all()
    assert layer
