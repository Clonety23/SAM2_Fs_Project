import torch
from torch import nn

from meibosam.inference import predict_sliding_window, predict_sliding_window_logits


class FirstChannel(nn.Module):
    def forward(self, x):
        return x[:, :1]


class CoordinateBiased(nn.Module):
    def forward(self, x):
        bias = torch.linspace(-2, 2, x.shape[-1], device=x.device).view(1, 1, 1, -1)
        return x[:, :1] + bias


def test_sliding_window_restores_original_shape_and_values():
    image = torch.randn(3, 37, 53)
    expected = torch.sigmoid(image[0])
    actual = predict_sliding_window(FirstChannel(), image, (16, 20), overlap=0.25, batch_size=3)
    assert actual.shape == (37, 53)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_window_larger_than_image_is_supported():
    image = torch.zeros(3, 8, 9)
    actual = predict_sliding_window(FirstChannel(), image, (16, 16))
    assert actual.shape == (8, 9)
    assert torch.allclose(actual, torch.full((8, 9), 0.5))


def test_sliding_window_never_calls_resize(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("resize/interpolate must not be called in sliding-window inference")
    monkeypatch.setattr(torch.nn.functional, "interpolate", forbidden)
    image = torch.randn(3, 31, 29)
    result = predict_sliding_window(FirstChannel(), image, (16, 16), overlap=0.5)
    assert result.shape == (31, 29)


def test_sliding_window_tta_preserves_shape_values_and_coverage():
    image = torch.randn(3, 37, 53)
    actual, coverage = predict_sliding_window(
        FirstChannel(), image, (16, 20), overlap=0.25, batch_size=3,
        tta_enabled=True, return_coverage=True)
    assert actual.shape == coverage.shape == (37, 53)
    assert torch.all(coverage > 0)
    assert torch.isfinite(actual).all()
    assert torch.allclose(actual, torch.sigmoid(image[0]), atol=1e-6)


def test_tta_averages_logits_before_sigmoid():
    image = torch.randn(3, 8, 10)
    logits = predict_sliding_window_logits(
        CoordinateBiased(), image, (8, 10), tta_enabled=True,
        tta_transforms=("none", "horizontal"))
    probability = predict_sliding_window(
        CoordinateBiased(), image, (8, 10), tta_enabled=True,
        tta_transforms=("none", "horizontal"))
    assert torch.allclose(probability, torch.sigmoid(logits), atol=1e-6)
    separately_sigmoided = torch.stack([
        torch.sigmoid(CoordinateBiased()(image[None]))[0, 0],
        torch.flip(torch.sigmoid(CoordinateBiased()(torch.flip(image[None], (-1,))))[0, 0], (-1,)),
    ]).mean(0)
    assert not torch.allclose(probability, separately_sigmoided)
