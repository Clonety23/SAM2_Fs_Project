import torch

from meibosam.losses import deep_supervision_loss
from meibosam.models import MedicalMultiScaleDecoder
from meibosam.transforms import reflect_pad_to


def test_medical_decoder_returns_four_full_size_supervision_heads():
    decoder = MedicalMultiScaleDecoder(decoder_channels=8)
    features = [torch.randn(2, 4, 16, 16), torch.randn(2, 6, 8, 8),
                torch.randn(2, 10, 4, 4)]
    output = decoder(features, (32, 32))
    assert output["logits"].shape == (2, 1, 32, 32)
    assert len(output["deep_supervision"]) == 4
    assert all(value.shape == (2, 1, 32, 32) for value in output["deep_supervision"])
    target = torch.zeros(2, 1, 32, 32)
    loss = deep_supervision_loss(output, target, True, (0.1, 0.2, 0.3, 0.4))
    loss.backward()
    assert all(head.weight.grad is not None for head in decoder.heads)
    assert [layer.in_channels for layer in decoder.projections] == [4, 6, 10]
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=1e-4)
    assert sum(len(group["params"]) for group in optimizer.param_groups) > 0


def test_reflect_padding_does_not_replicate_border_values():
    image = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    padded = reflect_pad_to(image, 4, 4)
    assert padded.shape == (1, 4, 4)
    assert torch.equal(padded[0], torch.tensor([
        [1.0, 2.0, 1.0, 2.0], [3.0, 4.0, 3.0, 4.0],
        [1.0, 2.0, 1.0, 2.0], [3.0, 4.0, 3.0, 4.0],
    ]))
