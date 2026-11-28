import torch

from meibosam.memory.bank import MemoryBank, MemoryItem
from meibosam.memory.quality import dice_score
from meibosam.memory.reverse_validation import (
    image_feature, mask_feature, memory_guided_prediction,
    reverse_validate_pseudo,
)
from meibosam.memory.retrieval import retrieve_top_k


def test_memory_disabled_is_identity():
    prediction = torch.rand(8, 9)
    assert torch.equal(memory_guided_prediction(prediction, torch.rand(3, 8, 9), []), prediction)


def test_memory_bank_construction_and_reload(tmp_path):
    bank = MemoryBank([MemoryItem("sample001", torch.ones(6), torch.ones(32, 32), 0.9)])
    bank.save(tmp_path)
    loaded = MemoryBank.load(tmp_path)
    assert len(loaded) == 1
    assert loaded.items[0].sample_id == "sample001"
    assert loaded.items[0].quality_score == 0.9


def test_reverse_validation_returns_quality_score():
    image = torch.rand(3, 16, 16)
    target = torch.zeros(16, 16); target[4:12, 4:12] = 1
    result = reverse_validate_pseudo(
        "support", image, target,
        [(image, target)],
        lambda query: target.clone(),
        quality_threshold=0.85,
    )
    assert result.reverse_dice > 0.99
    assert result.accepted
    assert dice_score(target, target) > 0.99


def test_cosine_retrieval_selects_nearest_item():
    indices, scores = retrieve_top_k(torch.tensor([1.0, 0.0]),
                                     torch.tensor([[1.0, 0.0], [0.0, 1.0]]), 1)
    assert indices.tolist() == [0]
    assert scores[0].item() > 0.99
    assert image_feature(torch.rand(3, 8, 8)).shape == (6,)
    assert mask_feature(torch.ones(8, 8)).shape == (32, 32)
