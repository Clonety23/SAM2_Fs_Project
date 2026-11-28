from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from .retrieval import retrieve_top_k


@dataclass
class MemoryItem:
    sample_id: str
    image_feature: torch.Tensor
    mask_feature: torch.Tensor
    quality_score: float
    image_path: str | None = None
    mask_path: str | None = None


class MemoryBank:
    def __init__(self, items: list[MemoryItem] | None = None):
        self.items = items or []

    def __len__(self) -> int:
        return len(self.items)

    def add(self, item: MemoryItem) -> None:
        self.items.append(item)

    def save(self, directory: str | Path, metadata: dict | None = None) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        records = []
        for item in self.items:
            filename = f"{item.sample_id}.pt"
            torch.save({
                "sample_id": item.sample_id,
                "image_feature": item.image_feature.detach().cpu(),
                "mask_feature": item.mask_feature.detach().cpu(),
                "quality_score": float(item.quality_score),
                "image_path": item.image_path,
                "mask_path": item.mask_path,
            }, directory / filename)
            records.append({
                "sample_id": item.sample_id,
                "filename": filename,
                "quality_score": float(item.quality_score),
                "image_path": item.image_path,
                "mask_path": item.mask_path,
            })
        payload = {"num_items": len(records), "items": records}
        if metadata:
            payload.update(metadata)
        (directory / "bank_metadata.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> "MemoryBank":
        directory = Path(directory)
        metadata_path = directory / "bank_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Memory metadata not found: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        items = []
        for record in metadata.get("items", []):
            payload = torch.load(directory / record["filename"], map_location="cpu")
            items.append(MemoryItem(
                sample_id=payload["sample_id"],
                image_feature=payload["image_feature"].float(),
                mask_feature=payload["mask_feature"].float(),
                quality_score=float(payload["quality_score"]),
                image_path=payload.get("image_path"),
                mask_path=payload.get("mask_path"),
            ))
        return cls(items)

    def retrieve(self, query_feature: torch.Tensor, top_k: int,
                 similarity: str = "cosine") -> list[tuple[MemoryItem, float]]:
        if not self.items:
            return []
        candidates = torch.stack([item.image_feature for item in self.items])
        indices, scores = retrieve_top_k(query_feature, candidates, top_k, similarity)
        return [(self.items[int(index)], float(score))
                for index, score in zip(indices, scores)]
