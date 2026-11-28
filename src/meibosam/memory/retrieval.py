from __future__ import annotations

import torch


def cosine_similarity(query: torch.Tensor, candidates: torch.Tensor,
                      eps: float = 1e-8) -> torch.Tensor:
    query = query.float().flatten()
    candidates = candidates.float().reshape(candidates.shape[0], -1)
    query = query / query.norm().clamp_min(eps)
    candidates = candidates / candidates.norm(dim=1, keepdim=True).clamp_min(eps)
    return candidates @ query


def retrieve_top_k(query: torch.Tensor, candidates: torch.Tensor, top_k: int,
                   similarity: str = "cosine") -> tuple[torch.Tensor, torch.Tensor]:
    if similarity != "cosine":
        raise ValueError("Only cosine retrieval is currently implemented")
    if candidates.ndim != 2 or candidates.shape[0] == 0:
        raise ValueError("candidates must be a non-empty [N,D] tensor")
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    scores = cosine_similarity(query, candidates)
    values, indices = torch.topk(scores, min(top_k, len(scores)))
    return indices, values
