"""MRR y NDCG@k. Mismas que usa SearchMO."""
from __future__ import annotations

import math


def mrr(ranking: list[int], ideal: int) -> float:
    for i, pid in enumerate(ranking, start=1):
        if pid == ideal:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranking: list[int], ideal: int, k: int = 10) -> float:
    dcg = 0.0
    for i, pid in enumerate(ranking[:k], start=1):
        rel = 1.0 if pid == ideal else 0.0
        dcg += (2 ** rel - 1) / math.log2(i + 1)
    idcg = (2 ** 1 - 1) / math.log2(1 + 1)
    return dcg / idcg if idcg > 0 else 0.0
