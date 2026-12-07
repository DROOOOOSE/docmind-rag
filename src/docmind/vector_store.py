"""手写轻量级向量存储与余弦相似度检索（V1 Baseline）。

【面试高频考点】
1. 余弦相似度公式：cos(A, B) = (A · B) / (||A|| * ||B||)
2. 暴力遍历的时间复杂度是 O(N * D)，文档上百万条时为什么需要向量数据库（Qdrant / Milvus）的 HNSW / IVF 近似最近邻索引？
   -> V1 用纯 Python 手写暴力检索理解原理，V3 再平滑切换到 Qdrant！
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .models import Chunk, SearchResult


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """计算两个向量的余弦相似度，范围 [-1.0, 1.0]。"""
    if len(vec_a) != len(vec_b) or not vec_a:
        raise ValueError(f"向量维度不匹配: {len(vec_a)} vs {len(vec_b)}")

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class SimpleVectorStore:
    """支持本地 JSON 持久化的简易向量库。"""

    def __init__(self, embedder_name: str = "") -> None:
        self.embedder_name = embedder_name
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量不一致")
        self.chunks.extend(chunks)
        self.vectors.extend(vectors)

    def search(self, query_vector: list[float], top_k: int = 3) -> list[SearchResult]:
        scored: list[SearchResult] = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = cosine_similarity(query_vector, vec)
            scored.append(SearchResult(chunk=chunk, score=score))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "embedder_name": self.embedder_name,
            "count": len(self.chunks),
            "items": [
                {"chunk": chunk.to_dict(), "vector": vec}
                for chunk, vec in zip(self.chunks, self.vectors)
            ],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SimpleVectorStore":
        if not path.exists():
            raise FileNotFoundError(f"索引文件不存在: {path}，请先运行 `python cli.py index`")
        raw = json.loads(path.read_text(encoding="utf-8"))
        store = cls(embedder_name=raw.get("embedder_name", ""))
        for item in raw.get("items", []):
            store.chunks.append(Chunk.from_dict(item["chunk"]))
            store.vectors.append(item["vector"])
        return store
