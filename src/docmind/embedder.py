"""文本向量化（Embedding）抽象与双实现。

提供两种模式：
1. OpenAICompatEmbedder：调用真实语义向量接口（如 BGE-M3 / text-embedding-v3 / text-embedding-3-small）。
2. LocalHashEmbedder：零依赖本地特征哈希向量，用于没有 API Key 时离线跑通全链路与单元测试。
   注意：特征哈希只看字面 n-gram 重合，不具备真正的跨词语义理解能力（如“雪崩”与“大量 key 同时过期”）。
   这也是为什么你在 V2 要对比：纯词面匹配 vs 语义向量 vs 混合检索！
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod


class BaseEmbedder(ABC):
    name: str = "base"

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量将文本转为定长浮点向量。"""

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class LocalHashEmbedder(BaseEmbedder):
    """基于字符 bi-gram 与英文词元的本地哈希向量器（零外部依赖）。"""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"local-hash-{dim}d"

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        normalized = text.lower()
        # 提取英文/数字标识符（如 fast_api, x-accel-buffering, rrf, bm25）
        en_tokens = re.findall(r"[a-z0-9_.\-]+", normalized)
        # 提取中文字符并构造单字 + 双字 bi-gram
        zh_chars = re.findall(r"[\u4e00-\u9fff]", normalized)
        zh_bigrams = [zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1)]
        return en_tokens + zh_chars + zh_bigrams

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = self._tokenize(text)
        if not tokens:
            return vec

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            # 英文术语和中文双字词给更高权重
            weight = 1.5 if len(token) >= 2 else 0.7
            vec[bucket] += sign * weight

        # L2 归一化，归一化后的点积等价于余弦相似度
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class OpenAICompatEmbedder(BaseEmbedder):
    """兼容 OpenAI /v1/embeddings 协议的远程向量化实现。"""

    def __init__(self, api_key: str, base_url: str, model: str, timeout: int = 30) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.name = f"openai-compat:{model}"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/embeddings"
        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        req = urllib.request.Request(
            url=url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Embedding 请求失败 ({exc.code}): {detail}") from exc

        # 按 index 排序确保与输入顺序一致
        items = sorted(body["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in items]
