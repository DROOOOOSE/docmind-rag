"""V2 精排重排器（Reranker）抽象与实现。

支持两种模式：
1. NoOpReranker：未配置 RERANK_API_KEY 时直接透传 RRF 融合结果（保证离线也能完整运行）。
2. OpenAICompatReranker：对接兼容 `/v1/rerank` 的 Cross-Encoder 重排接口（如硅基流动 BAAI/bge-reranker-v2-m3）。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod

from .models import SearchResult


class BaseReranker(ABC):
    name: str = "base"

    @abstractmethod
    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        """对粗排候选集重新精排，返回最终 Top-K。"""


class NoOpReranker(BaseReranker):
    """未开启外部 Reranker 时的默认直通实现。"""

    def __init__(self) -> None:
        self.name = "noop-rrf-only"

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        return candidates[:top_k]


class OpenAICompatReranker(BaseReranker):
    """调用远程 Cross-Encoder 重排接口（如硅基流动 BAAI/bge-reranker-v2-m3）。"""

    def __init__(self, api_key: str, base_url: str, model: str, timeout: int = 30) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.name = f"reranker:{model}"

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not candidates:
            return []

        url = f"{self.base_url}/rerank"
        payload = json.dumps(
            {
                "model": self.model,
                "query": query,
                "documents": [item.chunk.text for item in candidates],
                "top_n": min(top_k, len(candidates)),
            }
        ).encode("utf-8")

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
            raise RuntimeError(f"Rerank 请求失败 ({exc.code}): {detail}") from exc

        reranked: list[SearchResult] = []
        for item in body.get("results", []):
            idx = item["index"]
            score = float(item.get("relevance_score", 0.0))
            reranked.append(SearchResult(chunk=candidates[idx].chunk, score=score))
        reranked.sort(key=lambda x: x.score, reverse=True)
        return reranked[:top_k]
