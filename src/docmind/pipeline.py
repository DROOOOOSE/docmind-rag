"""DocMind RAG V1 主干流水线（Ingestion 建索引 + Retrieval & Generation 问答）。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

from .chunker import FixedSizeChunker, load_markdown_files
from .config import Settings
from .embedder import BaseEmbedder, LocalHashEmbedder, OpenAICompatEmbedder
from .llm import BaseLLM, MockLLM, OpenAICompatLLM
from .models import SearchResult
from .vector_store import SimpleVectorStore

SYSTEM_PROMPT = """你是 DocMind 企业技术知识库助手。请严格遵循以下规则回答用户问题：
1. 只能依据【参考资料】中的事实作答，禁止编造资料中未提及的参数、数据或结论。
2. 回答中的每个关键结论后面，必须标注对应的引用编号，例如 [1] 或 [1][2]。
3. 如果【参考资料】中没有足够信息回答该问题，请直接回答：“根据当前知识库文档，未找到足够信息回答该问题。”
4. 回答保持结构清晰、简洁准确。"""


def build_user_prompt(question: str, results: list[SearchResult]) -> str:
    """将检索到的 Top-K 片段组装为带编号的参考资料 Prompt。"""
    context_blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        header = f"[{idx}] 来源: {item.chunk.source} | 片段ID: {item.chunk.chunk_id} | 相似度: {item.score:.4f}"
        context_blocks.append(f"{header}\n{item.chunk.text}")

    joined_context = "\n\n---\n\n".join(context_blocks)
    return f"【参考资料】\n{joined_context}\n\n【用户问题】\n{question}"


@dataclass
class IndexStats:
    doc_count: int
    chunk_count: int
    embedder_name: str
    elapsed_ms: float


class RAGPipelineV1:
    """V1 最小 RAG 闭环：切片 -> 向量化 -> 余弦检索 -> 带引用约束流式生成。"""

    def __init__(
        self,
        settings: Settings,
        embedder: BaseEmbedder | None = None,
        llm: BaseLLM | None = None,
    ) -> None:
        self.settings = settings
        self.chunker = FixedSizeChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.embedder = embedder or self._create_embedder(settings)
        self.llm = llm or self._create_llm(settings)
        self._store: SimpleVectorStore | None = None

    @staticmethod
    def _create_embedder(settings: Settings) -> BaseEmbedder:
        if settings.embedding_api_key:
            return OpenAICompatEmbedder(
                api_key=settings.embedding_api_key,
                base_url=settings.embedding_base_url,
                model=settings.embedding_model,
            )
        return LocalHashEmbedder()

    @staticmethod
    def _create_llm(settings: Settings) -> BaseLLM:
        if settings.llm_api_key:
            return OpenAICompatLLM(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                model=settings.llm_model,
            )
        return MockLLM()

    def build_index(self) -> IndexStats:
        """离线入库：加载文档 -> 切片 -> 向量化 -> 持久化到本地 JSON。"""
        start_time = time.perf_counter()
        docs = load_markdown_files(self.settings.docs_dir)
        all_chunks = []
        for source, content in docs:
            all_chunks.extend(self.chunker.split(source, content))

        vectors = self.embedder.embed_texts([c.text for c in all_chunks])
        store = SimpleVectorStore(embedder_name=self.embedder.name)
        store.add(all_chunks, vectors)
        store.save(self.settings.index_path)
        self._store = store

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return IndexStats(
            doc_count=len(docs),
            chunk_count=len(all_chunks),
            embedder_name=self.embedder.name,
            elapsed_ms=elapsed_ms,
        )

    def _get_store(self) -> SimpleVectorStore:
        if self._store is None:
            self._store = SimpleVectorStore.load(self.settings.index_path)
            if self._store.embedder_name and self._store.embedder_name != self.embedder.name:
                raise RuntimeError(
                    f"索引使用的向量模型 ({self._store.embedder_name}) 与当前配置 ({self.embedder.name}) 不一致，"
                    "请重新运行 `python cli.py index` 重建索引。"
                )
        return self._store

    def retrieve(self, question: str, top_k: int | None = None) -> tuple[list[SearchResult], float]:
        """执行检索，返回 (命中结果列表, 检索耗时ms)。"""
        k = top_k or self.settings.top_k
        store = self._get_store()
        start_time = time.perf_counter()
        query_vec = self.embedder.embed_query(question)
        results = store.search(query_vec, top_k=k)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return results, elapsed_ms

    def answer_stream(
        self, question: str, top_k: int | None = None
    ) -> tuple[list[SearchResult], float, Iterator[str]]:
        """完整问答：先检索，再返回流式回答迭代器。"""
        results, retrieve_ms = self.retrieve(question, top_k=top_k)
        user_prompt = build_user_prompt(question, results)
        token_stream = self.llm.stream_chat(SYSTEM_PROMPT, user_prompt)
        return results, retrieve_ms, token_stream
