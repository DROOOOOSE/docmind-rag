"""DocMind RAG V1 主干流水线（Ingestion 建索引 + Retrieval & Generation 问答）。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

from .bm25 import BM25Index, rrf_fuse
from .chunker import FixedSizeChunker, load_markdown_files
from .config import Settings
from .embedder import BaseEmbedder, LocalHashEmbedder, OpenAICompatEmbedder
from .llm import BaseLLM, MockLLM, OpenAICompatLLM
from .markdown_chunker import MarkdownSectionChunker
from .models import SearchResult
from .reranker import BaseReranker, NoOpReranker, OpenAICompatReranker
from .vector_store import SimpleVectorStore

LOW_CONFIDENCE_REPLY = "根据当前知识库文档，未找到足够信息回答该问题。（已触发低置信度本地拒答，未消耗大模型 Token）"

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
                api_mode=settings.llm_api_mode,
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


class RAGPipelineV2(RAGPipelineV1):
    """V2 进阶检索流水线：
    1. Markdown 结构化分块（保护代码块/表格完整 + 章节路径注入）
    2. 向量检索 + BM25 关键词检索 + RRF 倒数排名融合
    3. 可选 Cross-Encoder Reranker 精排
    4. 低置信度拒答拦截（省延迟 + 省 Token 成本）
    """

    def __init__(
        self,
        settings: Settings,
        embedder: BaseEmbedder | None = None,
        llm: BaseLLM | None = None,
        reranker: BaseReranker | None = None,
    ) -> None:
        super().__init__(settings=settings, embedder=embedder, llm=llm)
        self.chunker = MarkdownSectionChunker(max_chunk_size=settings.v2_max_chunk_size)
        self.reranker = reranker or self._create_reranker(settings)
        self._bm25: BM25Index | None = None

    @staticmethod
    def _create_reranker(settings: Settings) -> BaseReranker:
        if settings.rerank_api_key:
            return OpenAICompatReranker(
                api_key=settings.rerank_api_key,
                base_url=settings.rerank_base_url,
                model=settings.rerank_model,
            )
        return NoOpReranker()

    def build_index(self) -> IndexStats:
        """离线入库（V2）：按 Markdown 结构切片 -> 向量化 -> 落盘 v2_index.json。"""
        start_time = time.perf_counter()
        docs = load_markdown_files(self.settings.docs_dir)
        all_chunks = []
        for source, content in docs:
            all_chunks.extend(self.chunker.split(source, content))

        vectors = self.embedder.embed_texts([c.text for c in all_chunks])
        store = SimpleVectorStore(embedder_name=self.embedder.name)
        store.add(all_chunks, vectors)
        store.save(self.settings.v2_index_path)
        self._store = store
        self._bm25 = BM25Index(all_chunks)

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        return IndexStats(
            doc_count=len(docs),
            chunk_count=len(all_chunks),
            embedder_name=self.embedder.name,
            elapsed_ms=elapsed_ms,
        )

    def _get_store(self) -> SimpleVectorStore:
        if self._store is None:
            self._store = SimpleVectorStore.load(self.settings.v2_index_path)
            if self._store.embedder_name and self._store.embedder_name != self.embedder.name:
                raise RuntimeError(
                    f"V2 索引向量模型 ({self._store.embedder_name}) 与当前配置 ({self.embedder.name}) 不一致，"
                    "请重新运行 `python cli.py index` 重建索引。"
                )
        if self._bm25 is None:
            self._bm25 = BM25Index(self._store.chunks)
        return self._store

    def retrieve_with_diagnostics(
        self, question: str, top_k: int | None = None
    ) -> tuple[list[SearchResult], float, float, float]:
        """执行混合检索，返回 (最终结果, 耗时ms, 最高向量分, 最高BM25分)。"""
        k = top_k or self.settings.top_k
        store = self._get_store()
        assert self._bm25 is not None

        start_time = time.perf_counter()
        recall_k = max(k * 3, 10)

        # 第 1 路：稠密向量检索
        query_vec = self.embedder.embed_query(question)
        vec_results = store.search(query_vec, top_k=recall_k)

        # 第 2 路：BM25 关键词检索
        bm25_results = self._bm25.search(question, top_k=recall_k)

        # 融合：RRF 倒数排名融合
        fused = rrf_fuse([vec_results, bm25_results], top_k=recall_k, k=60)

        # 精排：Reranker（未配 Key 时直接透传前 k 条）
        final_results = self.reranker.rerank(question, fused, top_k=k)

        elapsed_ms = (time.perf_counter() - start_time) * 1000
        max_vec_score = vec_results[0].score if vec_results else 0.0
        max_bm25_score = bm25_results[0].score if bm25_results else 0.0
        return final_results, elapsed_ms, max_vec_score, max_bm25_score

    def retrieve(self, question: str, top_k: int | None = None) -> tuple[list[SearchResult], float]:
        results, elapsed_ms, _, _ = self.retrieve_with_diagnostics(question, top_k=top_k)
        return results, elapsed_ms

    def answer_stream(
        self, question: str, top_k: int | None = None
    ) -> tuple[list[SearchResult], float, Iterator[str]]:
        """完整问答（含低置信度本地拒答拦截）。"""
        results, retrieve_ms, max_vec, max_bm25 = self.retrieve_with_diagnostics(question, top_k=top_k)

        # 低置信度门控：向量相似度极低且 BM25 几乎无有效匹配 -> 直接本地拒答，不浪费大模型调用！
        if max_vec < self.settings.min_vector_score and max_bm25 < self.settings.min_bm25_score:
            def _reject_stream() -> Iterator[str]:
                yield LOW_CONFIDENCE_REPLY

            return results, retrieve_ms, _reject_stream()

        user_prompt = build_user_prompt(question, results)
        token_stream = self.llm.stream_chat(SYSTEM_PROMPT, user_prompt)
        return results, retrieve_ms, token_stream
