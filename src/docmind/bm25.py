"""V2 纯手写 BM25 关键词检索引擎 + RRF 倒数排名融合算法（零第三方依赖）。

【面试核心考点】
1. 为什么有了向量检索还要加 BM25？
   - 向量检索（Dense）懂语义，但对精确英文配置项（如 `X-Accel-Buffering`、`allkeys-lru`）、报错码、数字敏感度弱；
   - BM25（Sparse）看词频（TF）和逆文档频率（IDF），越稀有的专有名词权重越高，刚好互补！
2. 为什么不能把“向量分 + BM25 分”直接相加，而要用 RRF？
   - 向量相似度范围在 [-1, 1]，BM25 分值是无界正数（可能是 15.8），量纲完全不同；
   - RRF（Reciprocal Rank Fusion）只看各路排第几名：score(d) = sum( 1 / (k + rank_i(d)) )，k 默认取 60。
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .models import Chunk, SearchResult

# 过滤极高频无意义虚词，提升 BM25 精准度
STOPWORDS = {
    "的", "了", "在", "是", "和", "与", "或", "中", "对", "为", "以", "上", "下",
    "有", "不", "就", "都", "而", "及", "把", "被", "将", "让", "什么", "怎么",
    "为什么", "如何", "哪个", "哪些", "请问", "一下", "一个", "这个", "那个",
}


def tokenize_for_bm25(text: str) -> list[str]:
    """中英混合分词：英文/参数标识符 + 中文双字词（外加非停用单字）。"""
    lowered = text.lower()
    en_tokens = re.findall(r"[a-z0-9_.\-]+", lowered)
    zh_chars = re.findall(r"[\u4e00-\u9fff]", lowered)
    zh_bigrams = [
        zh_chars[i] + zh_chars[i + 1]
        for i in range(len(zh_chars) - 1)
        if (zh_chars[i] + zh_chars[i + 1]) not in STOPWORDS
    ]
    zh_unigrams = [ch for ch in zh_chars if ch not in STOPWORDS]
    return en_tokens + zh_bigrams + zh_unigrams


class BM25Index:
    """标准 Okapi BM25 稀疏检索实现。

    超参数含义（面试常问）：
    - k1 (默认 1.5)：控制词频饱和度——某个词在同一段出现 10 次并不比出现 3 次重要 3 倍。
    - b  (默认 0.75)：控制文档长度惩罚——避免超长段落靠字多白嫖高分。
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n_docs = len(chunks)

        self.doc_term_freqs: list[Counter[str]] = []
        self.doc_lengths: list[int] = []
        doc_freq: Counter[str] = Counter()

        for chunk in chunks:
            tokens = tokenize_for_bm25(chunk.text)
            tf = Counter(tokens)
            self.doc_term_freqs.append(tf)
            self.doc_lengths.append(len(tokens))
            for term in tf.keys():
                doc_freq[term] += 1

        self.avg_doc_len = (sum(self.doc_lengths) / self.n_docs) if self.n_docs > 0 else 1.0

        # 预先算好每个词的 IDF（逆文档频率）：出现文档越少的词，IDF 越高、越稀缺
        self.idf: dict[str, float] = {}
        for term, df in doc_freq.items():
            self.idf[term] = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 10) -> list[SearchResult]:
        if self.n_docs == 0:
            return []

        query_terms = tokenize_for_bm25(query)
        scored: list[SearchResult] = []

        for idx, chunk in enumerate(self.chunks):
            tf_map = self.doc_term_freqs[idx]
            doc_len = self.doc_lengths[idx]
            score = 0.0

            for term in query_terms:
                if term not in tf_map:
                    continue
                tf = tf_map[term]
                idf = self.idf.get(term, 0.0)
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                score += idf * (numerator / denominator)

            if score > 0.0:
                scored.append(SearchResult(chunk=chunk, score=score))

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def rrf_fuse(
    result_lists: list[list[SearchResult]],
    top_k: int = 5,
    k: int = 60,
) -> list[SearchResult]:
    """倒数排名融合（Reciprocal Rank Fusion）。

    把多路检索结果（例如：[向量检索Top-10, BM25检索Top-10]）按排名融合为统一排序。
    """
    scores_by_id: dict[str, float] = {}
    chunks_by_id: dict[str, Chunk] = {}

    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            cid = item.chunk.chunk_id
            chunks_by_id[cid] = item.chunk
            scores_by_id[cid] = scores_by_id.get(cid, 0.0) + 1.0 / (k + rank)

    fused = [
        SearchResult(chunk=chunks_by_id[cid], score=score)
        for cid, score in scores_by_id.items()
    ]
    fused.sort(key=lambda item: item.score, reverse=True)
    return fused[:top_k]
