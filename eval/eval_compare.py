"""V1 vs V2 同场量化对比评测脚本（可直接把输出结果整理进简历与 README）。

运行方式：
  python eval/eval_compare.py

对比维度：
  1. 切片完整率（代码块被拦腰切断的切片占比 -> V1 痛点 vs V2 零切断）
  2. Recall@1 / Recall@3 / Recall@5（检索命中率）
  3. MRR@5（平均倒数排名，衡量正确答案排得有多靠前）
  4. Avg Latency（平均单次检索耗时）
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from docmind.config import Settings
from docmind.pipeline import RAGPipelineV1, RAGPipelineV2


def is_hit(chunk_source: str, chunk_text: str, expected_source: str, expected_keywords: list[str]) -> bool:
    if chunk_source != expected_source:
        return False
    lower_text = chunk_text.lower()
    matched = sum(1 for kw in expected_keywords if kw.lower() in lower_text)
    return matched >= max(1, (len(expected_keywords) + 1) // 2)


def count_broken_code_fences(chunks) -> int:
    """统计有多少个切片出现奇数个 ``` 标记（说明代码块被硬切断了）。"""
    broken = 0
    for c in chunks:
        if c.text.count("```") % 2 != 0:
            broken += 1
    return broken


def evaluate_pipeline(name: str, pipeline: RAGPipelineV1, dataset: list[dict]) -> dict:
    stats = pipeline.build_index()
    store = pipeline._get_store()
    broken_chunks = count_broken_code_fences(store.chunks)

    hits_1 = 0
    hits_3 = 0
    hits_5 = 0
    rr_sum = 0.0
    total_ms = 0.0
    per_question: dict[str, str] = {}

    for item in dataset:
        results, latency_ms = pipeline.retrieve(item["question"], top_k=5)
        total_ms += latency_ms

        first_rank: int | None = None
        for rank, res in enumerate(results, start=1):
            if is_hit(res.chunk.source, res.chunk.text, item["expected_source"], item["expected_keywords"]):
                first_rank = rank
                break

        if first_rank is not None:
            if first_rank == 1:
                hits_1 += 1
            if first_rank <= 3:
                hits_3 += 1
            if first_rank <= 5:
                hits_5 += 1
            rr_sum += 1.0 / first_rank
            per_question[item["id"]] = f"HIT@{first_rank}"
        else:
            per_question[item["id"]] = "MISS"

    n = len(dataset)
    return {
        "name": name,
        "chunk_count": stats.chunk_count,
        "broken_code_chunks": broken_chunks,
        "recall_1": hits_1 / n,
        "recall_3": hits_3 / n,
        "recall_5": hits_5 / n,
        "mrr_5": rr_sum / n,
        "avg_ms": total_ms / n,
        "per_question": per_question,
    }


def main() -> None:
    settings = Settings.load()
    qa_path = PROJECT_ROOT / "eval" / "golden_qa.json"
    dataset = json.loads(qa_path.read_text(encoding="utf-8"))

    v1 = evaluate_pipeline("V1 (固定滑窗 + 单路向量)", RAGPipelineV1(settings), dataset)
    v2 = evaluate_pipeline("V2 (结构分块 + 向量+BM25+RRF)", RAGPipelineV2(settings), dataset)

    print("\n" + "=" * 72)
    print(f"DocMind RAG：V1 vs V2 同场对比评测（测试题数: {len(dataset)}）")
    print("=" * 72)
    print(f"{'指标':<22} | {'V1 Baseline':>16} | {'V2 Hybrid':>16} | {'变化':>10}")
    print("-" * 72)
    print(f"{'总切片数':<22} | {v1['chunk_count']:>16d} | {v2['chunk_count']:>16d} | {v2['chunk_count'] - v1['chunk_count']:>+10d}")
    print(f"{'代码块被切断切片数':<18} | {v1['broken_code_chunks']:>16d} | {v2['broken_code_chunks']:>16d} | {v2['broken_code_chunks'] - v1['broken_code_chunks']:>+10d}")
    print(f"{'Recall@1':<22} | {v1['recall_1']:>15.1%} | {v2['recall_1']:>15.1%} | {(v2['recall_1'] - v1['recall_1']):>+9.1%}")
    print(f"{'Recall@3':<22} | {v1['recall_3']:>15.1%} | {v2['recall_3']:>15.1%} | {(v2['recall_3'] - v1['recall_3']):>+9.1%}")
    print(f"{'Recall@5':<22} | {v1['recall_5']:>15.1%} | {v2['recall_5']:>15.1%} | {(v2['recall_5'] - v1['recall_5']):>+9.1%}")
    print(f"{'MRR@5':<22} | {v1['mrr_5']:>16.4f} | {v2['mrr_5']:>16.4f} | {(v2['mrr_5'] - v1['mrr_5']):>+10.4f}")
    print(f"{'Avg Retrieve Latency':<22} | {v1['avg_ms']:>13.2f} ms | {v2['avg_ms']:>13.2f} ms | {(v2['avg_ms'] - v1['avg_ms']):>+7.2f} ms")
    print("=" * 72)

    # 打印有差异的题目明细，方便面试分析 Case Study
    diffs = []
    for item in dataset:
        qid = item["id"]
        r1 = v1["per_question"][qid]
        r2 = v2["per_question"][qid]
        if r1 != r2:
            diffs.append((qid, r1, r2, item["question"]))

    if diffs:
        print("\n[题目级排名变化明细]")
        for qid, r1, r2, q in diffs:
            print(f"  - {qid}: {r1:6s} -> {r2:6s} | {q}")
    else:
        print("\n[提示] 当前样本下两版逐题排名一致；尝试接入真实语义向量或扩充评测集以观察更大差异。")


if __name__ == "__main__":
    main()
