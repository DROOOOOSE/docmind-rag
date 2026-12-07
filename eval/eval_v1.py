"""V1 Baseline 检索自动化评测脚本。

运行方式：
  python eval/eval_v1.py

输出指标：
  - Recall@3 / Recall@5（命中标准来源且包含核心答案关键词的比例）
  - MRR@5（平均倒数排名，越接近 1.0 说明正确答案排得越靠前）
  - Avg Latency（平均检索耗时）

【如何使用这份评测数据写简历？】
1. 现在跑一次，把 V1 Baseline 的 Recall@3、MRR@5 记录到 ROADMAP.md；
2. 到 V2 实现了“Markdown 语义分块 + BM25 混合检索 + RRF + Rerank”后，再跑同一份评测集（并扩充到 50~80 题）；
3. 两次对比的真实提升百分比，就是你简历上最硬核、最不怕面试官深挖的量化数据！
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from docmind.config import Settings
from docmind.pipeline import RAGPipelineV1


def is_hit(chunk_source: str, chunk_text: str, expected_source: str, expected_keywords: list[str]) -> bool:
    if chunk_source != expected_source:
        return False
    lower_text = chunk_text.lower()
    # 至少命中全部关键锚点中的一半以上（确保不是只命中同一文档的无关段落）
    matched = sum(1 for kw in expected_keywords if kw.lower() in lower_text)
    return matched >= max(1, (len(expected_keywords) + 1) // 2)


def main() -> None:
    settings = Settings.load()
    pipeline = RAGPipelineV1(settings)

    # 确保索引存在且与当前 embedder 一致
    stats = pipeline.build_index()
    print(f"[评测准备] 文档={stats.doc_count}, 切片={stats.chunk_count}, Embedder={stats.embedder_name}\n")

    qa_path = PROJECT_ROOT / "eval" / "golden_qa.json"
    dataset = json.loads(qa_path.read_text(encoding="utf-8"))

    hits_at_3 = 0
    hits_at_5 = 0
    rr_sum = 0.0
    total_latency_ms = 0.0
    failed_cases: list[dict] = []

    for item in dataset:
        results, latency_ms = pipeline.retrieve(item["question"], top_k=5)
        total_latency_ms += latency_ms

        first_hit_rank: int | None = None
        for rank, res in enumerate(results, start=1):
            if is_hit(res.chunk.source, res.chunk.text, item["expected_source"], item["expected_keywords"]):
                first_hit_rank = rank
                break

        if first_hit_rank is not None:
            if first_hit_rank <= 3:
                hits_at_3 += 1
            if first_hit_rank <= 5:
                hits_at_5 += 1
            rr_sum += 1.0 / first_hit_rank
            status = f"HIT@{first_hit_rank}"
        else:
            status = "MISS"
            failed_cases.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "top1": results[0].chunk.chunk_id if results else "NONE",
                }
            )

        print(f"  [{item['id']}] {status:6s} | {latency_ms:5.1f} ms | {item['question']}")

    total = len(dataset)
    recall_3 = hits_at_3 / total
    recall_5 = hits_at_5 / total
    mrr_5 = rr_sum / total
    avg_latency = total_latency_ms / total

    print("\n" + "=" * 60)
    print(f"DocMind RAG V1 Baseline 评测汇总（样本数: {total}）")
    print("=" * 60)
    print(f"  Recall@3    : {recall_3:.1%} ({hits_at_3}/{total})")
    print(f"  Recall@5    : {recall_5:.1%} ({hits_at_5}/{total})")
    print(f"  MRR@5       : {mrr_5:.4f}")
    print(f"  Avg Latency : {avg_latency:.2f} ms")
    if failed_cases:
        print("\n  未命中案例（Bad Cases - V2 重点分析对象）:")
        for fc in failed_cases:
            print(f"    - {fc['id']}: {fc['question']} (Top1 误召回: {fc['top1']})")
    print("=" * 60)


if __name__ == "__main__":
    main()
