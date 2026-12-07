"""DocMind RAG V1 命令行入口。

用法示例：
  python cli.py index                 # 扫描 data/docs/ 并构建本地向量索引
  python cli.py ask "Nginx为什么会缓冲SSE？"  # 单次问答
  python cli.py chat                  # 交互式多轮问答
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# 确保可以直接通过 `python cli.py` 导入 src/docmind
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from docmind.config import Settings
from docmind.pipeline import RAGPipelineV1, RAGPipelineV2


def cmd_index(pipeline: RAGPipelineV1, mode: str) -> None:
    stats = pipeline.build_index()
    save_path = pipeline.settings.v2_index_path if mode == "v2" else pipeline.settings.index_path
    print(f"[OK] {mode.upper()} 索引构建完成！")
    print(f"  - 文档数量: {stats.doc_count}")
    print(f"  - 切片数量: {stats.chunk_count}")
    print(f"  - 向量模型: {stats.embedder_name}")
    print(f"  - 构建耗时: {stats.elapsed_ms:.1f} ms")
    print(f"  - 保存位置: {save_path}")


def cmd_ask(pipeline: RAGPipelineV1, question: str, top_k: int | None, mode: str) -> None:
    results, retrieve_ms, stream = pipeline.answer_stream(question, top_k=top_k)
    extra = f" | Reranker: {pipeline.reranker.name}" if isinstance(pipeline, RAGPipelineV2) else ""
    print(
        f"\n[{mode.upper()} 检索完成] 耗时 {retrieve_ms:.1f} ms | 向量模型: {pipeline.embedder.name} | LLM: {pipeline.llm.name}{extra}"
    )
    print("-" * 60)
    for idx, item in enumerate(results, start=1):
        preview = item.chunk.text.replace("\n", " ")[:95]
        print(f"  [{idx}] ({item.score:.4f}) {item.chunk.chunk_id} -> {preview}...")
    print("-" * 60)
    print("\n[回答]")

    t0 = time.perf_counter()
    first_token_ms: float | None = None
    for chunk in stream:
        if first_token_ms is None:
            first_token_ms = (time.perf_counter() - t0) * 1000
        print(chunk, end="", flush=True)
    total_ms = (time.perf_counter() - t0) * 1000
    print(f"\n\n[指标] 首字延迟 TTFT: {first_token_ms or 0:.1f} ms | 生成总耗时: {total_ms:.1f} ms")


def cmd_chat(pipeline: RAGPipelineV1, top_k: int | None, mode: str) -> None:
    print(f"进入 DocMind RAG {mode.upper()} 交互问答模式（输入 exit 或 quit 退出）")
    while True:
        try:
            question = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            break
        cmd_ask(pipeline, question, top_k=top_k, mode=mode)


def cmd_models(settings: Settings) -> None:
    if not settings.llm_api_key:
        print("未配置 LLM_API_KEY，请先在 .env 中填入 API Key。")
        return
    url = f"{settings.llm_base_url}/models"
    req = urllib.request.Request(
        url=url,
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        print(f"查询模型列表失败 ({exc.code}): {detail}")
        return

    ids = sorted(item.get("id", "") for item in body.get("data", []) if item.get("id"))
    print(f"[OK] {settings.llm_base_url} 可用模型共 {len(ids)} 个：")
    for model_id in ids:
        print(f"  - {model_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DocMind RAG 命令行工具（支持 V1 / V2 对比）")
    parser.add_argument("--mode", choices=["v1", "v2"], default="v2", help="选择运行引擎版本（默认 v2）")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("index", help="读取 data/docs/ 并构建索引")
    subparsers.add_parser("models", help="查看当前 API Key 可用的模型名称列表")

    ask_parser = subparsers.add_parser("ask", help="单次提问")
    ask_parser.add_argument("question", type=str, help="要提问的问题")
    ask_parser.add_argument("--top-k", type=int, default=None, help="召回片段数")

    chat_parser = subparsers.add_parser("chat", help="交互式连续提问")
    chat_parser.add_argument("--top-k", type=int, default=None, help="召回片段数")

    args = parser.parse_args()
    settings = Settings.load()
    if args.command == "models":
        cmd_models(settings)
        return

    pipeline = RAGPipelineV2(settings) if args.mode == "v2" else RAGPipelineV1(settings)

    if args.command == "index":
        cmd_index(pipeline, mode=args.mode)
    elif args.command == "ask":
        cmd_ask(pipeline, args.question, args.top_k, mode=args.mode)
    elif args.command == "chat":
        cmd_chat(pipeline, args.top_k, mode=args.mode)


if __name__ == "__main__":
    main()
