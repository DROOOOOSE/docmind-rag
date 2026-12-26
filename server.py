"""DocMind RAG V3 FastAPI 后端服务。

把已有的 RAGPipelineV1 / RAGPipelineV2 包装成网页接口，
支持文档列表、上传重建索引、以及 SSE 流式带引用问答。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Iterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

# 确保能导入 src/docmind 包
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from docmind.chunker import load_markdown_files
from docmind.config import Settings
from docmind.pipeline import RAGPipelineV1, RAGPipelineV2

app = FastAPI(title="DocMind RAG V3", version="0.3.0")

# 全局加载配置与 V1/V2 两套流水线（启动时准备好，避免每次请求重新创建）
settings = Settings.load()
pipeline_v1 = RAGPipelineV1(settings)
pipeline_v2 = RAGPipelineV2(settings)

# 如果本地还没有索引文件，启动时自动建一次
if not settings.index_path.exists():
    pipeline_v1.build_index()
if not settings.v2_index_path.exists():
    pipeline_v2.build_index()


class ChatRequest(BaseModel):
    """前端发来的提问数据格式。"""

    question: str
    mode: str = "v2"
    top_k: int = 3


def _get_pipeline(mode: str) -> RAGPipelineV1:
    return pipeline_v1 if mode == "v1" else pipeline_v2


def _sse_event(payload: dict) -> str:
    """把字典打包成标准 SSE 行格式：data: {...}\n\n"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.get("/")
def serve_home():
    """访问网站首页时，返回 web/index.html。"""
    index_file = PROJECT_ROOT / "web" / "index.html"
    if not index_file.exists():
        return {"message": "DocMind RAG V3 后端已启动！下一步我们创建 web/index.html"}
    return FileResponse(index_file)


@app.get("/api/docs")
def list_documents():
    """返回知识库里的文档列表与基础统计。"""
    docs = load_markdown_files(settings.docs_dir)
    v1_chunks = len(pipeline_v1._get_store().chunks)
    v2_chunks = len(pipeline_v2._get_store().chunks)
    return {
        "documents": [
            {"name": name, "size_chars": len(content)}
            for name, content in docs
        ],
        "stats": {
            "v1_chunks": v1_chunks,
            "v2_chunks": v2_chunks,
            "embedder": pipeline_v2.embedder.name,
            "llm": pipeline_v2.llm.name,
        },
    }


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """接收前端上传的 .md / .txt 文档并自动重建索引。"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")

    # 只取纯文件名，防止路径穿越安全隐患
    safe_name = Path(file.filename).name
    if Path(safe_name).suffix.lower() not in {".md", ".txt"}:
        raise HTTPException(status_code=400, detail="目前仅支持上传 .md 或 .txt 文件")

    content_bytes = await file.read()
    try:
        content_text = content_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=400, detail="请上传 UTF-8 编码的文本文件")

    save_path = settings.docs_dir / safe_name
    save_path.write_text(content_text, encoding="utf-8")

    # 上传后自动同步重建 V1 和 V2 索引
    v1_stats = pipeline_v1.build_index()
    v2_stats = pipeline_v2.build_index()
    return {
        "ok": True,
        "filename": safe_name,
        "v1_chunks": v1_stats.chunk_count,
        "v2_chunks": v2_stats.chunk_count,
    }


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    """SSE 流式问答接口：先推参考资料，再逐段推 AI 回答。"""
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="问题不能为空")

    mode = "v1" if req.mode == "v1" else "v2"
    pipeline = _get_pipeline(mode)

    def event_generator() -> Iterator[str]:
        try:
            results, retrieve_ms, token_stream = pipeline.answer_stream(
                question, top_k=max(1, min(req.top_k, 8))
            )

            # 第 1 条事件：先把命中的原文引用片段推给前端
            sources = [
                {
                    "id": idx,
                    "chunk_id": item.chunk.chunk_id,
                    "source": item.chunk.source,
                    "section_path": item.chunk.metadata.get("section_path", ""),
                    "score": round(item.score, 4),
                    "text": item.chunk.text,
                }
                for idx, item in enumerate(results, start=1)
            ]
            yield _sse_event(
                {
                    "type": "sources",
                    "mode": mode,
                    "retrieve_ms": round(retrieve_ms, 2),
                    "sources": sources,
                }
            )

            # 后续事件：大模型每吐出一段字，立刻推给浏览器
            t0 = time.perf_counter()
            first_token_ms = None
            for chunk in token_stream:
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t0) * 1000
                yield _sse_event({"type": "delta", "content": chunk})

            total_ms = (time.perf_counter() - t0) * 1000
            yield _sse_event(
                {
                    "type": "done",
                    "ttft_ms": round(first_token_ms or 0.0, 1),
                    "total_ms": round(total_ms, 1),
                }
            )
        except Exception as exc:
            yield _sse_event({"type": "error", "message": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # 防止 Nginx 代理缓冲 SSE 流
        },
    )