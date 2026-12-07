"""V1 朴素文档加载与固定长度滑窗切片器。

【学习重点】
V1 故意采用最朴素的“固定字符长度 + 重叠窗口（Overlap）”切片方式：
- 优点：实现简单、每块长度均匀。
- 缺陷（你在 V2 要亲手优化的面试亮点！）：
  1. 容易在句子、代码块或 Markdown 表格中间“硬切断”，破坏语义完整性；
  2. 丢失父级标题上下文（比如切出来的段落只写了“建议设置为 0”，却丢失了上面“Nginx 关闭缓冲”的标题）。
"""

from __future__ import annotations

from pathlib import Path

from .models import Chunk


def load_markdown_files(docs_dir: Path) -> list[tuple[str, str]]:
    """读取目录下所有 .md / .txt 文件，返回 (文件名, 全文内容) 列表。"""
    if not docs_dir.exists():
        raise FileNotFoundError(f"文档目录不存在: {docs_dir}")

    documents: list[tuple[str, str]] = []
    for path in sorted(docs_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
            content = path.read_text(encoding="utf-8").strip()
            if content:
                documents.append((path.name, content))
    return documents


class FixedSizeChunker:
    """固定长度滑动窗口切片器（V1 Baseline）。"""

    def __init__(self, chunk_size: int = 400, chunk_overlap: int = 80) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap 必须满足 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, source: str, text: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        step = self.chunk_size - self.chunk_overlap
        total_len = len(text)
        index = 0

        for start in range(0, total_len, step):
            end = min(start + self.chunk_size, total_len)
            segment = text[start:end].strip()
            if segment:
                chunks.append(
                    Chunk(
                        chunk_id=f"{source}::chunk_{index:03d}",
                        source=source,
                        text=segment,
                        start_char=start,
                        end_char=end,
                        metadata={"chunk_index": index, "strategy": "fixed_window_v1"},
                    )
                )
                index += 1
            if end >= total_len:
                break

        return chunks
