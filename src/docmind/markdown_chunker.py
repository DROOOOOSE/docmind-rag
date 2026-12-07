"""V2 Markdown 结构化分块器（解决 V1 固定滑窗硬切断代码/表格与丢失标题的问题）。

【为什么面试官爱问这个模块？】
V1 的 FixedSizeChunker 按固定 400 字硬切，刚才实测时把 `workers` 切成了 `kers`，
还把 Nginx 配置代码块拦腰截断，导致大模型漏答了 `proxy_read_timeout 300s`。

V2 的改进思路（极简且好懂）：
1. 按 `#` / `##` / `###` 标题把文章拆成一个个自然章节，记录完整标题路径（如：大标题 > 小标题）；
2. 在章节内部，把“完整代码块（```...```）”和“完整表格”当成不可拆分的原子块；
3. 如果某章节超过 max_chunk_size，只在段落/原子块之间切分，绝不在单词或代码块中间下刀；
4. 给每个切出来的子块头部自动补上【章节路径】，让检索和大模型永远知道这段话属于哪个主题！
"""

from __future__ import annotations

import re
from pathlib import Path

from .models import Chunk

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _split_into_atomic_blocks(section_body: str) -> list[str]:
    """把章节正文拆成“原子块”列表：普通段落、完整代码块、完整表格。"""
    lines = section_body.splitlines()
    blocks: list[str] = []
    buf: list[str] = []
    in_code_fence = False

    def flush() -> None:
        text = "\n".join(buf).strip()
        if text:
            blocks.append(text)
        buf.clear()

    for line in lines:
        stripped = line.strip()

        # 进入或离开 ``` 代码块：代码块内部无论有没有空行，都必须保持完整！
        if stripped.startswith("```"):
            if not in_code_fence:
                flush()
                in_code_fence = True
                buf.append(line)
            else:
                buf.append(line)
                flush()
                in_code_fence = False
            continue

        if in_code_fence:
            buf.append(line)
            continue

        # 空行作为普通段落分隔符
        if not stripped:
            flush()
        else:
            buf.append(line)

    flush()
    return blocks


class MarkdownSectionChunker:
    """按 Markdown 标题层级与原子块（代码块/表格/段落）切分的 V2 分块器。"""

    def __init__(self, max_chunk_size: int = 550) -> None:
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size 必须大于 0")
        self.max_chunk_size = max_chunk_size

    def split(self, source: str, text: str) -> list[Chunk]:
        # 第一步：按标题拆分为 (标题路径, 正文内容) 章节列表
        sections: list[tuple[list[str], str]] = []
        heading_stack: list[tuple[int, str]] = []
        current_lines: list[str] = []

        def save_section() -> None:
            body = "\n".join(current_lines).strip()
            if body:
                path_titles = [title for _, title in heading_stack]
                sections.append((path_titles, body))
            current_lines.clear()

        for line in text.splitlines():
            match = HEADING_RE.match(line)
            if match:
                save_section()
                level = len(match.group(1))
                title = match.group(2).strip()
                # 弹出同级或更低级的旧标题，维护正确的面包屑层级栈
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
            else:
                current_lines.append(line)
        save_section()

        # 如果文档没有任何 Markdown 标题，就把全文当作一个章节处理
        if not sections and text.strip():
            sections.append(([Path(source).stem], text.strip()))

        # 第二步：章节内按原子块贪心合并，不超出 max_chunk_size，且绝不拆碎代码块/表格
        chunks: list[Chunk] = []
        chunk_index = 0

        for path_titles, body in sections:
            section_path = " > ".join(path_titles) if path_titles else source
            header_prefix = f"【来源: {source} | 章节: {section_path}】\n"
            blocks = _split_into_atomic_blocks(body)

            current_blocks: list[str] = []
            current_len = len(header_prefix)

            def emit_chunk() -> None:
                nonlocal chunk_index
                if not current_blocks:
                    return
                body_text = "\n\n".join(current_blocks)
                full_text = f"{header_prefix}{body_text}"
                # 计算在原文中的大致起始偏移（用于前端高亮溯源）
                anchor = current_blocks[0][:40]
                start_pos = max(0, text.find(anchor))
                end_pos = min(len(text), start_pos + len(body_text))
                chunks.append(
                    Chunk(
                        chunk_id=f"{source}::v2_chunk_{chunk_index:03d}",
                        source=source,
                        text=full_text,
                        start_char=start_pos,
                        end_char=end_pos,
                        metadata={
                            "chunk_index": chunk_index,
                            "section_path": section_path,
                            "strategy": "markdown_structure_v2",
                        },
                    )
                )
                chunk_index += 1
                current_blocks.clear()

            for block in blocks:
                projected = current_len + len(block) + (2 if current_blocks else 0)
                if current_blocks and projected > self.max_chunk_size:
                    emit_chunk()
                    current_len = len(header_prefix)
                current_blocks.append(block)
                current_len += len(block) + 2

            emit_chunk()

        return chunks
