"""V2 核心模块单元测试（Markdown 结构分块、BM25、RRF 融合、低置信度拒答）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from docmind.bm25 import BM25Index, rrf_fuse
from docmind.config import Settings
from docmind.embedder import LocalHashEmbedder
from docmind.llm import MockLLM
from docmind.markdown_chunker import MarkdownSectionChunker
from docmind.models import Chunk, SearchResult
from docmind.pipeline import LOW_CONFIDENCE_REPLY, RAGPipelineV2


class TestV2Core(unittest.TestCase):
    def test_markdown_chunker_preserves_code_blocks_and_headings(self) -> None:
        sample_md = """# 主标题

## 1. Nginx 配置
说明文字第一段。

```nginx
location /stream {
    proxy_buffering off;
    proxy_read_timeout 300s;
}
```
"""
        chunker = MarkdownSectionChunker(max_chunk_size=120)
        chunks = chunker.split("sample.md", sample_md)
        self.assertGreaterEqual(len(chunks), 1)
        for c in chunks:
            # 代码块标记 ``` 必须成对出现，不能拦腰切断
            self.assertEqual(c.text.count("```") % 2, 0)
            self.assertIn("主标题 > 1. Nginx 配置", c.text)

    def test_bm25_matches_exact_parameter_name(self) -> None:
        c1 = Chunk("doc::1", "doc.md", "建议配置 X-Accel-Buffering: no 关闭代理缓冲", 0, 30)
        c2 = Chunk("doc::2", "doc.md", "Redis 内存满后可以选择 allkeys-lru 淘汰策略", 31, 60)
        bm25 = BM25Index([c1, c2])
        results = bm25.search("X-Accel-Buffering 是干嘛的", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk.chunk_id, "doc::1")

    def test_rrf_fuse_boosts_consensus_document(self) -> None:
        c1 = Chunk("a", "a.md", "A", 0, 1)
        c2 = Chunk("b", "b.md", "B", 0, 1)
        c3 = Chunk("c", "c.md", "C", 0, 1)
        list1 = [SearchResult(c1, 0.9), SearchResult(c2, 0.8)]
        list2 = [SearchResult(c2, 12.0), SearchResult(c3, 9.0)]
        fused = rrf_fuse([list1, list2], top_k=3, k=60)
        # c2 在两路都进前 2，RRF 融合后应跃升第一
        self.assertEqual(fused[0].chunk.chunk_id, "b")

    def test_v2_low_confidence_rejection_skips_llm(self) -> None:
        settings = Settings.load()
        pipeline = RAGPipelineV2(settings=settings, embedder=LocalHashEmbedder(), llm=MockLLM())
        pipeline.build_index()
        _, _, stream = pipeline.answer_stream("大象怎么放进冰箱？")
        answer = "".join(stream)
        self.assertEqual(answer, LOW_CONFIDENCE_REPLY)


if __name__ == "__main__":
    unittest.main()
