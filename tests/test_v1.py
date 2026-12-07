"""V1 核心模块单元测试（使用 Python 内置 unittest，零外部依赖）。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from docmind.chunker import FixedSizeChunker
from docmind.embedder import LocalHashEmbedder
from docmind.vector_store import SimpleVectorStore, cosine_similarity


class TestV1Core(unittest.TestCase):
    def test_fixed_size_chunker_overlap(self) -> None:
        text = "A" * 100 + "B" * 100 + "C" * 50
        chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.split("demo.md", text)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].start_char, 0)
        self.assertEqual(chunks[1].start_char, 80)

    def test_cosine_similarity_properties(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0, places=5)

    def test_vector_store_save_load_and_search(self) -> None:
        embedder = LocalHashEmbedder(dim=128)
        chunker = FixedSizeChunker(chunk_size=200, chunk_overlap=40)
        c1 = chunker.split("a.md", "Nginx 关闭 proxy_buffering 可以解决 SSE 流式卡顿")[0]
        c2 = chunker.split("b.md", "Redis 使用 UNLINK 异步删除大 Key 避免阻塞单线程")[0]

        store = SimpleVectorStore(embedder_name=embedder.name)
        store.add([c1, c2], embedder.embed_texts([c1.text, c2.text]))

        with tempfile.TemporaryDirectory() as tmp:
            index_file = Path(tmp) / "index.json"
            store.save(index_file)
            loaded = SimpleVectorStore.load(index_file)

        q_vec = embedder.embed_query("Redis 删除大 Key 用什么命令？")
        results = loaded.search(q_vec, top_k=1)
        self.assertEqual(results[0].chunk.source, "b.md")


if __name__ == "__main__":
    unittest.main()
