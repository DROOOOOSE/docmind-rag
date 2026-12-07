"""极简配置加载器：自动读取项目根目录的 .env 文件。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(env_path: Path) -> None:
    """不依赖第三方包解析 .env 文件，已存在的环境变量优先级更高。"""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


@dataclass
class Settings:
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    llm_api_mode: str
    embedding_api_key: str
    embedding_base_url: str
    embedding_model: str
    rerank_api_key: str
    rerank_base_url: str
    rerank_model: str
    chunk_size: int
    chunk_overlap: int
    v2_max_chunk_size: int
    top_k: int
    min_vector_score: float
    min_bm25_score: float
    docs_dir: Path
    index_path: Path
    v2_index_path: Path

    @classmethod
    def load(cls) -> "Settings":
        _load_dotenv(PROJECT_ROOT / ".env")
        return cls(
            llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/"),
            llm_model=os.getenv("LLM_MODEL", "deepseek-chat").strip(),
            llm_api_mode=os.getenv("LLM_API_MODE", "auto").strip().lower(),
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", "").strip(),
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/"),
            embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip(),
            rerank_api_key=os.getenv("RERANK_API_KEY", "").strip(),
            rerank_base_url=os.getenv("RERANK_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/"),
            rerank_model=os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3").strip(),
            chunk_size=int(os.getenv("CHUNK_SIZE", "400")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "80")),
            v2_max_chunk_size=int(os.getenv("V2_MAX_CHUNK_SIZE", "550")),
            top_k=int(os.getenv("TOP_K", "3")),
            min_vector_score=float(os.getenv("MIN_VECTOR_SCORE", "0.12")),
            min_bm25_score=float(os.getenv("MIN_BM25_SCORE", "5.0")),
            docs_dir=PROJECT_ROOT / "data" / "docs",
            index_path=PROJECT_ROOT / "storage" / "v1_index.json",
            v2_index_path=PROJECT_ROOT / "storage" / "v2_index.json",
        )
