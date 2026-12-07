# DocMind RAG — 企业级垂直领域智能知识库（从 0 到 1 工程实战）

一个不依赖黑盒框架、从最小可用内核（V1）逐步演进到“混合检索 + Rerank + 引用溯源 + 自动化评测 + 全栈部署”的 RAG 工程项目。

## 目录结构

```text
docmind-rag/
├── cli.py                   # 命令行入口（建索引 / 单次问答 / 交互对话）
├── data/docs/               # 知识库原始文档（Markdown / TXT）
├── eval/
│   ├── golden_qa.json       # 黄金测试集（用于量化对比每次优化的真实增益）
│   └── eval_v1.py           # V1 Baseline 自动化评测脚本（Recall@3/5, MRR@5）
├── src/docmind/
│   ├── config.py            # 环境变量与超参数加载
│   ├── models.py            # Chunk 与 SearchResult 数据结构
│   ├── chunker.py           # V1 固定长度滑窗切片器
│   ├── embedder.py          # 本地离线哈希向量器 + OpenAI 兼容 Embedding 客户端
│   ├── vector_store.py      # 手写余弦相似度计算 + 本地持久化向量库
│   ├── llm.py               # 原生 SSE 流式 Chat 客户端 + 离线 Mock 模式
│   └── pipeline.py          # RAG 主干流水线
├── tests/test_v1.py         # 核心模块单元测试
├── ROADMAP.md               # 4 阶段演进路线图与面试自测题
└── BUG_LOG.md               # 个人开发踩坑本
```

## 快速开始（30 秒跑通 V1）

```powershell
# 1. 构建索引（默认离线模式即可运行，无需先装依赖）
python cli.py index

# 2. 提问测试
python cli.py ask "Nginx 反向代理导致 SSE 卡顿怎么解决？"

# 3. 跑 V1 Baseline 评测，获取你的第一份基准数据
python eval/eval_v1.py

# 4. 运行单元测试
python -m unittest discover -s tests
```

## 接入真实大模型（DeepSeek / 通义千问 / 硅基流动 / 智谱 / Ollama）

1. 复制 `.env.example` 为 `.env`；
2. 填入 `LLM_API_KEY`（以及可选的 `EMBEDDING_API_KEY`）；
3. 重新运行 `python cli.py index` 与 `python cli.py chat`。
