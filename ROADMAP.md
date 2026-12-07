# DocMind RAG 4 阶段进化路线图（从 Demo 到简历代表作）

目标：用 2 周左右亲手迭代 4 个版本，每个版本都有清晰的 Git Commit、评测数据对比与可讲的架构取舍。

---

## Phase 1：V1 最小可用内核（当前已完成）
- [x] 不依赖重型框架，手写文档加载、滑窗切片、余弦相似度向量检索、SSE 流式对话客户端
- [x] 建立首批示例知识库与 10 题黄金评测集（`eval/golden_qa.json`）
- [ ] **你的必做动手任务（把 V1 真正吃透）**：
  1. 通读 `src/docmind/` 下 6 个文件（总共不到 400 行），确认自己能口述“一次提问从输入到输出经过的每一步”。
  2. 复制 `.env.example` 为 `.env`，填入你的真实 LLM API Key（如 DeepSeek / 通义千问 / 硅基流动），跑一次真实流式问答。
  3. 往 `data/docs/` 里放 2 篇你自己的学习笔记或课程资料，并在 `eval/golden_qa.json` 里自己手写 5 道测试题，跑 `python eval/eval_v1.py` 记下你的 **V1 Baseline 分数**。
  4. 初始化 Git 并打上第一个版本提交：`feat(v1): build naive RAG baseline and eval script`。

### V1 面试自测题（做完 Phase 1 应该能流畅回答）
1. 切片为什么要设置 `chunk_overlap`？设太大或太小分别有什么问题？
2. 向量检索时，余弦相似度和欧氏距离有什么区别？向量做 L2 归一化后有什么好处？
3. LLM 的流式输出底层是怎么传输的？为什么客户端要按 `data:` 逐行解析？

---

## Phase 2：V2 检索深度优化（简历核心技术亮点）
- [ ] 实现 **Markdown 结构化切片 + 父子文档索引（Parent-Child Chunking）**，解决代码块/表格被硬切断与父标题丢失问题
- [ ] 引入 **真实中文语义 Embedding（如 BGE-M3）+ BM25 关键词检索 + RRF 融合算法**
- [ ] 加入 **Reranker 精排（Cross-Encoder）** 与 **Query 改写（多轮对话指代消解）**
- [ ] 将 `eval/golden_qa.json` 扩充至 50~80 题，输出 **V1 vs V2 评测对比表**（Recall@3、Recall@5、MRR@5）

---

## Phase 3：V3 全栈工程化（FastAPI + Qdrant + Next.js 引用溯源前端）
- [ ] 向量存储从本地 JSON 升级为 **Qdrant**（理解 HNSW 索引原理）
- [ ] 使用 **FastAPI** 封装文档上传异步入库接口 + `/api/chat/stream` SSE 流式问答接口
- [ ] 搭建 **Next.js / React** 前端页面：支持拖拽上传文档、打字机流式渲染、点击 `[1][2]` 引用角标高亮定位原文档片段

---

## Phase 4：V4 性能压测、上线部署与简历包装
- [ ] 统计并优化首字延迟 TTFT 与平均检索耗时（加检索缓存 + 异步并发）
- [ ] 编写 `Dockerfile` / `docker-compose.yml`，部署到公网可访问环境
- [ ] 完善 `README.md`（架构图 + 演示 GIF + 评测数据对比表）与 `BUG_LOG.md`（整理 3~5 个真实踩坑故事）
- [ ] 提炼简历 STAR 话术并进行模拟技术面试深挖演练
