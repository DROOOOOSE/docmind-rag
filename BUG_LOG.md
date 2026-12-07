# 我的踩坑记录本（面试官最爱问的真实项目经历）

> 提示：每当你开发或调试时遇到一个卡住超过 15 分钟的问题，立刻按下面模板记下来。
> 面试被问“你做这个项目遇到最大的难点是什么”时，直接挑 2 个讲，比背八股强十倍。

---

## 真实踩坑记录

### 坑点 #01：对接 OpenAI Codex 中转站时 `/chat/completions` 与 `/responses` 协议差异
- **发现现象**：接入中转模型 `gpt-6.2-sol` 后，先报 `503 model_not_found`，换正确模型名后又报 `400 protocol_not_supported`（不支持 chat completions），自动切到 `/responses` 后再报 `400 Input must be a list`。
- **排查过程**：通过新增 `python cli.py models` 查询 `/v1/models` 拿到真实可用模型列表；再根据 `/responses` 返回的 schema 报错定位到 `input` 字段格式差异。
- **根本原因**：传统 Chat Completions 用 `messages` + `choices[0].delta.content`，而新版 Responses API 要求 `instructions` + 列表格式的 `input`（`content: [{"type": "input_text", "text": ...}]`），且流式事件类型为 `response.output_text.delta`。
- **解决方案**：在 `llm.py` 实现双协议兼容与 `LLM_API_MODE=responses` 直连配置，避免每次请求浪费一次无效试探往返。
- **量化收益**：彻底跑通流式问答与 `[1][2]` 引用输出，减少无效 400 重试延迟。

### 坑点 #02：V1 固定长度滑窗切片把代码块和英文单词拦腰斩断
- **发现现象**：提问“Nginx 反向代理导致 SSE 卡顿怎么解决？”时，V1 切片把 `workers` 切成 `kers`，并把 `location /api/chat/stream` 配置代码块切分到 `chunk_003` 与 `chunk_004` 两个片段，导致回答遗漏 `proxy_read_timeout 300s`。
- **排查过程**：检查 `cli.py ask` 打印的召回片段及统计 `storage/v1_index.json` 中奇数个 ` ``` ` 的切片数量。
- **根本原因**：固定字符数（400 字）切分不感知 Markdown 标题层级与代码块边界。
- **解决方案**：在 V2 实现 `MarkdownSectionChunker`，以标题栈维护章节面包屑并注入每个子块头部，同时将代码块与表格视为不可拆分的原子块。
- **量化收益**：代码块被切断的切片数直接降至 `0`，同时在 V2 加入 BM25 + RRF 混合检索与低置信度本地拒答门控。

---

## 空白模板（后面你踩到新坑继续往下追加）

### 坑点 #01：[一句话概括问题，如：固定长度切片把配置表头和参数切分开了]
- **发现现象**：在评测集 `q0X` 中，用户问“XXX”，检索虽然命中了对应文档，但召回的片段只有表格下半截，缺少表头导致大模型答错。
- **排查过程**：打印 `storage/v1_index.json` 中对应文档的所有切片边界，发现 `chunk_size=400` 刚好落在表格第 3 行中间。
- **根本原因**：固定字符数滑窗不感知 Markdown 结构边界。
- **解决方案**：在 V2 实现了按标题层级切分 + 保护代码块/表格完整性的分块器，并把父级标题注入每个子块头部。
- **量化收益**：该类结构化文档测试题的 Recall@3 从 X% 提升至 Y%。
