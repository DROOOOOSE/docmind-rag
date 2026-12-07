# FastAPI 生产部署与流式接口（SSE）最佳实践

## 1. Uvicorn 与 Gunicorn 进程模型
在生产环境中部署 FastAPI 应用时，不建议直接只启动单个 `uvicorn main:app` 进程，因为单进程无法充分利用多核 CPU。
推荐方案是使用 Gunicorn 管理多个 UvicornWorker：

```bash
gunicorn app.main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --timeout 120
```

其中 `workers` 数量通常设置为 `CPU 核心数 * 2 + 1`（若是重 IO 型的 LLM 代理服务，可适度调整并重点监控事件循环阻塞）。
切记：在 `async def` 路由中不要直接调用同步阻塞库（如同步的 `requests.get` 或耗时 CPU 计算），否则会卡死整个 asyncio 事件循环，导致其他并发请求超时；应改用 `httpx.AsyncClient` 或使用 `asyncio.to_thread()` 放到线程池中执行。

## 2. SSE（Server-Sent Events）流式输出原理与实现
在大模型问答场景中，用户最敏感的体验指标是首字延迟 **TTFT（Time To First Token）**。如果等整段回答生成完再返回，用户往往要干等 5~15 秒。
使用 SSE（`Content-Type: text/event-stream`）可以实现“边生成边吐字”，FastAPI 中可通过 `StreamingResponse` 返回异步生成器，每条消息按 `data: <json>\n\n` 格式输出，并以空行分隔事件。

## 3. Nginx 反向代理导致 SSE 卡顿的常见坑点
很多开发者在本地测试 SSE 很丝滑，一上测试环境经过 Nginx 反向代理后，前端却卡住十几秒后一次性弹出所有文字。
根本原因是 **Nginx 默认开启了 `proxy_buffering on`**，它会先攒满缓冲区（如 4KB 或 8KB）才转发给浏览器。

解决方案有两条（建议同时配置）：
1. 在后端 HTTP 响应头中显式添加 `X-Accel-Buffering: no` 与 `Cache-Control: no-cache`；
2. 在 Nginx 的 `location /api/chat/stream` 配置中明确关闭缓冲并禁用代理压缩：

```nginx
location /api/chat/stream {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_set_header Connection "";
    proxy_buffering off;
    proxy_cache off;
    chunked_transfer_encoding on;
    proxy_read_timeout 300s;
}
```

注意 `proxy_read_timeout` 默认是 60 秒，对于深度推理类模型（长思维链），如果超过 60 秒没有新字节输出会被 Nginx 主动掐断，因此建议调大到 `300s` 并由后端定期发送 SSE 心跳注释 `: keep-alive\n\n`。
