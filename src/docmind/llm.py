"""大模型对话客户端（支持原生 SSE 流式输出 + 离线 Mock 模式）。

【学习重点】
看看 OpenAICompatLLM.stream_chat 是如何一行行解析 `data: {...}` SSE 流式事件的——
很多同学只会调 SDK 的 `for chunk in stream`，不知道底层其实就是 HTTP 长连接 + `text/event-stream` 逐行传输。
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Iterator


class BaseLLM(ABC):
    name: str = "base"

    @abstractmethod
    def stream_chat(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """流式产出回答文本片段（token / delta）。"""


class MockLLM(BaseLLM):
    """未配置 API Key 时的本地演示模型：清晰展示 RAG 召回上下文，便于离线调试。"""

    def __init__(self) -> None:
        self.name = "mock-offline-llm"

    def stream_chat(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        lines = [
            "【当前为离线 Mock 模式（未在 .env 中配置 LLM_API_KEY）】\n",
            "已成功完成检索并将参考资料注入 Prompt。以下是系统发送给大模型的上下文摘要：\n\n",
            user_prompt[:900],
            "\n\n提示：在 .env 中填入 DeepSeek / 通义千问 / 智谱等 API Key 后，这里会输出真实的带 [1][2] 引用的流式回答。",
        ]
        for piece in lines:
            yield piece


class OpenAICompatLLM(BaseLLM):
    """零依赖直连任意 OpenAI 兼容 Chat Completions 流式接口。"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        api_mode: str = "auto",
        temperature: float = 0.2,
        timeout: int = 60,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_mode = api_mode.lower()
        self.temperature = temperature
        self.timeout = timeout
        self.name = f"openai-compat:{model}"

    def _stream_chat_completions(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        url = f"{self.base_url}/chat/completions"
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": self.temperature,
                "stream": True,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            url=url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break
                event = json.loads(data_str)
                choices = event.get("choices", [])
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                content = delta.get("content")
                if content:
                    yield content

    def _stream_responses_api(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """兼容 OpenAI Codex / Responses API (/v1/responses) 流式格式。"""
        url = f"{self.base_url}/responses"
        payload = json.dumps(
            {
                "model": self.model,
                "instructions": system_prompt,
                "input": [
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": user_prompt}],
                    }
                ],
                "stream": True,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            url=url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :].strip()
                if data_str == "[DONE]":
                    break
                event = json.loads(data_str)
                if event.get("type") == "response.output_text.delta":
                    delta = event.get("delta")
                    if delta:
                        yield delta

    def stream_chat(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        if self.api_mode == "responses":
            try:
                yield from self._stream_responses_api(system_prompt, user_prompt)
                return
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"LLM 请求失败 (/responses -> {exc.code}): {detail}") from exc

        if self.api_mode == "chat":
            try:
                yield from self._stream_chat_completions(system_prompt, user_prompt)
                return
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="ignore")
                raise RuntimeError(f"LLM 请求失败 (/chat/completions -> {exc.code}): {detail}") from exc

        try:
            yield from self._stream_chat_completions(system_prompt, user_prompt)
            return
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            # 部分 Codex 中转站仅开放 /v1/responses，遇到 400/404/405/503 时自动切换尝试
            if exc.code in {400, 404, 405, 503}:
                try:
                    yield from self._stream_responses_api(system_prompt, user_prompt)
                    return
                except urllib.error.HTTPError as exc2:
                    detail2 = exc2.read().decode("utf-8", errors="ignore")
                    raise RuntimeError(
                        f"LLM 请求失败 (/chat/completions -> {exc.code}: {detail} | /responses -> {exc2.code}: {detail2})"
                    ) from exc2
            raise RuntimeError(f"LLM 请求失败 ({exc.code}): {detail}") from exc
