from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
import uuid
from typing import List

from ..messages import AssistantTurn, Message, ProviderError, ToolCall, Usage

DEFAULT_MODEL = "llama3.2"
DEFAULT_HOST = "http://localhost:11434"


def recover_text_tool_call(text: str, tool_names: List[str]) -> List[ToolCall]:
    """Small models sometimes *write* a tool call as JSON text instead of using the
    structured channel, e.g. {"name": "read_file", "parameters": {...}}. Left alone,
    the loop would treat that as a final answer and stop. If the text is exactly one
    such object naming a real tool, treat it as the call it was meant to be."""
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return []
    candidates = [stripped, re.sub(r'"(parameters|arguments)"?\s*(?=\{)', r'"\1":', stripped)]  # repair a dropped quote/colon
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or data.get("name") not in tool_names:
            continue
        args = data.get("parameters", data.get("arguments", {}))
        if isinstance(args, dict):
            return [ToolCall(id=f"ol_{uuid.uuid4().hex[:8]}", name=data["name"], arguments=args)]
    return []


class OllamaProvider:
    """Fully local. Uses Ollama's /api/chat with OpenAI-style function tools.

    Small local models are sloppier than frontier ones: they sometimes return
    tool arguments as a JSON *string*, or omit call ids. This adapter absorbs
    those quirks so the rest of the harness sees clean ToolCalls."""

    name = "ollama"

    def __init__(self, model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST, timeout: float = 300.0):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    @staticmethod
    def _to_wire(system: str, messages: List[Message]) -> List[dict]:
        wire = [{"role": "system", "content": system}]
        for m in messages:
            if m.role == "user":
                wire.append({"role": "user", "content": m.text})
            elif m.role == "assistant":
                entry = {"role": "assistant", "content": m.text}
                if m.tool_calls:
                    entry["tool_calls"] = [{"function": {"name": c.name, "arguments": c.arguments}} for c in m.tool_calls]
                wire.append(entry)
            elif m.role == "tool":
                for r in m.tool_results:
                    wire.append({"role": "tool", "content": r.content})
        return wire

    @staticmethod
    def _to_tools(tools: List[dict]) -> List[dict]:
        return [
            {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
            for t in tools
        ]

    def complete(self, system: str, messages: List[Message], tools: List[dict]) -> AssistantTurn:
        payload = {
            "model": self.model,
            "messages": self._to_wire(system, messages),
            "stream": False,
            "options": {"temperature": 0.2},
        }
        if tools:
            payload["tools"] = self._to_tools(tools)

        request = urllib.request.Request(
            f"{self.host}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            raise ProviderError(f"Ollama HTTP {error.code}: {error.read().decode('utf-8', 'replace')[:300]}",
                                retryable=error.code >= 500) from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise ProviderError(f"Could not reach Ollama at {self.host} ({error}). Is `ollama serve` running?",
                                retryable=True) from error

        message = body.get("message", {})
        calls = []
        for raw in message.get("tool_calls") or []:
            fn = raw.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(id=f"ol_{uuid.uuid4().hex[:8]}", name=fn.get("name", ""), arguments=args or {}))

        content = message.get("content", "") or ""
        if not calls and tools:
            recovered = recover_text_tool_call(content, [t["name"] for t in tools])
            if recovered:
                calls, content = recovered, ""

        return AssistantTurn(
            text=content,
            tool_calls=calls,
            usage=Usage(body.get("prompt_eval_count", 0), body.get("eval_count", 0)),
            stop_reason="tool_use" if calls else "end_turn",
        )
