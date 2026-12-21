from __future__ import annotations

import os
from typing import List

from ..messages import AssistantTurn, Message, ProviderError, ToolCall, Usage

DEFAULT_MODEL = "claude-sonnet-4-5"


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 4096):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set (or use --provider ollama for a fully local run).")
        try:
            import anthropic
        except ImportError as error:
            raise RuntimeError("pip install anthropic to use the anthropic provider") from error
        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens

    @staticmethod
    def _to_wire(messages: List[Message]) -> List[dict]:
        wire = []
        for m in messages:
            if m.role == "user":
                wire.append({"role": "user", "content": m.text})
            elif m.role == "assistant":
                blocks = []
                if m.text:
                    blocks.append({"type": "text", "text": m.text})
                for c in m.tool_calls:
                    blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments})
                wire.append({"role": "assistant", "content": blocks})
            elif m.role == "tool":
                wire.append({
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": r.call_id, "content": r.content, "is_error": r.is_error}
                        for r in m.tool_results
                    ],
                })
        return wire

    def complete(self, system: str, messages: List[Message], tools: List[dict]) -> AssistantTurn:
        a = self._anthropic
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                tools=tools,
                messages=self._to_wire(messages),
            )
        except (a.RateLimitError, a.APIConnectionError, a.APITimeoutError, a.InternalServerError) as error:
            raise ProviderError(str(error), retryable=True) from error
        except a.APIError as error:
            raise ProviderError(str(error), retryable=False) from error

        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [ToolCall(id=b.id, name=b.name, arguments=dict(b.input)) for b in response.content if b.type == "tool_use"]
        return AssistantTurn(
            text=text,
            tool_calls=calls,
            usage=Usage(response.usage.input_tokens, response.usage.output_tokens),
            stop_reason="tool_use" if calls else ("max_tokens" if response.stop_reason == "max_tokens" else "end_turn"),
        )
