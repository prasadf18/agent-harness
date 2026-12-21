"""A scripted provider. Makes the harness fully testable with no model at all:
you write down exactly what the "model" will say on each turn and assert on
what the harness does with it."""

from __future__ import annotations

import itertools
from typing import Callable, List, Union

from ..messages import AssistantTurn, Message, ProviderError, ToolCall, Usage

_ids = itertools.count(1)


def say(text: str, tokens: int = 10) -> AssistantTurn:
    return AssistantTurn(text=text, usage=Usage(tokens, tokens), stop_reason="end_turn")


def call(*calls, text: str = "", tokens: int = 10) -> AssistantTurn:
    """call(("read_file", {"path": "a.txt"}), ("list_dir", {}))"""
    tool_calls = [ToolCall(id=f"mock_{next(_ids)}", name=n, arguments=a) for n, a in calls]
    return AssistantTurn(text=text, tool_calls=tool_calls, usage=Usage(tokens, tokens), stop_reason="tool_use")


Step = Union[AssistantTurn, Exception, Callable[[str, List[Message], List[dict]], AssistantTurn]]


class MockProvider:
    name = "mock"

    def __init__(self, script: List[Step], repeat_last: bool = False):
        self.script = list(script)
        self.repeat_last = repeat_last
        self.calls = 0
        self.seen: List[List[Message]] = []  # snapshot of messages at each call

    def complete(self, system, messages, tools):
        self.seen.append(list(messages))
        if self.calls < len(self.script):
            step = self.script[self.calls]
        elif self.repeat_last and self.script:
            step = self.script[-1]
        else:
            raise ProviderError("MockProvider script exhausted", retryable=False)
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(system, messages, tools)
        return step
