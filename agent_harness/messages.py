"""Provider-neutral message types.

Everything inside the harness speaks these types. Each provider adapter
translates to/from its own wire format at the edge, so the loop, the context
manager and the tracer never care which model is on the other end.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ToolResult:
    call_id: str
    name: str
    content: str
    is_error: bool = False


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class Message:
    """role is one of: "user", "assistant", "tool".

    A "tool" message carries the results for every tool call of the previous
    assistant message, which keeps call/result pairs adjacent (a hard
    requirement of most provider APIs, and something compaction must preserve).
    """

    role: str
    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_results: List[ToolResult] = field(default_factory=list)
    pinned: bool = False  # pinned messages are never compacted away


@dataclass
class AssistantTurn:
    """One model response, already normalised by the provider adapter."""

    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    stop_reason: str = "end_turn"  # end_turn | tool_use | max_tokens


class ProviderError(Exception):
    """Raised by provider adapters. `retryable` tells the loop whether backing
    off and trying again is worthwhile (rate limits, timeouts) or not (bad key)."""

    def __init__(self, message: str, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable
