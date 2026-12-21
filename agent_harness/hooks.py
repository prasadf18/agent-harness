"""Hooks: deterministic code that runs around tool calls.

The model decides *what* to try; hooks are where *you* enforce rules that must
hold every time, regardless of what the model was told. A pre-hook can block a
call or rewrite its arguments; a post-hook can rewrite the result before the
model ever sees it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Optional

from .messages import ToolCall
from .tools.registry import ToolSpec


@dataclass
class PreResult:
    block: bool = False
    reason: str = ""
    arguments: Optional[dict] = None  # if set, replaces the call's arguments


PreHook = Callable[[ToolCall, ToolSpec], Optional[PreResult]]
PostHook = Callable[[ToolCall, ToolSpec, str], Optional[str]]


class Hooks:
    def __init__(self):
        self.pre: List[PreHook] = []
        self.post: List[PostHook] = []

    def add_pre(self, fn: PreHook) -> "Hooks":
        self.pre.append(fn)
        return self

    def add_post(self, fn: PostHook) -> "Hooks":
        self.post.append(fn)
        return self

    def run_pre(self, call: ToolCall, spec: ToolSpec) -> PreResult:
        arguments = call.arguments
        for hook in self.pre:
            result = hook(ToolCall(call.id, call.name, arguments), spec)
            if result is None:
                continue
            if result.block:
                return result
            if result.arguments is not None:
                arguments = result.arguments
        return PreResult(arguments=arguments)

    def run_post(self, call: ToolCall, spec: ToolSpec, output: str) -> str:
        for hook in self.post:
            replaced = hook(call, spec, output)
            if replaced is not None:
                output = replaced
        return output


# ----- built-in hooks -----

_SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*[=:]\s*['\"]?[^\s'\"]{8,}"),
]


def redact_secrets(call: ToolCall, spec: ToolSpec, output: str) -> Optional[str]:
    """Post-hook: scrub anything key-shaped from tool output before the model sees it."""
    cleaned = output
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned if cleaned != output else None


def protect_paths(*protected: str) -> PreHook:
    """Pre-hook factory: block write-risk tools from touching given path fragments (e.g. ".env")."""

    def hook(call: ToolCall, spec: ToolSpec) -> Optional[PreResult]:
        if spec.risk != "write":
            return None
        target = str(call.arguments.get("path", ""))
        for fragment in protected:
            if fragment in target:
                return PreResult(block=True, reason=f"'{target}' is protected ({fragment}); ask the user to change it manually")
        return None

    return hook
