"""Context management: keeping a long run inside the model's window.

Two stages, cheapest first:

  1. micro-compaction  - old tool outputs (usually the bulkiest thing in the
                         transcript) are replaced with a one-line stub. Lossy,
                         but free, and the model can always re-run the tool.
  2. summarization     - if that is not enough, everything between the original
                         task and the recent tail is folded into a summary that
                         lives inside the first message.

Cut points are chosen so tool_call/tool_result pairs are never split; most
provider APIs reject a transcript with an orphaned tool result.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import List, Optional, Tuple

from .messages import Message, ToolResult
from .providers.base import Provider
from .tracing import Tracer

SUMMARY_MARKER = "\n\n[Summary of earlier work]\n"


def estimate_tokens(text: str) -> int:
    """~4 chars/token. Crude on purpose: it only has to be monotonic and cheap,
    because real usage numbers from the provider correct us every turn."""
    return max(1, len(text) // 4)


def message_tokens(m: Message) -> int:
    n = estimate_tokens(m.text) if m.text else 0
    for c in m.tool_calls:
        n += estimate_tokens(c.name + json.dumps(c.arguments))
    for r in m.tool_results:
        n += estimate_tokens(r.content)
    return n + 4


def total_tokens(messages: List[Message], system: str = "") -> int:
    return estimate_tokens(system) + sum(message_tokens(m) for m in messages)


def render_transcript(messages: List[Message], per_message_chars: int = 500) -> str:
    lines = []
    for m in messages:
        if m.role == "user":
            lines.append(f"USER: {m.text[:per_message_chars]}")
        elif m.role == "assistant":
            if m.text:
                lines.append(f"ASSISTANT: {m.text[:per_message_chars]}")
            for c in m.tool_calls:
                lines.append(f"ASSISTANT called {c.name}({json.dumps(c.arguments)[:200]})")
        else:
            for r in m.tool_results:
                tag = "ERROR" if r.is_error else "result"
                lines.append(f"TOOL {r.name} {tag}: {r.content[:per_message_chars]}")
    return "\n".join(lines)


class ContextManager:
    def __init__(
        self,
        max_tokens: int = 24000,
        soft_ratio: float = 0.6,
        hard_ratio: float = 0.8,
        keep_recent: int = 6,
        stub_threshold_chars: int = 300,
        summarizer: Optional[Provider] = None,
    ):
        self.max_tokens = max_tokens
        self.soft = int(max_tokens * soft_ratio)
        self.hard = int(max_tokens * hard_ratio)
        self.keep_recent = keep_recent
        self.stub_threshold = stub_threshold_chars
        self.summarizer = summarizer

    # --- stage 1 ---
    def _microcompact(self, messages: List[Message]) -> Tuple[List[Message], int]:
        boundary = max(0, len(messages) - self.keep_recent)
        out, stubbed = [], 0
        for i, m in enumerate(messages):
            if i < boundary and m.role == "tool":
                new_results = []
                for r in m.tool_results:
                    if len(r.content) > self.stub_threshold and not r.content.startswith("[elided"):
                        new_results.append(ToolResult(r.call_id, r.name, f"[elided {len(r.content)} chars of {r.name} output to save context]", r.is_error))
                        stubbed += 1
                    else:
                        new_results.append(r)
                out.append(replace(m, tool_results=new_results))
            else:
                out.append(m)
        return out, stubbed

    # --- stage 2 ---
    def _find_cut(self, messages: List[Message]) -> Optional[int]:
        limit = len(messages) - self.keep_recent
        for i in range(limit, 1, -1):
            if messages[i].role == "assistant":
                return i
        return None

    def _summarize(self, base_summary: str, middle: List[Message]) -> str:
        transcript = render_transcript(middle)
        if self.summarizer is not None:
            try:
                prompt = (
                    "Compress this agent transcript into a dense briefing for the same agent to continue from. "
                    "Keep: facts discovered, files touched, decisions made, errors hit, what remains. "
                    "Drop: pleasantries and raw dumps. Max 200 words.\n\n"
                    + (f"Earlier summary:\n{base_summary}\n\n" if base_summary else "")
                    + f"Transcript:\n{transcript}"
                )
                turn = self.summarizer.complete("You write compact, factual handoff notes.", [Message("user", prompt)], [])
                if turn.text.strip():
                    return turn.text.strip()
            except Exception:
                pass  # fall through to the deterministic fallback; compaction must never crash a run
        facts = [l for l in transcript.splitlines() if l.startswith(("ASSISTANT called", "TOOL")) or "ERROR" in l]
        fallback = "\n".join(facts[-25:])
        return (base_summary + "\n" if base_summary else "") + "(auto-summary) " + fallback

    def prepare(self, messages: List[Message], system: str, tracer: Optional[Tracer] = None) -> List[Message]:
        before = total_tokens(messages, system)
        if before <= self.soft:
            return messages

        messages, stubbed = self._microcompact(messages)
        after_micro = total_tokens(messages, system)
        if stubbed and tracer:
            tracer.emit("compaction", stage="micro", stubbed=stubbed, tokens_before=before, tokens_after=after_micro)
        if after_micro <= self.hard:
            return messages

        cut = self._find_cut(messages)
        if cut is None:
            return messages
        first = messages[0]
        base_text, _, base_summary = first.text.partition(SUMMARY_MARKER)
        summary = self._summarize(base_summary, messages[1:cut])
        merged = Message("user", base_text + SUMMARY_MARKER + summary, pinned=True)
        result = [merged] + messages[cut:]
        if tracer:
            tracer.emit("compaction", stage="summary", folded_messages=cut - 1, tokens_before=after_micro,
                        tokens_after=total_tokens(result, system))
        return result
