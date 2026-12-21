"""Structured tracing. Every decision the harness makes is one JSON line, so a
run can be replayed, grepped, diffed and charted after the fact. When an agent
does something strange, the trace is how you find out why."""

from __future__ import annotations

import json
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import List, Optional


class Tracer:
    def __init__(self, path: Optional[Path] = None, run_id: Optional[str] = None, parent_id: Optional[str] = None):
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.parent_id = parent_id
        self.path = Path(path) if path else None
        self.events: List[dict] = []
        self._t0 = time.monotonic()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def child(self) -> "Tracer":
        """Sub-agents write into the same file, tagged with their own run id."""
        child = Tracer(self.path, parent_id=self.run_id)
        child.events = self.events  # one shared timeline for the whole run tree
        child._t0 = self._t0
        return child

    def emit(self, kind: str, **data) -> dict:
        event = {"t": round(time.monotonic() - self._t0, 3), "run": self.run_id, "kind": kind, **data}
        if self.parent_id:
            event["parent"] = self.parent_id
        self.events.append(event)
        if self.path:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False) + "\n")
        return event

    def of_kind(self, kind: str) -> List[dict]:
        return [e for e in self.events if e["kind"] == kind]


def load_trace(path: Path) -> List[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_trace(events: List[dict]) -> str:
    kinds = Counter(e["kind"] for e in events)
    tool_calls = Counter(e["tool"] for e in events if e["kind"] == "tool_call")
    errors = [e for e in events if e["kind"] == "tool_result" and e.get("is_error")]
    tokens_in = sum(e.get("input_tokens", 0) for e in events if e["kind"] == "model_call")
    tokens_out = sum(e.get("output_tokens", 0) for e in events if e["kind"] == "model_call")
    runs = {e["run"] for e in events}
    lines = [
        f"runs: {len(runs)} (incl. sub-agents)   events: {len(events)}",
        f"model calls: {kinds['model_call']}   tokens in/out: {tokens_in}/{tokens_out}",
        f"tool calls: {sum(tool_calls.values())} -> " + (", ".join(f"{n}x{c}" for n, c in tool_calls.most_common()) or "none"),
        f"tool errors: {len(errors)}   denied/blocked: {kinds['permission_denied'] + kinds['hook_blocked']}   "
        f"compactions: {kinds['compaction']}   retries: {kinds['retry']}",
    ]
    end = [e for e in events if e["kind"] == "run_end"]
    for e in end:
        lines.append(f"run {e['run']}: stop_reason={e['stop_reason']} turns={e['turns']}")
    return "\n".join(lines)
