"""Persistent memory: facts that survive across runs.

Two halves, like a real harness: tools the model can call to write/search notes,
and a renderer that injects the most useful notes into the system prompt at the
start of the next run. Memory lives in a plain JSON file you can read and edit.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List

from .tools.registry import ToolSpec, tool


class Memory:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.notes: dict = {}
        if self.path.exists():
            try:
                self.notes = json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.notes = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.notes, indent=2, ensure_ascii=False), encoding="utf-8")

    def remember(self, key: str, note: str) -> None:
        self.notes[key] = {"note": note, "updated": time.strftime("%Y-%m-%d %H:%M")}
        self._save()

    def forget(self, key: str) -> bool:
        removed = self.notes.pop(key, None) is not None
        if removed:
            self._save()
        return removed

    def search(self, query: str) -> List[str]:
        words = [w for w in query.lower().split() if w]
        scored = []
        for key, entry in self.notes.items():
            haystack = f"{key} {entry['note']}".lower()
            score = sum(w in haystack for w in words)
            if score:
                scored.append((score, key, entry["note"]))
        return [f"{k}: {n}" for _, k, n in sorted(scored, reverse=True)]

    def render_for_prompt(self, limit: int = 15) -> str:
        if not self.notes:
            return ""
        recent = sorted(self.notes.items(), key=lambda kv: kv[1]["updated"], reverse=True)[:limit]
        lines = "\n".join(f"- {k}: {v['note']}" for k, v in recent)
        return f"\n\nThings you remembered from earlier sessions:\n{lines}"

    def tools(self) -> List[ToolSpec]:
        memory = self

        @tool(risk="write")
        def remember(key: str, note: str) -> str:
            """Save a short fact to long-term memory so future sessions know it.

            Args:
                key: Short label for the fact, e.g. "user_preferred_language".
                note: The fact itself.
            """
            memory.remember(key, note)
            return f"Remembered '{key}'."

        @tool(risk="read")
        def recall(query: str) -> str:
            """Search long-term memory for notes matching some keywords.

            Args:
                query: Keywords to look for.
            """
            hits = memory.search(query)
            return "\n".join(hits) if hits else "Nothing in memory matches."

        return [remember, recall]
