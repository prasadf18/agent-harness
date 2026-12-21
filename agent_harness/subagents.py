"""Sub-agents: delegation as just another tool.

The parent calls `delegate(task)`; the harness spins up a child with a *fresh*
context and a *restricted* tool set, lets it work, and returns only its final
answer. The parent's context never sees the child's intermediate tool noise,
which is the whole point: delegation is context management.

Children cannot delegate further (the delegate tool is not in their registry),
their token spend is charged to the parent's budget, and they share the same
permission policy and hooks, so a child can never do what the parent could not.
"""

from __future__ import annotations

from typing import List

from .loop import Harness
from .tools.registry import ToolSpec, tool


def make_delegate_tool(parent: Harness, allowed_tools: List[str], max_turns: int = 8) -> ToolSpec:
    allowed = [n for n in allowed_tools if n != "delegate"]

    @tool(risk="read", timeout=600.0, max_output_chars=4000)
    def delegate(task: str) -> str:
        """Hand a self-contained sub-task to a helper agent with a clean context and return only its final answer.

        Args:
            task: A complete, standalone description of the sub-task. The helper cannot see this conversation.
        """
        child = parent.spawn_child(allowed, max_turns=max_turns,
                                   extra_prompt="You are a sub-agent. Do only the task given and reply with a concise result.")
        result = child.run(task)
        parent.add_usage(result.usage)
        parent.tracer.emit("subagent_done", child=result.run_id, stop_reason=result.stop_reason, turns=result.turns,
                           tokens=result.usage.total)
        return f"[sub-agent finished: {result.stop_reason}, {result.turns} turn(s)]\n{result.final_text}"

    return delegate
