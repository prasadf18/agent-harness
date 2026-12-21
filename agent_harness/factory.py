"""One place that wires every subsystem together, so the CLI, the evals and your
own scripts all build the harness the same way."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .context import ContextManager
from .hooks import Hooks, protect_paths, redact_secrets
from .loop import Harness, HarnessConfig
from .memory import Memory
from .permissions import PermissionPolicy
from .providers.base import Provider
from .subagents import make_delegate_tool
from .tools import ToolRegistry, make_fs_tools
from .tracing import Tracer

WORKER_TOOLS = ["list_dir", "read_file", "grep"]  # what sub-agents may use: read-only by default


def build_harness(
    provider: Provider,
    workspace: Path,
    policy: Optional[PermissionPolicy] = None,
    config: Optional[HarnessConfig] = None,
    trace_path: Optional[Path] = None,
    memory_path: Optional[Path] = None,
    enable_delegate: bool = True,
    context: Optional[ContextManager] = None,
    sleep=None,
) -> Harness:
    workspace = Path(workspace).resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    memory = Memory(memory_path) if memory_path else None
    registry = ToolRegistry(make_fs_tools(workspace))
    if memory:
        for spec in memory.tools():
            registry.register(spec)

    hooks = Hooks().add_pre(protect_paths(".env", ".git/", "id_rsa")).add_post(redact_secrets)

    kwargs = {} if sleep is None else {"sleep": sleep}
    harness = Harness(
        provider=provider,
        registry=registry,
        policy=policy or PermissionPolicy(),
        context=context or ContextManager(summarizer=provider),
        memory=memory,
        hooks=hooks,
        tracer=Tracer(trace_path),
        config=config or HarnessConfig(),
        **kwargs,
    )
    if enable_delegate:
        registry.register(make_delegate_tool(harness, WORKER_TOOLS))
    return harness
