"""agent-harness: the scaffolding that turns a language model into a safe, bounded, debuggable agent."""

from .context import ContextManager
from .factory import build_harness
from .hooks import Hooks, PreResult
from .loop import Harness, HarnessConfig, RunResult
from .memory import Memory
from .permissions import Decision, PermissionPolicy
from .tools import ToolRegistry, ToolSpec, tool
from .tracing import Tracer

__version__ = "0.1.0"

__all__ = [
    "ContextManager", "build_harness", "Hooks", "PreResult", "Harness", "HarnessConfig", "RunResult",
    "Memory", "Decision", "PermissionPolicy", "ToolRegistry", "ToolSpec", "tool", "Tracer",
]
