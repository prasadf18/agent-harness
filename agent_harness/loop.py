"""The harness loop.

    model -> tool calls -> [validate -> pre-hooks -> permission -> execute ->
    post-hooks -> truncate] -> results back to the model -> repeat

Everything that makes an agent safe, bounded and debuggable lives around this
loop, not in the prompt: turn/token/time budgets, retry with backoff, loop
detection, parallel read-only calls, per-call timeouts, and a trace of every
decision.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional

from .context import ContextManager
from .hooks import Hooks
from .memory import Memory
from .messages import AssistantTurn, Message, ProviderError, ToolCall, ToolResult, Usage
from .permissions import PermissionPolicy
from .providers.base import Provider
from .tools.registry import ToolArgumentError, ToolRegistry, ToolSpec
from .tracing import Tracer

DEFAULT_SYSTEM_PROMPT = """You are an autonomous agent working inside a sandboxed workspace. \
Use the provided tools to get the task done, then reply with a short final answer.

Rules:
- Look before you act: inspect files before editing them.
- If a tool call fails or is denied, read the error and change your approach. Never repeat an identical failing call.
- Do not invent file contents or results; if you have not seen it, check it.
- Stop as soon as the task is complete and say what you did."""


@dataclass
class HarnessConfig:
    max_turns: int = 20
    max_total_tokens: int = 200_000
    max_seconds: float = 300.0
    max_retries: int = 3
    retry_base_delay: float = 0.5
    loop_warn_after: int = 3     # identical call seen this many times -> nudge the model
    loop_abort_after: int = 5    # ...this many times -> abort the run
    parallel_reads: bool = True
    max_workers: int = 4


@dataclass
class RunResult:
    final_text: str
    stop_reason: str  # end_turn | max_turns | budget_exceeded | timeout | loop_detected | provider_error | cancelled
    turns: int
    usage: Usage
    messages: List[Message]
    run_id: str

    @property
    def ok(self) -> bool:
        return self.stop_reason == "end_turn"


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    return f"{text[:head]}\n... [truncated {len(text) - limit} chars] ...\n{text[-tail:]}"


class Harness:
    def __init__(
        self,
        provider: Provider,
        registry: ToolRegistry,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        policy: Optional[PermissionPolicy] = None,
        context: Optional[ContextManager] = None,
        memory: Optional[Memory] = None,
        hooks: Optional[Hooks] = None,
        tracer: Optional[Tracer] = None,
        config: Optional[HarnessConfig] = None,
        sleep: Callable[[float], None] = time.sleep,
        depth: int = 0,
    ):
        self.provider = provider
        self.registry = registry
        self.system_prompt = system_prompt
        self.policy = policy or PermissionPolicy()
        self.context = context or ContextManager()
        self.memory = memory
        self.hooks = hooks or Hooks()
        self.tracer = tracer or Tracer()
        self.config = config or HarnessConfig()
        self.sleep = sleep
        self.depth = depth
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._usage = Usage()
        self._deadline = 0.0

    # ---------- public ----------

    def cancel(self) -> None:
        self.cancel_event.set()

    def add_usage(self, usage: Usage) -> None:
        """Thread-safe; sub-agents report their spend here so budgets are global."""
        with self._lock:
            self._usage.add(usage)

    def spawn_child(self, tool_names: List[str], max_turns: int = 8, extra_prompt: str = "") -> "Harness":
        remaining = max(0, self.config.max_total_tokens - self._usage.total)
        child_config = replace(self.config, max_turns=max_turns, max_total_tokens=remaining)
        return Harness(
            provider=self.provider,
            registry=self.registry.subset(tool_names),
            system_prompt=self.system_prompt + ("\n\n" + extra_prompt if extra_prompt else ""),
            policy=self.policy,
            context=ContextManager(self.context.max_tokens, keep_recent=self.context.keep_recent, summarizer=self.context.summarizer),
            memory=None,
            hooks=self.hooks,
            tracer=self.tracer.child(),
            config=child_config,
            sleep=self.sleep,
            depth=self.depth + 1,
        )

    def run(self, task: str) -> RunResult:
        cfg = self.config
        self._usage = Usage()
        self._deadline = time.monotonic() + cfg.max_seconds
        system = self.system_prompt + (self.memory.render_for_prompt() if self.memory else "")
        messages: List[Message] = [Message("user", task, pinned=True)]
        call_counts: Dict[str, int] = {}
        stop_reason, final_text, turns = "max_turns", "", 0

        self.tracer.emit("run_start", task=task[:300], provider=self.provider.name, depth=self.depth,
                         tools=self.registry.names(), max_turns=cfg.max_turns)

        for turns in range(1, cfg.max_turns + 1):
            if self.cancel_event.is_set():
                stop_reason = "cancelled"
                break
            if time.monotonic() > self._deadline:
                stop_reason, final_text = "timeout", f"Stopped: exceeded {cfg.max_seconds:.0f}s wall-clock budget."
                break
            if self._usage.total >= cfg.max_total_tokens:
                stop_reason, final_text = "budget_exceeded", f"Stopped: token budget of {cfg.max_total_tokens} used up."
                break

            messages = self.context.prepare(messages, system, self.tracer)

            started = time.monotonic()
            try:
                turn = self._call_model(system, messages)
            except ProviderError as error:
                stop_reason, final_text = "provider_error", f"Model call failed: {error}"
                self.tracer.emit("provider_error", error=str(error))
                break
            self.add_usage(turn.usage)
            self.tracer.emit("model_call", turn=turns, input_tokens=turn.usage.input_tokens,
                             output_tokens=turn.usage.output_tokens, ms=int((time.monotonic() - started) * 1000),
                             tool_calls=len(turn.tool_calls), text=turn.text[:200])

            messages.append(Message("assistant", turn.text, tool_calls=turn.tool_calls))

            if not turn.tool_calls:
                stop_reason, final_text = "end_turn", turn.text
                if turn.stop_reason == "max_tokens":
                    final_text += "\n[note: the model hit its output limit; this answer may be cut off]"
                break

            results = self._execute_calls(turn.tool_calls)

            aborted = False
            for call, result in zip(turn.tool_calls, results):
                signature = call.name + json.dumps(call.arguments, sort_keys=True, default=str)
                call_counts[signature] = call_counts.get(signature, 0) + 1
                seen = call_counts[signature]
                if seen >= cfg.loop_abort_after:
                    aborted = True
                elif seen >= cfg.loop_warn_after:
                    result.content += (f"\n[harness: you have made this exact call {seen} times. "
                                       f"It will not give a different answer. Try something else or finish.]")
                    self.tracer.emit("loop_warning", tool=call.name, count=seen)
            messages.append(Message("tool", tool_results=results))
            if aborted:
                stop_reason, final_text = "loop_detected", "Stopped: the agent kept repeating the same tool call."
                self.tracer.emit("loop_abort")
                break
        else:
            final_text = final_text or f"Stopped: reached the {cfg.max_turns}-turn limit."

        self.tracer.emit("run_end", stop_reason=stop_reason, turns=turns, input_tokens=self._usage.input_tokens,
                         output_tokens=self._usage.output_tokens)
        return RunResult(final_text, stop_reason, turns, self._usage, messages, self.tracer.run_id)

    # ---------- model call with retry ----------

    def _call_model(self, system: str, messages: List[Message]) -> AssistantTurn:
        cfg = self.config
        for attempt in range(cfg.max_retries + 1):
            try:
                return self.provider.complete(system, messages, self.registry.wire())
            except ProviderError as error:
                if not error.retryable or attempt == cfg.max_retries:
                    raise
                delay = cfg.retry_base_delay * (2 ** attempt)
                self.tracer.emit("retry", attempt=attempt + 1, delay=delay, error=str(error)[:200])
                self.sleep(delay)
        raise ProviderError("unreachable")  # pragma: no cover

    # ---------- tool execution ----------

    def _execute_calls(self, calls: List[ToolCall]) -> List[ToolResult]:
        specs = [self.registry.get(c.name) for c in calls]
        parallel = (
            self.config.parallel_reads and len(calls) > 1
            and all(s is not None and s.risk == "read" and not self.policy.needs_approval(s) for s in specs)
        )
        if not parallel:
            return [self._execute_one(c) for c in calls]
        with ThreadPoolExecutor(max_workers=self.config.max_workers) as pool:
            return list(pool.map(self._execute_one, calls))

    def _execute_one(self, call: ToolCall) -> ToolResult:
        def fail(message: str) -> ToolResult:
            self.tracer.emit("tool_result", tool=call.name, is_error=True, chars=len(message), error=message[:200])
            return ToolResult(call.id, call.name, message, is_error=True)

        spec = self.registry.get(call.name)
        if spec is None:
            self.tracer.emit("tool_call", tool=call.name, args=call.arguments)
            return fail(f"Unknown tool '{call.name}'. Available tools: {', '.join(self.registry.names())}")

        self.tracer.emit("tool_call", tool=call.name, args=call.arguments, risk=spec.risk)

        try:
            arguments = self.registry.validate(spec, call.arguments)
        except ToolArgumentError as error:
            return fail(f"Invalid arguments for {call.name}: {error}")

        pre = self.hooks.run_pre(ToolCall(call.id, call.name, arguments), spec)
        if pre.block:
            self.tracer.emit("hook_blocked", tool=call.name, reason=pre.reason)
            return fail(f"Blocked by hook: {pre.reason}")
        arguments = pre.arguments if pre.arguments is not None else arguments

        permission = self.policy.check(spec, arguments)
        if not permission.allowed:
            self.tracer.emit("permission_denied", tool=call.name, reason=permission.reason)
            return fail(f"Permission denied: {permission.reason}. Do not retry this call; choose another approach or explain what you need.")

        started = time.monotonic()
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(spec.fn, **arguments)
        try:
            output = future.result(timeout=spec.timeout)
        except FutureTimeout:
            executor.shutdown(wait=False)
            return fail(f"Tool '{call.name}' timed out after {spec.timeout:.0f}s.")
        except Exception as error:  # tool bugs and sandbox violations become model-visible errors, never crashes
            executor.shutdown(wait=False)
            return fail(f"{type(error).__name__}: {error}")
        executor.shutdown(wait=False)

        output = output if isinstance(output, str) else str(output)
        output = self.hooks.run_post(call, spec, output)
        output = _truncate(output, spec.max_output_chars)
        self.tracer.emit("tool_result", tool=call.name, is_error=False, chars=len(output),
                         ms=int((time.monotonic() - started) * 1000))
        return ToolResult(call.id, call.name, output)
