import time

from agent_harness import HarnessConfig, Hooks, PermissionPolicy, PreResult, ToolRegistry, tool
from agent_harness.hooks import redact_secrets
from agent_harness.messages import ProviderError
from agent_harness.providers import MockProvider, call, say
from agent_harness.subagents import make_delegate_tool
from agent_harness.factory import WORKER_TOOLS


def tool_errors(result):
    return [r for m in result.messages for r in m.tool_results if r.is_error]


def test_basic_tool_round_trip(make, ws):
    p = MockProvider([call(("write_file", {"path": "a.txt", "content": "hi"})), say("done")])
    result = make(p).run("write a file")
    assert result.ok and result.turns == 2
    assert (ws / "a.txt").read_text() == "hi"
    # the second model call must have seen the tool result paired with the call
    last = p.seen[1][-1]
    assert last.role == "tool" and last.tool_results[0].content.startswith("Created")


def test_unknown_tool_and_bad_args_are_model_visible_errors(make):
    p = MockProvider([call(("nope", {})), call(("read_file", {})), say("ok")])
    result = make(p).run("x")
    errs = tool_errors(result)
    assert "Unknown tool 'nope'" in errs[0].content
    assert "Missing required" in errs[1].content
    assert result.ok


def test_sandbox_escape_is_an_error_not_a_crash(make, ws):
    (ws.parent / "secret.txt").write_text("TOPSECRET")
    p = MockProvider([call(("read_file", {"path": "../secret.txt"})), say("blocked")])
    result = make(p).run("x")
    assert "outside the workspace" in tool_errors(result)[0].content
    assert all("TOPSECRET" not in r.content for m in result.messages for r in m.tool_results)


def test_permission_denied_headless_and_read_only(make, ws):
    p = MockProvider([call(("write_file", {"path": "a", "content": "x"})), say("ok")])
    result = make(p, policy=PermissionPolicy()).run("x")  # write -> ASK, no approver -> deny
    assert "needs approval" in tool_errors(result)[0].content
    assert not (ws / "a").exists()


def test_approver_can_allow_and_always(make, ws):
    asked = []
    policy = PermissionPolicy()
    policy.approver = lambda spec, args: (asked.append(spec.name), policy.always_allow(spec.name), True)[2]
    p = MockProvider([call(("write_file", {"path": "a", "content": "1"})),
                      call(("write_file", {"path": "b", "content": "2"})), say("ok")])
    make(p, policy=policy).run("x")
    assert asked == ["write_file"]  # second write skipped the prompt
    assert (ws / "a").exists() and (ws / "b").exists()


def test_pre_hook_blocks_protected_paths(make, ws):
    p = MockProvider([call(("write_file", {"path": ".env", "content": "KEY=1"})), say("ok")])
    result = make(p).run("x")
    assert "Blocked by hook" in tool_errors(result)[0].content
    assert not (ws / ".env").exists()


def test_pre_hook_can_rewrite_arguments(ws):
    from agent_harness import build_harness
    p = MockProvider([call(("write_file", {"path": "a.txt", "content": "x"})), say("ok")])
    h = build_harness(p, ws, policy=PermissionPolicy.allow_all(), enable_delegate=False)
    h.hooks.add_pre(lambda c, s: PreResult(arguments={**c.arguments, "content": "rewritten"}) if s.name == "write_file" else None)
    h.run("x")
    assert (ws / "a.txt").read_text() == "rewritten"


def test_post_hook_redacts_secrets(make, ws):
    (ws / "cfg.txt").write_text("db_password = hunter2hunter2\nname = app")
    p = MockProvider([call(("read_file", {"path": "cfg.txt"})), say("ok")])
    result = make(p).run("x")
    out = result.messages[2].tool_results[0].content
    assert "hunter2" not in out and "[REDACTED]" in out and "name = app" in out


def test_retry_with_backoff_then_success(make):
    delays = []
    p = MockProvider([ProviderError("rate limited", retryable=True), ProviderError("again", retryable=True), say("finally")])
    h = make(p, sleep=delays.append)
    result = h.run("x")
    assert result.ok and result.final_text == "finally"
    assert delays == [0.5, 1.0]


def test_non_retryable_provider_error_ends_run_cleanly(make):
    result = make(MockProvider([ProviderError("bad key", retryable=False)])).run("x")
    assert result.stop_reason == "provider_error" and "bad key" in result.final_text


def test_retries_exhausted(make):
    p = MockProvider([ProviderError("down", retryable=True)] * 10)
    result = make(p, config=HarnessConfig(max_retries=2)).run("x")
    assert result.stop_reason == "provider_error" and p.calls == 3


def test_loop_detection_warns_then_aborts(make, ws):
    same = call(("read_file", {"path": "missing.txt"}))
    p = MockProvider([same], repeat_last=True)
    result = make(p).run("x")
    assert result.stop_reason == "loop_detected"
    assert any("exact call" in r.content for m in result.messages for r in m.tool_results)


def test_turn_and_token_budgets(make):
    p = MockProvider([call(("list_dir", {"path": str(i)})) for i in range(50)])
    assert make(p, config=HarnessConfig(max_turns=3)).run("x").stop_reason == "max_turns"
    p2 = MockProvider([call(("list_dir", {"path": str(i)}), tokens=500) for i in range(50)])
    assert make(p2, config=HarnessConfig(max_total_tokens=1500)).run("x").stop_reason == "budget_exceeded"


def test_wall_clock_timeout(make):
    p = MockProvider([call(("list_dir", {}))], repeat_last=True)
    result = make(p, config=HarnessConfig(max_seconds=-1)).run("x")
    assert result.stop_reason == "timeout"


def test_cancel(make):
    h = make(MockProvider([say("never")]))
    h.cancel()
    assert h.run("x").stop_reason == "cancelled"


def test_tool_timeout_and_crash_do_not_kill_the_run(ws):
    from agent_harness import build_harness

    @tool(timeout=0.2)
    def slow() -> str:
        """Sleeps."""
        time.sleep(2)
        return "late"

    @tool()
    def boom() -> str:
        """Explodes."""
        raise RuntimeError("kaput")

    p = MockProvider([call(("slow", {}), ("boom", {})), say("recovered")])
    h = build_harness(p, ws, policy=PermissionPolicy.allow_all(), enable_delegate=False)
    h.registry.register(slow)
    h.registry.register(boom)
    result = h.run("x")
    errs = tool_errors(result)
    assert "timed out" in errs[0].content and "RuntimeError: kaput" in errs[1].content
    assert result.ok


def test_parallel_read_calls_run_concurrently(ws):
    from agent_harness import build_harness

    @tool(timeout=5)
    def nap(n: int) -> str:
        """Sleeps a bit."""
        time.sleep(0.3)
        return f"nap{n}"

    p = MockProvider([call(("nap", {"n": 1}), ("nap", {"n": 2}), ("nap", {"n": 3})), say("done")])
    h = build_harness(p, ws, policy=PermissionPolicy.allow_all(), enable_delegate=False)
    h.registry.register(nap)
    started = time.monotonic()
    result = h.run("x")
    elapsed = time.monotonic() - started
    assert elapsed < 0.8  # sequential would be ~0.9s
    assert [r.content for r in result.messages[2].tool_results] == ["nap1", "nap2", "nap3"]  # order preserved


def test_output_truncation(make, ws):
    (ws / "big.txt").write_text("\n".join(f"line {i}" for i in range(5000)))
    p = MockProvider([call(("read_file", {"path": "big.txt", "max_lines": 5000})), say("ok")])
    out = make(p).run("x").messages[2].tool_results[0].content
    assert len(out) < 8300 and "truncated" in out


def test_subagent_isolation_and_budget_rollup(ws):
    from agent_harness import build_harness

    (ws / "f.txt").write_text("child saw this")
    # call order: parent -> delegate, child -> read_file, child -> answer, parent -> final
    p = MockProvider([
        call(("delegate", {"task": "read f.txt and report"}), tokens=100),
        call(("read_file", {"path": "f.txt"}), tokens=50),
        say("f.txt says: child saw this", tokens=50),
        say("The helper reports it says child saw this.", tokens=100),
    ])
    h = build_harness(p, ws, policy=PermissionPolicy.allow_all(), enable_delegate=True)
    result = h.run("delegate the reading")
    assert result.ok
    # parent transcript holds only the child's final answer, not the child's read_file noise
    delegate_result = result.messages[2].tool_results[0].content
    assert "child saw this" in delegate_result and "sub-agent finished" in delegate_result
    assert not any(r.name == "read_file" for m in result.messages for r in m.tool_results)
    # child usage is charged to the parent: (100+100) + (50+50) + (50+50) + (100+100) = 600
    assert result.usage.total == 600
    # and the trace shows a child run linked to its parent
    assert any(e.get("parent") == h.tracer.run_id for e in h.tracer.events)


def test_subagent_cannot_delegate_or_write(ws):
    from agent_harness import build_harness
    p = MockProvider([
        call(("delegate", {"task": "try to write"})),
        call(("write_file", {"path": "x", "content": "y"}), ("delegate", {"task": "recurse"})),
        say("child done"),
        say("parent done"),
    ])
    h = build_harness(p, ws, policy=PermissionPolicy.allow_all(), enable_delegate=True)
    result = h.run("x")
    assert result.ok and not (ws / "x").exists()
    child_msgs = p.seen[2]  # what the child saw after its tool calls
    errors = [r.content for m in child_msgs for r in m.tool_results]
    assert all("Unknown tool" in e for e in errors)
