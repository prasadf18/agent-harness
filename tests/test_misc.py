from agent_harness import Memory, build_harness, PermissionPolicy
from agent_harness.cli import main
from agent_harness.evals import default_scenarios, format_report, run_all
from agent_harness.providers import MockProvider, call, say
from agent_harness.tracing import load_trace, summarize_trace


def test_memory_persists_and_is_injected_into_next_run(ws, tmp_path):
    mem_path = tmp_path / "mem.json"
    p1 = MockProvider([call(("remember", {"key": "lang", "note": "user prefers Marathi"})), say("saved")])
    build_harness(p1, ws, policy=PermissionPolicy.allow_all(), memory_path=mem_path, enable_delegate=False).run("remember it")

    seen_systems = []
    p2 = MockProvider([lambda system, messages, tools: (seen_systems.append(system), say("hi"))[1]])
    build_harness(p2, ws, policy=PermissionPolicy.allow_all(), memory_path=mem_path, enable_delegate=False).run("hello")
    assert "user prefers Marathi" in seen_systems[0]
    assert Memory(mem_path).search("marathi") == ["lang: user prefers Marathi"]


def test_trace_file_round_trip(ws, tmp_path):
    trace = tmp_path / "run.trace.jsonl"
    p = MockProvider([call(("list_dir", {})), say("ok")])
    h = build_harness(p, ws, policy=PermissionPolicy.allow_all(), trace_path=trace, enable_delegate=False)
    h.run("x")
    events = load_trace(trace)
    kinds = [e["kind"] for e in events]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end" and "tool_call" in kinds
    assert "tool calls: 1 -> list_dirx1" in summarize_trace(events)


def test_eval_suite_passes_with_mock_provider():
    results = run_all(default_scenarios())
    assert all(r.passed for r in results), format_report(results)


def test_eval_detects_a_failing_outcome():
    from agent_harness.evals import Scenario, run_scenario
    bad = Scenario("bad", "write a file", script=lambda: [say("I did it, trust me.")],
                   checks=[lambda r, ws: None if (ws / "out.txt").exists() else "out.txt missing"])
    r = run_scenario(bad, lambda s: MockProvider(s.script()))
    assert not r.passed and r.failures == ["out.txt missing"]


def test_cli_eval_and_trace(tmp_path, capsys):
    assert main(["eval"]) == 0
    assert "scenarios passed" in capsys.readouterr().out
    trace = tmp_path / "t.jsonl"
    trace.write_text('{"t":0.0,"run":"a","kind":"run_start"}\n{"t":0.1,"run":"a","kind":"run_end","stop_reason":"end_turn","turns":1}\n')
    assert main(["trace", str(trace)]) == 0
    assert "stop_reason=end_turn" in capsys.readouterr().out
