from agent_harness import ContextManager
from agent_harness.context import SUMMARY_MARKER, total_tokens
from agent_harness.messages import Message, ToolCall, ToolResult
from agent_harness.providers import MockProvider, say
from agent_harness.tracing import Tracer


def build_history(turns: int, result_chars: int = 2000):
    msgs = [Message("user", "original task", pinned=True)]
    for i in range(turns):
        cid = f"c{i}"
        msgs.append(Message("assistant", "", tool_calls=[ToolCall(cid, "read_file", {"path": f"f{i}"})]))
        msgs.append(Message("tool", tool_results=[ToolResult(cid, "read_file", "x" * result_chars)]))
    return msgs


def assert_pairs_intact(msgs):
    for i, m in enumerate(msgs):
        if m.role == "assistant" and m.tool_calls:
            nxt = msgs[i + 1]
            assert nxt.role == "tool"
            assert [r.call_id for r in nxt.tool_results] == [c.id for c in m.tool_calls]
        if m.role == "tool":
            assert msgs[i - 1].role == "assistant" and msgs[i - 1].tool_calls


def test_no_compaction_under_soft_limit():
    cm = ContextManager(max_tokens=100_000)
    msgs = build_history(3, 100)
    assert cm.prepare(msgs, "sys") is msgs


def test_microcompaction_stubs_old_results_only():
    cm = ContextManager(max_tokens=6000, keep_recent=4)
    tracer = Tracer()
    msgs = build_history(8, 2000)  # ~4000 tokens of tool output
    out = cm.prepare(msgs, "sys", tracer)
    old = [r.content for m in out[:-4] if m.role == "tool" for r in m.tool_results]
    recent = [r.content for m in out[-4:] if m.role == "tool" for r in m.tool_results]
    assert all(c.startswith("[elided") for c in old)
    assert all(len(c) == 2000 for c in recent)
    assert tracer.of_kind("compaction")[0]["stage"] == "micro"
    assert_pairs_intact(out)


def test_microcompaction_is_idempotent():
    cm = ContextManager(max_tokens=6000, keep_recent=4)
    once = cm.prepare(build_history(8, 2000), "sys")
    twice = cm.prepare(once, "sys")
    assert [r.content for m in once if m.role == "tool" for r in m.tool_results] == \
           [r.content for m in twice if m.role == "tool" for r in m.tool_results]


def test_summary_stage_folds_middle_keeps_task_and_tail():
    summarizer = MockProvider([say("Read f0..f5; nothing notable.")])
    cm = ContextManager(max_tokens=1500, keep_recent=4, stub_threshold_chars=10_000, summarizer=summarizer)
    tracer = Tracer()
    msgs = build_history(10, 1500)
    out = cm.prepare(msgs, "sys", tracer)
    assert out[0].text.startswith("original task") and SUMMARY_MARKER in out[0].text
    assert "Read f0..f5" in out[0].text and out[0].pinned
    assert out[1].role == "assistant"            # alternation preserved
    assert out[-4:] == msgs[-4:]                 # recent tail untouched
    assert len(out) < len(msgs)
    assert_pairs_intact(out)
    assert any(e["stage"] == "summary" for e in tracer.of_kind("compaction"))


def test_summarizer_failure_falls_back_to_deterministic_summary():
    class Broken:
        name = "broken"
        def complete(self, *a, **k):
            raise RuntimeError("model down")

    cm = ContextManager(max_tokens=1500, keep_recent=4, stub_threshold_chars=10_000, summarizer=Broken())
    out = cm.prepare(build_history(10, 1500), "sys")
    assert "(auto-summary)" in out[0].text and "read_file" in out[0].text


def test_repeated_compaction_accumulates_one_summary_block():
    cm = ContextManager(max_tokens=1500, keep_recent=4, stub_threshold_chars=10_000)
    out = cm.prepare(build_history(10, 1500), "sys")
    out = out + build_history(10, 1500)[1:]
    out = cm.prepare(out, "sys")
    assert out[0].text.count(SUMMARY_MARKER) == 1


def test_total_tokens_shrinks_after_compaction():
    cm = ContextManager(max_tokens=3000, keep_recent=4)
    msgs = build_history(12, 2000)
    assert total_tokens(cm.prepare(msgs, "sys")) < total_tokens(msgs) / 2
