# agent-harness

A small but complete **agent harness** in plain Python (no framework, zero runtime dependencies).

The model decides *what to try*. The harness decides *what is allowed to happen*, how long it can
go on, what it remembers, and how you find out what went wrong. This repo is that second half,
built from scratch so every piece is readable.

```
            ┌─────────────────────────── harness ───────────────────────────┐
 task ───►  │ context manager ──► provider ──► tool calls                   │
            │   (compaction)      (any LLM)       │                         │
            │        ▲                            ▼                         │
            │        │          validate ► pre-hooks ► permissions ► execute│
            │        │                            │       ► post-hooks ► cap │
            │        └──────────── results ◄──────┘                         │
            │   budgets · retries · loop detection · tracing · sub-agents   │
            └───────────────────────────────────────────────────────────────┘
```

## What's in it

| Piece | File | What it does |
|---|---|---|
| Loop | `loop.py` | model → tools → results, with turn/token/time budgets, retry+backoff, loop detection, cancel |
| Tool registry | `tools/registry.py` | JSON schema generated from type hints + docstrings; argument validation and coercion |
| Sandboxed tools | `tools/fs.py` | list/read/grep/write/edit files and an allow-listed `run_command`, all confined to a workspace |
| Permissions | `permissions.py` | allow / ask / deny by tool risk (read, write, exec); headless runs can't self-escalate |
| Hooks | `hooks.py` | deterministic pre/post tool code: block, rewrite args, redact secrets |
| Context manager | `context.py` | micro-compaction of old tool output, then summarization, never splitting call/result pairs |
| Memory | `memory.py` | persistent notes the agent can write/search, injected into the next run's prompt |
| Sub-agents | `subagents.py` | `delegate` tool: fresh context, restricted tools, shared budget and policy |
| Tracing | `tracing.py` | every decision as one JSON line; `harness trace` summarizes a run |
| Evals | `evals.py` | outcome-based scenarios; deterministic with the mock provider, or point at a real model |
| Providers | `providers/` | Ollama (fully local), Anthropic, and a scripted mock for tests |

## Quick start

```powershell
pip install -e ".[dev]"          # add ".[anthropic]" to use Claude
pytest                           # 41 tests, no model or network needed

# fully local, via Ollama
ollama pull llama3.2
harness run "List the files, read notes.txt and write summary.txt" --workspace ./workspace --trace run.trace.jsonl

harness trace run.trace.jsonl -v # what exactly happened?
harness eval                     # deterministic scenario suite (mock model)
harness eval --provider ollama   # same scenarios against a real model
```

By default write/exec tools prompt you (`y` / `n` / `a`lways). Use `--read-only` to deny them, or
`--yes` to approve everything.

## Writing your own tool

```python
from agent_harness import tool

@tool(risk="write")
def send_note(channel: str, text: str) -> str:
    """Post a short note to a channel.

    Args:
        channel: Channel name.
        text: Message body.
    """
    ...
```

The schema the model sees is generated from that signature and docstring. Register it with
`harness.registry.register(send_note)`.

## Design notes

There is a long write-up of how and why each piece works in
[`docs/blog/building-an-agent-harness.md`](docs/blog/building-an-agent-harness.md).

## Known limits

- Token counting is a ~4 chars/token estimate (provider-reported usage is what budgets use).
- A timed-out tool's thread cannot be force-killed in Python; the harness stops waiting and reports the timeout.
- `run_command` is allow-listed, not containerized. For untrusted workloads run the whole harness in a container or VM.
- No streaming output yet.

MIT licensed.
