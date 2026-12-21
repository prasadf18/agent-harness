"""Command line: run an agent task, run the eval suite, or inspect a trace."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .evals import default_scenarios, format_report, run_all, run_scenario
from .factory import build_harness
from .loop import HarnessConfig
from .permissions import Decision, PermissionPolicy
from .providers import make_provider
from .tracing import load_trace, summarize_trace


def _interactive_approver(policy: PermissionPolicy):
    def approve(spec, arguments) -> bool:
        shown = ", ".join(f"{k}={str(v)[:60]!r}" for k, v in arguments.items())
        answer = input(f"\n  [{spec.risk}] {spec.name}({shown})\n  allow? [y]es / [n]o / [a]lways this tool: ").strip().lower()
        if answer.startswith("a"):
            policy.always_allow(spec.name)
            return True
        return answer.startswith("y")
    return approve


def cmd_run(args) -> int:
    provider = make_provider(args.provider, args.model)
    if args.yes:
        policy = PermissionPolicy.allow_all()
    elif args.read_only:
        policy = PermissionPolicy.read_only()
    else:
        policy = PermissionPolicy()
        policy.approver = _interactive_approver(policy)

    config = HarnessConfig(max_turns=args.max_turns, max_total_tokens=args.max_tokens, max_seconds=args.max_seconds)
    harness = build_harness(
        provider, Path(args.workspace), policy=policy, config=config,
        trace_path=Path(args.trace) if args.trace else None,
        memory_path=Path(args.memory) if args.memory else None,
    )
    result = harness.run(args.task)
    print(f"\n{result.final_text}\n")
    print(f"[{result.stop_reason}] {result.turns} turn(s), {result.usage.input_tokens}+{result.usage.output_tokens} tokens")
    if args.trace:
        print(summarize_trace(harness.tracer.events))
    return 0 if result.ok else 1


def cmd_eval(args) -> int:
    scenarios = default_scenarios()
    if args.provider == "mock":
        results = run_all(scenarios)
    else:
        provider = make_provider(args.provider, args.model)
        results = [run_scenario(s, lambda _s: provider) for s in scenarios]
    print(format_report(results))
    return 0 if all(r.passed for r in results) else 1


def cmd_trace(args) -> int:
    events = load_trace(Path(args.file))
    print(summarize_trace(events))
    if args.verbose:
        print()
        for e in events:
            extra = {k: v for k, v in e.items() if k not in ("t", "run", "kind", "parent")}
            print(f"{e['t']:>7.2f}s  {e['run']}  {e['kind']:<18} {str(extra)[:150]}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="harness", description="A small but complete agent harness.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run an agent on a task")
    run.add_argument("task")
    run.add_argument("--provider", choices=["ollama", "anthropic"], default="ollama")
    run.add_argument("--model", default=None)
    run.add_argument("--workspace", default="./workspace")
    run.add_argument("--trace", default=None, help="Write a JSONL trace to this path")
    run.add_argument("--memory", default=None, help="Path of a persistent memory JSON file")
    run.add_argument("--yes", action="store_true", help="Auto-approve every tool call (use with care)")
    run.add_argument("--read-only", action="store_true", help="Deny write and exec tools outright")
    run.add_argument("--max-turns", type=int, default=20)
    run.add_argument("--max-tokens", type=int, default=200_000)
    run.add_argument("--max-seconds", type=float, default=300.0)
    run.set_defaults(func=cmd_run)

    ev = sub.add_parser("eval", help="Run the scenario suite (mock provider by default)")
    ev.add_argument("--provider", choices=["mock", "ollama", "anthropic"], default="mock")
    ev.add_argument("--model", default=None)
    ev.set_defaults(func=cmd_eval)

    tr = sub.add_parser("trace", help="Summarize a JSONL trace")
    tr.add_argument("file")
    tr.add_argument("-v", "--verbose", action="store_true")
    tr.set_defaults(func=cmd_trace)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
