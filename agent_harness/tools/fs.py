"""Workspace-sandboxed filesystem and command tools.

Every path goes through `resolve_in_workspace`, which is the one place that
decides whether a path is allowed. Prompt instructions are not a security
boundary; this check is.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import List, Optional

from .registry import ToolSpec, tool


class SandboxError(Exception):
    pass


def resolve_in_workspace(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    root = root.resolve()
    if candidate != root and root not in candidate.parents:
        raise SandboxError(f"Path '{relative}' is outside the workspace")
    return candidate


ALLOWED_COMMANDS = {"python", "python3", "git", "pytest", "ls", "dir", "echo", "cat", "type"}
GIT_READ_ONLY = {"status", "log", "diff", "show", "branch"}


def make_fs_tools(workspace: Path) -> List[ToolSpec]:
    workspace = Path(workspace).resolve()

    @tool(risk="read")
    def list_dir(path: str = ".") -> str:
        """List files and folders in a workspace directory.

        Args:
            path: Directory relative to the workspace root.
        """
        target = resolve_in_workspace(workspace, path)
        if not target.is_dir():
            return f"Not a directory: {path}"
        entries = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        return "\n".join(f"{e.name}{'/' if e.is_dir() else ''}" for e in entries if e.name != ".git") or "(empty)"

    @tool(risk="read")
    def read_file(path: str, start_line: int = 1, max_lines: int = 200) -> str:
        """Read a text file from the workspace, with line numbers.

        Args:
            path: File path relative to the workspace root.
            start_line: First line to return (1-based).
            max_lines: Maximum number of lines to return.
        """
        target = resolve_in_workspace(workspace, path)
        if not target.is_file():
            return f"File not found: {path}"
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        chunk = lines[start_line - 1:start_line - 1 + max_lines]
        body = "\n".join(f"{i}: {line}" for i, line in enumerate(chunk, start_line))
        more = len(lines) - (start_line - 1 + len(chunk))
        return body + (f"\n... {more} more line(s); call again with start_line={start_line + len(chunk)}" if more > 0 else "")

    @tool(risk="read")
    def grep(pattern: str, path: str = ".", max_matches: int = 50) -> str:
        """Search files under a directory for a regular expression.

        Args:
            pattern: Regular expression to look for.
            path: Directory or file relative to the workspace root.
            max_matches: Stop after this many matching lines.
        """
        target = resolve_in_workspace(workspace, path)
        try:
            regex = re.compile(pattern)
        except re.error as error:
            return f"Invalid regex: {error}"
        files = [target] if target.is_file() else [p for p in target.rglob("*") if p.is_file() and ".git" not in p.parts]
        hits = []
        for f in files:
            try:
                for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                    if regex.search(line):
                        hits.append(f"{f.relative_to(workspace)}:{n}: {line.strip()[:160]}")
                        if len(hits) >= max_matches:
                            return "\n".join(hits) + f"\n(stopped at {max_matches} matches)"
            except (UnicodeDecodeError, OSError):
                continue
        return "\n".join(hits) or "No matches."

    @tool(risk="write")
    def write_file(path: str, content: str) -> str:
        """Create or overwrite a text file in the workspace.

        Args:
            path: File path relative to the workspace root.
            content: Full new contents of the file.
        """
        target = resolve_in_workspace(workspace, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        existed = target.exists()
        target.write_text(content, encoding="utf-8")
        return f"{'Overwrote' if existed else 'Created'} {path} ({len(content)} chars)"

    @tool(risk="write")
    def edit_file(path: str, old: str, new: str) -> str:
        """Replace one exact occurrence of a string in a file. Fails if it is missing or ambiguous.

        Args:
            path: File path relative to the workspace root.
            old: Exact text to replace; must appear exactly once.
            new: Replacement text.
        """
        target = resolve_in_workspace(workspace, path)
        if not target.is_file():
            return f"File not found: {path}"
        text = target.read_text(encoding="utf-8")
        count = text.count(old)
        if count != 1:
            return f"Edit refused: 'old' matched {count} times (needs exactly 1). Add surrounding context to make it unique."
        target.write_text(text.replace(old, new), encoding="utf-8")
        return f"Edited {path}"

    @tool(risk="exec", timeout=60.0)
    def run_command(command: List[str]) -> str:
        """Run an allow-listed command (no shell) inside the workspace and return its output.

        Args:
            command: Program and arguments as a list, e.g. ["python", "script.py"].
        """
        if not command:
            return "Empty command."
        program = Path(command[0]).name.lower().removesuffix(".exe")
        if program not in ALLOWED_COMMANDS:
            return f"Command '{program}' is not allowed. Allowed: {', '.join(sorted(ALLOWED_COMMANDS))}"
        if program == "git" and (len(command) < 2 or command[1] not in GIT_READ_ONLY):
            return f"Only read-only git subcommands are allowed: {', '.join(sorted(GIT_READ_ONLY))}"
        try:
            done = subprocess.run(command, cwd=workspace, capture_output=True, text=True, timeout=50)
        except FileNotFoundError:
            return f"Program not found: {program}"
        except subprocess.TimeoutExpired:
            return "Command timed out after 50s."
        out = (done.stdout or "") + (f"\n[stderr]\n{done.stderr}" if done.stderr.strip() else "")
        return f"[exit {done.returncode}]\n{out.strip()}"

    return [list_dir, read_file, grep, write_file, edit_file, run_command]
