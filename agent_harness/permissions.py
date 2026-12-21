"""Permission policy: the gate between "the model asked" and "it happened".

Decisions are keyed by tool risk (read/write/exec), with per-tool overrides.
ASK delegates to an approver callback; with no approver the answer is deny, so
a headless run can never silently escalate itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, Optional, Set

from .tools.registry import ToolSpec


class Decision(str, Enum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


Approver = Callable[[ToolSpec, dict], bool]


@dataclass
class PermissionResult:
    allowed: bool
    reason: str


class PermissionPolicy:
    def __init__(
        self,
        by_risk: Optional[Dict[str, Decision]] = None,
        overrides: Optional[Dict[str, Decision]] = None,
        approver: Optional[Approver] = None,
    ):
        self.by_risk = {"read": Decision.ALLOW, "write": Decision.ASK, "exec": Decision.ASK}
        self.by_risk.update(by_risk or {})
        self.overrides = overrides or {}
        self.approver = approver
        self._always: Set[str] = set()  # tools the human approved for the rest of the session

    @classmethod
    def allow_all(cls) -> "PermissionPolicy":
        return cls(by_risk={r: Decision.ALLOW for r in ("read", "write", "exec")})

    @classmethod
    def read_only(cls) -> "PermissionPolicy":
        return cls(by_risk={"write": Decision.DENY, "exec": Decision.DENY})

    def always_allow(self, tool_name: str) -> None:
        self._always.add(tool_name)

    def needs_approval(self, spec: ToolSpec) -> bool:
        decision = self.overrides.get(spec.name, self.by_risk.get(spec.risk, Decision.ASK))
        return decision is Decision.ASK and spec.name not in self._always

    def check(self, spec: ToolSpec, arguments: dict) -> PermissionResult:
        decision = self.overrides.get(spec.name, self.by_risk.get(spec.risk, Decision.ASK))
        if decision is Decision.ALLOW or spec.name in self._always:
            return PermissionResult(True, "policy allows")
        if decision is Decision.DENY:
            return PermissionResult(False, f"policy denies '{spec.name}' ({spec.risk} tools are not permitted in this run)")
        if self.approver is None:
            return PermissionResult(False, f"'{spec.name}' needs approval and no approver is attached (headless run)")
        approved = self.approver(spec, arguments)
        return PermissionResult(approved, "approved by user" if approved else "declined by user")
