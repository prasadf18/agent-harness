"""Tool registry: turns plain Python functions into model-callable tools.

The schema is generated from type hints + the docstring, so the function is the
single source of truth (no hand-written JSON schema drifting out of date).
Arguments coming back from the model are validated and coerced before the
function ever runs, because models *will* send "3" for an int.
"""

from __future__ import annotations

import inspect
import re
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

RISKS = ("read", "write", "exec")

_PRIMITIVES = {str: "string", int: "integer", float: "number", bool: "boolean", dict: "object"}


class ToolArgumentError(Exception):
    pass


@dataclass
class ToolSpec:
    name: str
    description: str
    schema: dict
    fn: Callable[..., Any]
    risk: str = "read"  # read | write | exec — what the permission policy keys on
    timeout: float = 30.0
    max_output_chars: int = 8000
    param_types: Dict[str, Any] = field(default_factory=dict)

    def to_wire(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.schema}


def _json_type(annotation) -> dict:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Union:  # Optional[X]
        non_none = [a for a in args if a is not type(None)]
        return _json_type(non_none[0]) if non_none else {"type": "string"}
    if origin in (list, List):
        item = _json_type(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item}
    if annotation in _PRIMITIVES:
        return {"type": _PRIMITIVES[annotation]}
    return {"type": "string"}


def _parse_arg_docs(doc: str) -> Dict[str, str]:
    """Pull `name: description` lines out of a Google-style Args: block."""
    out: Dict[str, str] = {}
    match = re.search(r"Args:\s*\n(.*?)(?:\n\s*\n|\Z)", doc, re.S)
    if not match:
        return out
    for line in match.group(1).splitlines():
        m = re.match(r"\s*(\w+)\s*(?:\([^)]*\))?:\s*(.+)", line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def tool(risk: str = "read", timeout: float = 30.0, max_output_chars: int = 8000, name: Optional[str] = None):
    """Decorator: `@tool(risk="write")` on a typed, documented function."""
    if risk not in RISKS:
        raise ValueError(f"risk must be one of {RISKS}")

    def wrap(fn: Callable) -> ToolSpec:
        doc = inspect.getdoc(fn) or ""
        description = doc.split("\n\n")[0].replace("\n", " ").strip() or fn.__name__
        arg_docs = _parse_arg_docs(doc)
        hints = typing.get_type_hints(fn)
        properties, required, param_types = {}, [], {}
        for pname, param in inspect.signature(fn).parameters.items():
            annotation = hints.get(pname, str)
            prop = _json_type(annotation)
            if pname in arg_docs:
                prop["description"] = arg_docs[pname]
            properties[pname] = prop
            param_types[pname] = annotation
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        schema = {"type": "object", "properties": properties, "required": required}
        return ToolSpec(name or fn.__name__, description, schema, fn, risk, timeout, max_output_chars, param_types)

    return wrap


def _coerce(value, annotation, pname):
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Union:
        annotation = [a for a in args if a is not type(None)][0]
        origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (list, List):
        if isinstance(value, str):  # local models love returning arrays as JSON strings
            import json
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                value = [value]
        if not isinstance(value, list):
            value = [value]
        return [_coerce(v, args[0], pname) for v in value] if args else value
    if annotation is bool:
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes")
        return bool(value)
    if annotation is int:
        try:
            return int(value)
        except (TypeError, ValueError):
            raise ToolArgumentError(f"'{pname}' must be an integer, got {value!r}")
    if annotation is float:
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ToolArgumentError(f"'{pname}' must be a number, got {value!r}")
    if annotation is str:
        return value if isinstance(value, str) else str(value)
    return value


class ToolRegistry:
    def __init__(self, tools: Optional[List[ToolSpec]] = None):
        self._tools: Dict[str, ToolSpec] = {}
        for t in tools or []:
            self.register(t)

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool name: {spec.name}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return list(self._tools)

    def subset(self, names: List[str]) -> "ToolRegistry":
        """A restricted view, used to give sub-agents only the tools they need."""
        return ToolRegistry([self._tools[n] for n in names if n in self._tools])

    def wire(self) -> List[dict]:
        return [t.to_wire() for t in self._tools.values()]

    def validate(self, spec: ToolSpec, arguments: dict) -> dict:
        if not isinstance(arguments, dict):
            raise ToolArgumentError("arguments must be an object")
        unknown = set(arguments) - set(spec.schema["properties"])
        if unknown:
            raise ToolArgumentError(
                f"Unknown argument(s): {', '.join(sorted(unknown))}. Valid: {', '.join(spec.schema['properties']) or 'none'}")
        missing = [r for r in spec.schema["required"] if r not in arguments]
        if missing:
            raise ToolArgumentError(f"Missing required argument(s): {', '.join(missing)}")
        return {k: _coerce(v, spec.param_types[k], k) for k, v in arguments.items()}

    def __len__(self):
        return len(self._tools)
