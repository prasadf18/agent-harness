import pytest

from agent_harness.tools import ToolArgumentError, ToolRegistry, tool


@tool(risk="write")
def demo(path: str, count: int = 3, tags: list = None, verbose: bool = False) -> str:
    """Do a demo thing.

    Args:
        path: Where to do it.
        count: How many times.
    """
    return "ok"


def test_schema_from_signature_and_docstring():
    schema = demo.schema
    assert demo.description == "Do a demo thing."
    assert schema["required"] == ["path"]
    assert schema["properties"]["count"] == {"type": "integer", "description": "How many times."}
    assert schema["properties"]["path"]["description"] == "Where to do it."
    assert demo.risk == "write"


def test_validation_coerces_model_sloppiness():
    reg = ToolRegistry([demo])
    assert reg.validate(demo, {"path": "a", "count": "7", "verbose": "true"}) == {"path": "a", "count": 7, "verbose": True}


def test_validation_rejects_bad_calls():
    reg = ToolRegistry([demo])
    with pytest.raises(ToolArgumentError, match="Missing"):
        reg.validate(demo, {})
    with pytest.raises(ToolArgumentError, match="Unknown argument"):
        reg.validate(demo, {"path": "a", "bogus": 1})
    with pytest.raises(ToolArgumentError, match="integer"):
        reg.validate(demo, {"path": "a", "count": "lots"})


def test_list_argument_given_as_json_string():
    from agent_harness.tools import make_fs_tools
    import tempfile, pathlib

    specs = {s.name: s for s in make_fs_tools(pathlib.Path(tempfile.mkdtemp()))}
    reg = ToolRegistry(list(specs.values()))
    out = reg.validate(specs["run_command"], {"command": '["python", "--version"]'})
    assert out["command"] == ["python", "--version"]


def test_duplicate_names_rejected_and_subset():
    reg = ToolRegistry([demo])
    with pytest.raises(ValueError):
        reg.register(demo)
    assert reg.subset(["demo", "nope"]).names() == ["demo"]
