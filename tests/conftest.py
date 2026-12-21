import pytest

from agent_harness import HarnessConfig, PermissionPolicy, build_harness


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "workspace"
    w.mkdir()
    return w


@pytest.fixture
def make(ws):
    """make(provider, **overrides) -> Harness with instant sleeps and allow-all policy by default."""

    def _make(provider, policy=None, **kwargs):
        kwargs.setdefault("sleep", lambda s: None)
        kwargs.setdefault("enable_delegate", False)
        return build_harness(provider, ws, policy=policy or PermissionPolicy.allow_all(), **kwargs)

    return _make
