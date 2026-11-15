"""Test-wide guards.

`no_network` blocks socket creation for the duration of a test. The pipeline must
never open a connection at runtime (zero-cost, local-only requirement), so the
end-to-end test runs under it.

`_restore_environ` (autouse, per test and per module) undoes what a test wrote to os.environ: Config.apply_env()
sets HF_HUB_OFFLINE, HF_HOME and friends process-wide, which would otherwise leak into
the tests that run after it.
"""

from __future__ import annotations

import os
import socket

import pytest


def _restored_environ():
    saved = dict(os.environ)
    yield
    if dict(os.environ) != saved:
        os.environ.clear()
        os.environ.update(saved)


# Per module too: a module-scoped fixture (test_e2e_model_free runs the pipeline once per
# module) is set up before the per-test guard saves os.environ; autouse fixtures of a scope
# run before the other fixtures of that scope, so this one saves it first.
_restore_environ_module = pytest.fixture(autouse=True, scope="module")(_restored_environ)
_restore_environ = pytest.fixture(autouse=True)(_restored_environ)


class _NetworkBlocked(RuntimeError):
    pass


@pytest.fixture
def no_network(monkeypatch):
    real_socket = socket.socket

    def guard(*args, **kwargs):
        raise _NetworkBlocked("network access attempted during analysis")

    monkeypatch.setattr(socket, "socket", guard)
    monkeypatch.setattr(socket, "create_connection", guard)
    yield
    monkeypatch.setattr(socket, "socket", real_socket)
