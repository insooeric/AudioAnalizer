"""Test-wide guards.

`no_network` blocks socket creation for the duration of a test. The pipeline must
never open a connection at runtime (zero-cost, local-only requirement), so the
end-to-end test runs under it.

`_restore_environ` (autouse) undoes what a test wrote to os.environ: Config.apply_env()
sets HF_HUB_OFFLINE, HF_HOME and friends process-wide, which would otherwise leak into
the tests that run after it.
"""

from __future__ import annotations

import os
import socket

import pytest


@pytest.fixture(autouse=True)
def _restore_environ():
    saved = dict(os.environ)
    yield
    if dict(os.environ) != saved:
        os.environ.clear()
        os.environ.update(saved)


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
