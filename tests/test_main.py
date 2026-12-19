"""Cover ttfluid.__main__: flush stdio and exit via os._exit with cli.main's return code."""
import os
import runpy
import sys

import ttfluid.cli


def _run_main_with(monkeypatch, return_value):
    events = []

    def fake_main():
        events.append("main")
        return return_value

    class _Stream:
        def __init__(self, name):
            self.name = name

        def flush(self):
            events.append(f"flush:{self.name}")

    def fake_exit(code):
        events.append(("exit", code))

    monkeypatch.setattr(ttfluid.cli, "main", fake_main)
    monkeypatch.setattr(sys, "stdout", _Stream("stdout"))
    monkeypatch.setattr(sys, "stderr", _Stream("stderr"))
    monkeypatch.setattr(os, "_exit", fake_exit)
    runpy.run_module("ttfluid.__main__", run_name="__main__")
    return events


def test_main_flushes_and_exits_with_rc(monkeypatch):
    events = _run_main_with(monkeypatch, 7)
    assert events == ["main", "flush:stdout", "flush:stderr", ("exit", 7)]


def test_main_non_int_rc_exits_zero(monkeypatch):
    events = _run_main_with(monkeypatch, None)
    assert events == ["main", "flush:stdout", "flush:stderr", ("exit", 0)]
