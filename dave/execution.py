"""Transport-independent hooks for one turn. Standalone clients run synchronously."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Event
from typing import Callable


class Stopped(BaseException):
    """Unwind to the turn journal, including through handlers for tool errors."""


@dataclass
class Execution:
    stop: Event
    publish: Callable
    inference: Callable
    job_id: str | None = None


_current = ContextVar("execution", default=None)


@contextmanager
def attached(execution):
    token = _current.set(execution)
    try:
        yield
    finally:
        _current.reset(token)


def active():
    return _current.get() is not None


def job_id():
    current = _current.get()
    return current.job_id if current else None


def check():
    current = _current.get()
    if current and current.stop.is_set():
        raise Stopped


def emit(event, **fields):
    current = _current.get()
    if current:
        current.publish(event, fields)


@contextmanager
def operation(kind, **fields):
    """Pair start and finish events even on refusal, cancellation or an exception."""
    check()
    emit(kind + ".started", **fields)
    result = {"ok": True}
    try:
        yield result
    except BaseException:
        result["ok"] = False
        raise
    finally:
        emit(kind + ".finished", **fields, **result)


def predict(backend, *args, **kwargs):
    current = _current.get()
    if not current:
        return backend(*args, **kwargs)
    with operation("model") as status:
        result = current.inference(lambda: backend(*args, **kwargs), current.stop)
        check()
        status["calls"] = len(getattr(result[0], "tool_calls", None) or [])
        return result
