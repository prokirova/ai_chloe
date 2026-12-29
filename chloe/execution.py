"""Transport-independent hooks for one turn. Standalone clients run synchronously."""

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from threading import Event
from time import perf_counter


class Stopped(BaseException):
    """Unwind to the turn journal, including through handlers for tool errors."""


@dataclass
class Execution:
    stop: Event
    publish: Callable
    inference: Callable
    job_id: str | None = None
    progress: bool = False
    references: str = ""


_current = ContextVar("execution", default=None)
_preview = ContextVar("preview", default=None)
_approval = ContextVar("approval", default=None)
_timing = ContextVar("timing", default=None)


@dataclass
class TurnTiming:
    """Counters only. Never retain prompts, tool arguments, results or identifiers."""

    elapsed_ms: float = 0
    queue_ms: float = 0
    speech_ms: float = 0
    model_calls: int = 0
    retries: int = 0
    tool_calls: int = 0

    def __post_init__(self):
        self._last_tools = -1

    def started(self, kind):
        if kind == "model.started":
            # A second generation without an intervening tool is a retry.
            if self._last_tools == self.tool_calls:
                self.retries += 1
            self._last_tools = self.tool_calls
            self.model_calls += 1
        elif kind == "tool.started":
            self.tool_calls += 1


@contextmanager
def measure():
    """Measure one standalone turn without enabling server permissions or events."""
    counters = TurnTiming()
    token = _timing.set(counters)
    start = perf_counter()
    try:
        yield counters
    finally:
        counters.elapsed_ms = (perf_counter() - start) * 1000
        _timing.reset(token)


def queued(fn, *args, speech=False):
    """Pass only this turn's counters to the Telegram worker, never another turn's context."""
    counters = _timing.get()
    if counters is None:
        return partial(fn, *args)
    queued_at = perf_counter()

    def invoke():
        start = perf_counter()
        counters.queue_ms += (start - queued_at) * 1000
        token = _timing.set(counters)
        try:
            return fn(*args)
        finally:
            _timing.reset(token)
            if speech:
                counters.speech_ms += (perf_counter() - start) * 1000

    return invoke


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
    if counters := _timing.get():
        counters.started(event)
    current = _current.get()
    if current:
        current.publish(event, fields)


def evidence(output, path=None):
    """Keep arguments and results out of the public event log."""
    current = _current.get()
    if not current or not current.progress:
        return {}
    return {"_output": str(output), "_path": path if isinstance(path, str) else None}


def preview():
    """Only explicit streaming jobs get a text sink. Never publish reasoning or tool calls."""
    return _preview.get()


def references():
    current = _current.get()
    return current.references if current else ""


def approval_details():
    return _approval.get() or {}


def ask(confirm, question, kind, **details):
    """Supply the native UI with typed consent details without parsing translated text."""
    token = _approval.set(dict(kind=kind, **details))
    try:
        return confirm(question)
    finally:
        _approval.reset(token)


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
    with operation("model") as status:
        if not current:
            return backend(*args, **kwargs)
        def invoke():
            if not current.progress:
                return backend(*args, **kwargs)

            def receive(text):
                if current.stop.is_set():
                    raise Stopped
                current.publish("model.progress", {"text": text})

            token = _preview.set(receive)
            try:
                return backend(*args, **kwargs)
            finally:
                _preview.reset(token)

        result = current.inference(invoke, current.stop)
        check()
        status["calls"] = len(getattr(result[0], "tool_calls", None) or [])
        return result
