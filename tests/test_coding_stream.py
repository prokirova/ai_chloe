"""Managed llama.cpp stream fragments must form one complete tool exchange."""

from types import SimpleNamespace as NS

import pytest

from chloe.llm import _local_stream


def chunk(*calls, text="", finish=None):
    delta = NS(
        content=text,
        tool_calls=[
            NS(index=index, id=identifier, function=NS(name=name, arguments=args))
            for index, identifier, name, args in calls
        ],
    )
    return NS(choices=[NS(delta=delta, finish_reason=finish)])


class Response:
    def __init__(self, *chunks):
        self.chunks = chunks
        self.closed = False

    def __iter__(self):
        return iter(self.chunks)

    def close(self):
        self.closed = True

    def create(self, **kwargs):
        assert kwargs["stream"] is True
        return self


def test_interleaved_functions_are_assembled_in_order():
    response = Response(
        chunk((0, "a", "read_", '{"pa'), (1, "b", "run_tests", "{")),
        chunk((1, None, None, "}")),
        chunk((0, None, "code", 'th":"файл.py"}'), finish="tool_calls"),
    )
    result, history = _local_stream(response.create, {}, 2)
    assert response.closed
    assert [call.function.name for call in result.tool_calls] == ["read_code", "run_tests"]
    assert result.tool_calls[0].function.arguments == {"path": "файл.py"}
    assert [c["id"] for c in history["tool_calls"]] == ["a", "b"]


@pytest.mark.parametrize(
    "chunks",
    [
        [chunk((0, "a", "edit_code", "{}"))],
        [chunk((1, "a", "edit_code", "{}"), finish="tool_calls")],
        [chunk((0, "a", "edit_code", "{")), chunk((0, "b", None, "}"), finish="tool_calls")],
        [chunk((0, "a", "edit_code", "{}"), finish="content_filter")],
    ],
)
def test_incomplete_stream_never_releases_calls(chunks):
    response = Response(*chunks)
    with pytest.raises(ValueError):
        _local_stream(response.create, {}, 1)
    assert response.closed


def test_length_and_text():
    result, _ = _local_stream(Response(chunk((0, "a", "edit_code", "{}"), finish="length")).create, {}, 2)
    assert result.truncated and result.tool_calls[0].function.error
    result, _ = _local_stream(Response(chunk(text="OK"), chunk(text="!", finish="stop")).create, {}, 2)
    assert result.content == "OK!" and not result.truncated
