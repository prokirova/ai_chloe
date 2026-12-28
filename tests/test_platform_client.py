"""A disconnected client must never create another job or consent to a new question."""

import json

import httpx
import pytest

from chloe.platform.client import Client

TOKEN = "local-test-" * 4


def test_retry_after_lost_submit_response():
    requests = []

    def server(request):
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            raise httpx.ReadError("lost after commit")
        return httpx.Response(202, json={"id": "original"})

    with Client(token=TOKEN, transport=httpx.MockTransport(server)) as client:
        assert client.submit("sid", "task") == {"id": "original"}
    assert len(requests) == 2 and requests[0] == requests[1]
    assert requests[0]["request_id"]


@pytest.mark.parametrize("disconnect", ["stream", "before_decision", "after_decision"])
def test_follow_reconnects_without_repeating_approval(disconnect):
    cursors, answers, notifications, questions = [], [], [], []
    complete = False

    def server(request):
        nonlocal complete
        if request.url.path.endswith("/events"):
            cursor = int(request.headers["last-event-id"])
            cursors.append(cursor)
            if disconnect == "stream" and len(cursors) == 1:
                raise httpx.ConnectError("brief restart")
            events = [
                {"id": 1, "type": "job.queued"},
                {"id": 2, "type": "job.waiting_approval", "data": {"approval_id": "one"}},
                {"id": 3, "type": "job.succeeded"},
            ]
            return httpx.Response(
                200, text="".join("data: " + json.dumps(e) + "\n\n" for e in events if e["id"] > cursor)
            )
        if request.method == "GET":
            pending = None if complete else {"id": "one", "question": "apply?"}
            return httpx.Response(
                200, json={"status": "succeeded" if complete else "waiting_approval", "approval": pending}
            )
        answers.append(json.loads(request.content))
        if disconnect == "before_decision" and len(answers) == 1:
            raise httpx.WriteError("disconnected")
        complete = True
        if disconnect == "after_decision" and len(answers) == 1:
            raise httpx.ReadError("lost after decision")
        return httpx.Response(200, json={})

    with Client(token=TOKEN, transport=httpx.MockTransport(server)) as client:
        result = client.follow("jid", lambda q: questions.append(q) or True, notifications.append)
    assert result["status"] == "succeeded"
    assert [e["id"] for e in notifications] == [1, 2, 3]
    assert questions == ["apply?"]
    assert all(a == {"approval_id": "one", "allow": True} for a in answers)
    assert len(answers) == (2 if disconnect == "before_decision" else 1)
    assert cursors == [0, 0 if disconnect == "stream" else 1]


def test_new_with_extra_text_never_deletes_history():
    with Client(token=TOKEN, transport=httpx.MockTransport(lambda req: pytest.fail(req.method))) as client:
        with pytest.raises(ValueError):
            client.action("sid", "/new файл.txt", None)
