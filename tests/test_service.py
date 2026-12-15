"""The service is tested without a model running.

The point of these tests is the part that must not break when a model misbehaves: a call written as
prose is reported as its own outcome rather than as an answer, a dead model gives 503 and not 500, and
a run is written down whatever the model did.
"""
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("BENCH_DB_URL", "sqlite:///:memory:")

from service import db, local_model             # noqa: E402
from service.main import app                    # noqa: E402


@pytest.fixture
def client():
    db.init_db()
    with TestClient(app) as c:
        yield c


def test_prose_that_describes_a_call_is_not_an_answer(client, monkeypatch):
    async def fake(*a, **k):
        return {"outcome": "call_written_as_text",
                "tool_call": None,
                "answer": '{"name": "get_policy", "arguments": {"policy_number": "AT-1"}}',
                "text_call_evidence": ["json_name", "json_args"],
                "timings": {"load_ms": None, "prefill_ms": 1.0, "generate_ms": 10.0,
                            "generated_tokens": 20, "generate_tokens_per_s": 2000.0}}
    monkeypatch.setattr(local_model, "ask", fake)
    r = client.post("/ask", json={"question": "Pull up policy AT-1."})
    assert r.status_code == 200
    body = r.json()
    assert body["outcome"] == "call_written_as_text"
    assert body["tool_call"] is None
    assert "json_name" in body["text_call_evidence"]


def test_a_dead_model_is_503_not_500(client, monkeypatch):
    async def dead(*a, **k):
        raise local_model.ModelUnavailable("nothing listening")
    monkeypatch.setattr(local_model, "ask", dead)
    r = client.post("/ask", json={"question": "anything"})
    assert r.status_code == 503


def test_every_answer_is_written_down(client, monkeypatch):
    async def fake(*a, **k):
        return {"outcome": "tool_call",
                "tool_call": {"name": "get_policy", "arguments": {"policy_number": "AT-2"}},
                "answer": None, "text_call_evidence": [],
                "timings": {"load_ms": None, "prefill_ms": 1.0, "generate_ms": 10.0,
                            "generated_tokens": 10, "generate_tokens_per_s": 1000.0}}
    monkeypatch.setattr(local_model, "ask", fake)
    before = len(client.get("/runs").json())
    client.post("/ask", json={"question": "Pull up policy AT-2.", "model": "test-model"})
    runs = client.get("/runs").json()
    assert len(runs) == before + 1
    assert runs[0]["tool_name"] == "get_policy"
    stats = {s["model"]: s for s in client.get("/stats").json()}
    assert stats["test-model"]["tool_calls"] == 1


def test_an_empty_question_is_refused(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_the_text_call_detector_finds_each_shape():
    for prose in ['{"name": "get_policy", "arguments": {}}',
                  "<tool_call>get_policy</tool_call>",
                  "I will run get_policy(policy_number='AT-1')"]:
        assert local_model.text_call_evidence(prose), prose
    assert not local_model.text_call_evidence("The capital of Austria is Vienna.")
