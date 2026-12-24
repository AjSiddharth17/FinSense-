"""Runs without a Gemini key: a stand-in replaces the AI.   pip install pytest httpx && pytest"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as server  # noqa: E402
from google.genai import errors  # noqa: E402


class FakeGemini:
    def __init__(self):
        self.calls, self.fail, self.text = 0, None, '{"coverage":"partial","answer":"Report it [1][2, 3]. Bad [12]."}'
        self.aio = SimpleNamespace(models=self)

    async def generate_content(self, **kwargs):
        self.calls += 1
        if self.fail:
            raise errors.APIError(self.fail, {"error": {"message": "x", "status": "y", "code": self.fail}})
        return SimpleNamespace(text=self.text)


@pytest.fixture
def client():
    with TestClient(server.app) as c:
        server.app.state.gemini = FakeGemini()
        yield c


def ask(client, question="What must a firm do when it suspects money laundering?", ip="1.1.1.1"):
    return client.post("/api/ask", json={"question": question}, headers={"x-forwarded-for": ip})


def test_answer_has_cited_clauses(client):
    data = ask(client).json()
    assert data["coverage"] == "partial" and len(data["clauses"]) == 8
    assert [c["n"] for c in data["clauses"] if c["cited"]] == [1, 2, 3]
    assert all(c["document"] and c["clause"] and c["text"] for c in data["clauses"])


def test_repeat_question_uses_saved_answer(client):
    ask(client)
    ask(client, "what must a firm do when it suspects  MONEY laundering?")
    assert server.app.state.gemini.calls == 1


def test_visitor_limit(client):
    codes = [ask(client, f"What is the rule number {i}?").status_code for i in range(server.VISITOR_LIMIT + 1)]
    assert codes == [200] * server.VISITOR_LIMIT + [429]
    assert ask(client, "Another visitor asks this", ip="2.2.2.2").status_code == 200


def test_daily_limit(client, monkeypatch):
    monkeypatch.setattr(server, "DAILY_LIMIT", 1)
    assert ask(client, "First question of the day").status_code == 200
    assert ask(client, "Second question of the day", ip="3.3.3.3").status_code == 429


@pytest.mark.parametrize("code", [400, 429])
def test_gemini_errors_are_explained(client, code):
    server.app.state.gemini.fail = code
    response = ask(client)
    assert response.status_code == 503 and "x" != response.json()["detail"]


def test_unreadable_answer(client):
    server.app.state.gemini.text = "not json"
    assert ask(client).status_code == 503


def test_bad_input_and_missing_key(client):
    assert ask(client, "a").status_code == 422
    assert ask(client, "x" * 401).status_code == 422
    server.app.state.gemini = None
    assert ask(client).status_code == 503


def test_keyword_search_finds_exact_rule(client):
    search = server.app.state.search
    top = [search.passages[i][:2] for i in search.keyword("Fund Passporting Rules citation")[:3]]
    assert ["5", "1.1.1"] in top
