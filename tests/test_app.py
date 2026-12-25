"""Runs without a Gemini key: a stand-in replaces the AI.   pip install pytest httpx && pytest"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app as server  # noqa: E402
from search import find_links  # noqa: E402
from google.genai import errors  # noqa: E402


class FakeGemini:
    def __init__(self):
        self.calls, self.fail, self.text = 0, None, '{"coverage":"partial","answer":"Report it [1][2, 3]. Bad [99]."}'
        self.aio = SimpleNamespace(models=self)

    async def generate_content(self, **kwargs):
        self.calls += 1
        self.request = kwargs
        if self.fail:
            raise errors.APIError(self.fail, {"error": {"message": "x", "status": "y", "code": self.fail}})
        return SimpleNamespace(text=self.text)


@pytest.fixture
def client():
    with TestClient(server.app) as c:
        server.app.state.gemini = FakeGemini()
        yield c


def ask(client, question="What must a firm do when it suspects money laundering?", ip="1.1.1.1", **more):
    return client.post("/api/ask", json={"question": question, **more}, headers={"x-forwarded-for": ip})


def test_answer_has_cited_clauses(client):
    data = ask(client).json()
    assert data["coverage"] == "partial" and 8 <= len(data["clauses"]) <= server.CLAUSES + server.LINKED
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
    search = server.app.state.search["adgm"]
    top = [search.passages[i][:2] for i in search.keyword("Fund Passporting Rules citation")[:3]]
    assert ["5", "1.1.1"] in top


def test_references_are_followed_both_ways():
    names = [("13", "4.12.19", "Apply 150%."), ("13", "4.12.20", "For the purposes of Rule 4.12.19, include funds."),
             ("3", "4.12.19", "Same number, other book."), ("7", "5.2.1.(3)", "Text."), ("3", "1.1.1", "See GEN Rules 9.9.9 and 5.2.1(3)."),
             ("17", "Part 6.Chapter 1.70.(1)", "Text."), ("11", "2.1.1", "Liable under section 70(1) of the FSMR."),
             ("11", "2.1.2", "See section 70 of the Insolvency Regulations.")]
    assert find_links(names) == [{1}, {0}, set(), {4}, {3}, {6}, {5}, set()]


def test_linked_clauses_come_after_the_best_ones(client):
    search, question = server.app.state.search["adgm"], "What must a Prospectus include?"
    best, more = search.hybrid(question), search.hybrid(question, linked=4)
    assert more[:8] == best and 8 < len(more) <= 12 and len(set(more)) == len(more)
    assert all(search.links[i] & set(best) for i in more[8:])


def test_shelf_lists_every_document(client):
    shelf = client.get("/api/documents").json()
    assert len(shelf) == 40 and sum(d["clauses"] for d in shelf) == len(server.app.state.search["adgm"].passages)
    assert {d["kind"] for d in shelf} == {"rules", "regulations", "guidance"}


def test_rbi_is_a_separate_rulebook(client):
    question = "Can a bank tell a customer that they are high risk?"
    adgm, rbi = ask(client, question).json(), ask(client, question, book="rbi").json()
    assert server.app.state.gemini.calls == 2  # the saved answer of one rulebook isn't used for the other
    assert all(c["source"] is None for c in adgm["clauses"])
    assert all(c["source"].startswith("https://rbi.org.in/") and c["document"] for c in rbi["clauses"])
    sent = server.app.state.gemini.request
    assert "Reserve Bank of India" in sent["config"]["system_instruction"] and "ADGM" not in sent["config"]["system_instruction"]
    assert ask(client, question, book="sebi").status_code == 422


def test_rbi_shelf(client):
    shelf = client.get("/api/documents?book=rbi").json()
    assert sum(d["clauses"] for d in shelf) == len(server.app.state.search["rbi"].passages)
    assert all(d["clauses"] and d["short"] and "Reserve Bank" not in d["short"] for d in shelf)
    assert {d["kind"] for d in shelf} == {"rules", "regulations", "guidance"}
