import pytest
from fastapi.testclient import TestClient

from credit_risk import api


@pytest.fixture
def client(monkeypatch, model):
    monkeypatch.setattr(api, "trained_model", lambda: model)
    return TestClient(api.app)


def test_page_and_health(client):
    assert "Loan default risk" in client.get("/").text
    assert client.get("/health").json() == {"status": "ok"}


def test_assess_returns_probability_band_and_reasons(client, application):
    reply = client.post("/assess", json=application)
    assert reply.status_code == 200
    body = reply.json()
    assert 0 <= body["probability"] <= 1
    assert body["band"] in {"Low", "Medium", "High"}
    assert len(body["reasons"]) == 11


def test_bad_input_gets_a_clear_answer(client, application):
    reply = client.post("/assess", json={**application, "person_income": -5})
    assert reply.status_code == 422
    assert reply.json()["detail"][0]["loc"] == ["body", "person_income"]


def test_untrained_service_says_so(monkeypatch, application):
    def missing():
        raise FileNotFoundError

    monkeypatch.setattr(api, "trained_model", missing)
    assert TestClient(api.app).post("/assess", json=application).status_code == 503
