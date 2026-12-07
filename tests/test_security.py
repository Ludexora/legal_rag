import os

from fastapi import FastAPI
from fastapi.testclient import TestClient

from security import ServiceAuthMiddleware


def make_client() -> TestClient:
    app = FastAPI()
    app.add_middleware(ServiceAuthMiddleware)

    @app.get("/private")
    def private():
        return {"ok": True}

    return TestClient(app)


def test_rejects_missing_token(monkeypatch):
    monkeypatch.setenv("RAG_INBOUND_TOKEN", "expected")
    assert make_client().get("/private").status_code == 401


def test_requires_user_context(monkeypatch):
    monkeypatch.setenv("RAG_INBOUND_TOKEN", "expected")
    response = make_client().get("/private", headers={"Authorization": "Bearer expected"})
    assert response.status_code == 403


def test_accepts_valid_token_and_user(monkeypatch):
    monkeypatch.setenv("RAG_INBOUND_TOKEN", "expected")
    response = make_client().get("/private", headers={"Authorization": "Bearer expected", "X-User-Id": "42"})
    assert response.status_code == 200
