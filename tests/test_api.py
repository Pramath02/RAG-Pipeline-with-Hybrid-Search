import pytest
from fastapi.testclient import TestClient

from app.generation.generator import GenerationError
from app.main import create_app
from tests.conftest import HANDBOOK


@pytest.fixture
def client(pipeline):
    with TestClient(create_app(pipeline=pipeline)) as test_client:
        yield test_client


def upload(client, name="handbook.md", data=HANDBOOK, **kwargs):
    return client.post("/api/documents", files={"file": (name, data)}, **kwargs)


def test_document_lifecycle(client):
    created = upload(client)
    assert created.status_code == 201
    doc_id = created.json()["doc_id"]
    assert [d["source"] for d in client.get("/api/documents").json()] == ["handbook.md"]
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404
    assert client.get("/api/documents").json() == []


def test_search_and_ask(client):
    upload(client)
    found = client.post("/api/search", json={"question": "paid leave", "top_k": 1}).json()
    assert found[0]["chunk"]["source"] == "handbook.md"
    answer = client.post("/api/ask", json={"question": "paid leave"}).json()
    assert answer["status"] == "not_in_sources"


def test_upload_errors(client, pipeline):
    assert upload(client, "a.exe").status_code == 415
    assert upload(client, "a.txt", b" ").status_code == 422
    pipeline.settings.max_upload_mb = 1
    assert upload(client, "a.txt", b"x" * (1024 * 1024 + 1)).status_code == 413


def test_blank_question_is_rejected(client):
    assert client.post("/api/ask", json={"question": "     "}).status_code == 422


def test_model_failure_is_a_clean_502(client, generator, monkeypatch):
    def fail(*_):
        raise GenerationError("Language model request failed: APITimeoutError")

    upload(client)
    monkeypatch.setattr(generator, "generate", fail)
    assert client.post("/api/ask", json={"question": "paid leave"}).status_code == 502


def test_api_key_protects_data_but_not_health(client, pipeline):
    pipeline.settings.api_key = "s3cret"
    assert client.get("/api/documents").status_code == 401
    assert client.get("/api/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/documents", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/api/health").status_code == 200
