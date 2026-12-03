import time
import uuid

import pytest
from fastapi.testclient import TestClient


STOPPED = {"completed", "waiting_human", "interrupted", "failed"}


@pytest.fixture(autouse=True)
def offline_environment(monkeypatch):
    """The reproducible suite never calls a live model provider."""
    monkeypatch.setenv("CARE_MODE", "demo")
    for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "EMBEDDING_BASE_URL",
                "EMBEDDING_API_KEY", "EMBEDDING_MODEL"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def client(tmp_path):
    from app.main import create_app
    with TestClient(create_app(data_dir=tmp_path / "runtime")) as value:
        yield value


def new_session(client, **overrides):
    body = {"customer_id": "C1001", "device_id": "DEV-1001"}
    body.update(overrides)
    response = client.post("/api/sessions", json=body)
    assert response.status_code in {200, 201}, response.text
    return response.json()


def submit(client, session_id, message, **overrides):
    body = {"message": message, "request_id": str(uuid.uuid4()),
            "retrieval_mode": "hybrid_rerank", "fault": "none"}
    body.update(overrides)
    response = client.post(f"/api/sessions/{session_id}/messages", json=body)
    assert response.status_code in {200, 201, 202}, response.text
    return response.json()


def wait_run(client, run_id, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/api/runs/{run_id}")
        assert response.status_code == 200, response.text
        run = response.json()
        if run["status"] in STOPPED:
            return run
        time.sleep(0.02)
    raise AssertionError(f"Task {run_id} did not reach a stopped state: {run}")


def retry_until_stopped(client, run, attempts=3):
    for _ in range(attempts):
        if run["status"] not in {"failed", "interrupted"}:
            return run
        response = client.post(f"/api/runs/{run['id']}/retry")
        assert response.status_code in {200, 202}, response.text
        run = wait_run(client, run["id"])
    return run


def request_ticket(client, session_id, **overrides):
    created = submit(client, session_id,
                     "我的 DEV-1001 更新后无法连接，已按步骤排查仍未解决，请创建售后工单并转人工。",
                     **overrides)
    run = wait_run(client, created["id"])
    assert run["status"] == "waiting_human", run
    assert run["interrupt"]["kind"] == "ticket_approval", run
    return run
