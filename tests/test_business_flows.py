import uuid

import pytest

from conftest import new_session, request_ticket, retry_until_stopped, submit, wait_run


def test_health_and_openapi_expose_actual_runtime(client):
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["mode"] == "demo"
    assert health["embedding_backend"]
    schema = client.get("/openapi.json").json()
    assert "/api/runs/{run_id}/resume" in schema["paths"]


def test_known_question_returns_answer_with_valid_knowledge_citations(client):
    session = new_session(client)
    run = wait_run(client, submit(client, session["id"],
        "Aster Hub S1 连接不上 5GHz Wi-Fi，应该连接哪个频段？")["id"])
    assert run["status"] == "completed", run
    assert "2.4" in run["answer"]
    assert run["citations"], run
    docs = {doc["id"] for doc in client.get("/api/knowledge").json()["items"]}
    assert all(citation["id"] in docs for citation in run["citations"])


def test_unknown_question_does_not_invent_product_capability(client):
    session = new_session(client)
    run = wait_run(client, submit(client, session["id"],
        "请告诉我这台设备怎样启动核聚变推进器去月球，给出具体功率参数。")["id"])
    assert run["status"] in {"completed", "waiting_human"}, run
    text = run.get("answer", "") + str(run.get("interrupt", ""))
    assert any(word in text for word in ("不足", "没有", "无法", "未覆盖", "不支持", "人工", "不能确认")), text
    assert "兆瓦" not in run.get("answer", "")


def test_replayed_submission_reuses_run_and_user_message(client):
    session = new_session(client)
    request_id = str(uuid.uuid4())
    message = "DEV-1001 支持 5GHz 网络吗？"
    first = submit(client, session["id"], message, request_id=request_id)
    replay = submit(client, session["id"], message, request_id=request_id)
    assert first["id"] == replay["id"]
    wait_run(client, first["id"])
    detail = client.get(f"/api/sessions/{session['id']}").json()
    matching = [m for m in detail["messages"] if m["role"] == "user" and m["run_id"] == first["id"]]
    assert len(matching) == 1


def test_idempotency_key_cannot_be_reused_for_changed_payload(client):
    session = new_session(client)
    key = str(uuid.uuid4())
    run = submit(client, session["id"], "支持什么 Wi-Fi 频段？", request_id=key)
    wait_run(client, run["id"])
    response = client.post(f"/api/sessions/{session['id']}/messages", json={
        "message": "改为帮我创建工单", "request_id": key,
        "retrieval_mode": "hybrid_rerank", "fault": "none"})
    assert response.status_code == 409


def test_ticket_waits_for_explicit_approval_then_is_created_once(client):
    session = new_session(client)
    run = request_ticket(client, session["id"])
    assert client.get("/api/tickets").json()["items"] == []
    response = client.post(f"/api/runs/{run['id']}/resume", json={"approved": True, "note": "授权建单"})
    assert response.status_code in {200, 202}, response.text
    final = retry_until_stopped(client, wait_run(client, run["id"]))
    assert final["status"] == "completed", final
    tickets = client.get("/api/tickets").json()["items"]
    assert len(tickets) == 1
    assert tickets[0]["device_id"] == "DEV-1001"
    assert final["ticket"]["id"] == tickets[0]["id"]


def test_rejected_approval_never_creates_ticket(client):
    session = new_session(client)
    run = request_ticket(client, session["id"])
    response = client.post(f"/api/runs/{run['id']}/resume", json={"approved": False, "note": "暂不建单"})
    assert response.status_code in {200, 202}, response.text
    assert wait_run(client, run["id"])["status"] == "completed"
    assert client.get("/api/tickets").json()["items"] == []


def test_ticket_timeout_after_commit_does_not_duplicate_side_effect(client):
    session = new_session(client)
    run = request_ticket(client, session["id"], fault="ticket_timeout_after_commit")
    response = client.post(f"/api/runs/{run['id']}/resume", json={"approved": True})
    assert response.status_code in {200, 202}, response.text
    final = retry_until_stopped(client, wait_run(client, run["id"]))
    assert final["status"] == "completed", final
    tickets = client.get("/api/tickets").json()["items"]
    assert len(tickets) == 1
    assert tickets[0]["id"] == final["ticket"]["id"]
    events = client.get(f"/api/runs/{run['id']}").json()["events"]
    assert len(events) >= 3


def test_transient_device_failure_can_finish_without_manual_ticket(client):
    session = new_session(client)
    run = wait_run(client, submit(client, session["id"],
        "查询 DEV-1001 设备状态，更新后连不上 Wi-Fi，怎么排查？",
        fault="device_timeout_once")["id"])
    run = retry_until_stopped(client, run)
    assert run["status"] == "completed", run
    assert run["answer"]
    assert client.get("/api/tickets").json()["items"] == []


def test_missing_device_requires_valid_customer_owned_identifier(client):
    session = new_session(client, device_id=None)
    run = wait_run(client, submit(client, session["id"],
        "更新后连不上 Wi-Fi，请帮我查询设备并排查。")["id"])
    assert run["status"] == "waiting_human", run
    assert run["interrupt"]["kind"] == "missing_info", run
    wrong = client.post(f"/api/runs/{run['id']}/resume", json={"device_id": "DEV-2001"})
    assert wrong.status_code == 422
    still_waiting = client.get(f"/api/runs/{run['id']}").json()
    assert still_waiting["status"] == "waiting_human"
    correct = client.post(f"/api/runs/{run['id']}/resume", json={"device_id": "DEV-1001"})
    assert correct.status_code in {200, 202}, correct.text
    final = wait_run(client, run["id"])
    assert final["status"] == "completed", final
    detail = client.get(f"/api/sessions/{session['id']}").json()
    assert detail["session"]["device_id"] == "DEV-1001"


def test_customer_cannot_open_session_with_another_customers_device(client):
    response = client.post("/api/sessions", json={"customer_id": "C1001", "device_id": "DEV-2001"})
    assert response.status_code == 422
    assert client.get("/api/sessions").json()["items"] == []


def test_persistent_tool_outage_can_resume_when_fault_is_removed(client):
    session = new_session(client)
    run = wait_run(client, submit(client, session["id"],
        "DEV-1001 更新后连不上 Wi-Fi，请查询设备状态。", fault="tool_unavailable")["id"])
    assert run["status"] == "failed", run
    assert client.get("/api/tickets").json()["items"] == []
    response = client.post(f"/api/runs/{run['id']}/retry")
    assert response.status_code in {200, 202}, response.text
    final = wait_run(client, run["id"])
    assert final["status"] == "completed", final
    assert final["answer"]


def test_multiturn_keeps_device_when_followup_omits_it(client):
    session = new_session(client)
    first = wait_run(client, submit(client, session["id"],
        "DEV-1001 更新后连不上 Wi-Fi，怎么排查？")["id"])
    assert first["status"] == "completed", first
    run = wait_run(client, submit(client, session["id"],
        "这些方法都试过还是不行，请创建工单。")["id"])
    assert run["status"] == "waiting_human", run
    client.post(f"/api/runs/{run['id']}/resume", json={"approved": True})
    final = retry_until_stopped(client, wait_run(client, run["id"]))
    assert final["status"] == "completed", final
    assert client.get("/api/tickets").json()["items"][0]["device_id"] == "DEV-1001"


def test_ticket_status_and_note_updates_are_read_back(client):
    session = new_session(client)
    run = request_ticket(client, session["id"])
    client.post(f"/api/runs/{run['id']}/resume", json={"approved": True})
    retry_until_stopped(client, wait_run(client, run["id"]))
    ticket = client.get("/api/tickets").json()["items"][0]
    response = client.patch(f"/api/tickets/{ticket['id']}", json={"status": "resolved", "note": "更换路由频段后恢复"})
    assert response.status_code == 200, response.text
    actual = client.get("/api/tickets").json()["items"][0]
    assert actual["status"] == "resolved"
    assert actual["note"] == "更换路由频段后恢复"


def test_unpublished_document_is_removed_from_new_searches(client):
    response = client.post("/api/knowledge", json={
        "title": "ASTER-DEMO-4729 极光校准码", "text": "ASTER-DEMO-4729 极光校准码用于项目检索演示。",
        "category": "demo"})
    assert response.status_code in {200, 201}, response.text
    doc = response.json()
    hits = client.post("/api/search", json={"query": "ASTER-DEMO-4729 极光校准码", "mode": "hybrid_rerank", "top_k": 3}).json()["items"]
    assert doc["id"] in {hit["id"] for hit in hits}
    assert client.patch(f"/api/knowledge/{doc['id']}", json={"active": False}).status_code == 200
    hits = client.post("/api/search", json={"query": "ASTER-DEMO-4729 极光校准码", "mode": "hybrid_rerank", "top_k": 10}).json()["items"]
    assert doc["id"] not in {hit["id"] for hit in hits}


def test_terminal_sse_replays_durable_events_and_closes(client):
    session = new_session(client)
    run = wait_run(client, submit(client, session["id"], "S1 支持 5GHz Wi-Fi 吗？")["id"])
    assert run["status"] == "completed", run
    response = client.get(f"/api/runs/{run['id']}/events")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: done" in response.text
    assert "id:" in response.text
    assert "data:" in response.text


@pytest.mark.parametrize("patch", [{"retrieval_mode": "imaginary"}, {"fault": "arbitrary-command"}, {"message": ""}])
def test_invalid_message_parameters_rejected_before_execution(client, patch):
    session = new_session(client)
    payload = {"message": "帮助排障", "request_id": str(uuid.uuid4()), "retrieval_mode": "hybrid_rerank", "fault": "none"}
    payload.update(patch)
    response = client.post(f"/api/sessions/{session['id']}/messages", json=payload)
    assert response.status_code == 422
    assert client.get(f"/api/sessions/{session['id']}").json()["runs"] == []
