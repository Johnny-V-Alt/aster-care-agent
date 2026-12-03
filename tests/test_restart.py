from fastapi.testclient import TestClient

from conftest import new_session, request_ticket, retry_until_stopped, submit, wait_run


def test_waiting_checkpoint_resumes_in_new_application_instance(tmp_path):
    from app.main import create_app
    directory = tmp_path / "durable-workspace"
    with TestClient(create_app(data_dir=directory)) as first:
        session = new_session(first)
        run = request_ticket(first, session["id"])
        run_id = run["id"]
        assert first.get("/api/tickets").json()["items"] == []

    with TestClient(create_app(data_dir=directory)) as restarted:
        recovered = restarted.get(f"/api/runs/{run_id}").json()
        assert recovered["status"] == "waiting_human"
        assert recovered["interrupt"]["kind"] == "ticket_approval"
        response = restarted.post(f"/api/runs/{run_id}/resume", json={"approved": True, "note": "重启后批准"})
        assert response.status_code in {200, 202}, response.text
        final = retry_until_stopped(restarted, wait_run(restarted, run_id))
        assert final["status"] == "completed", final
        assert len(restarted.get("/api/tickets").json()["items"]) == 1
        detail = restarted.get(f"/api/sessions/{session['id']}").json()
        assert len([m for m in detail["messages"] if m["role"] == "assistant" and m["run_id"] == run_id]) == 1


def test_retrieval_pause_can_continue_after_app_restart(tmp_path):
    from app.main import create_app
    directory = tmp_path / "retrieval-pause"
    with TestClient(create_app(data_dir=directory)) as first:
        session = new_session(first)
        run = wait_run(first, submit(first, session["id"],
            "DEV-1001 更新后连不上 Wi-Fi，请查询并排查。", fault="pause_after_retrieve")["id"])
        assert run["status"] in {"interrupted", "waiting_human"}, run
        run_id = run["id"]

    with TestClient(create_app(data_dir=directory)) as restarted:
        recovered = restarted.get(f"/api/runs/{run_id}").json()
        assert recovered["status"] in {"interrupted", "waiting_human"}
        response = restarted.post(f"/api/runs/{run_id}/resume", json={"approved": True})
        assert response.status_code in {200, 202}, response.text
        final = retry_until_stopped(restarted, wait_run(restarted, run_id))
        assert final["status"] == "completed", final
        assert final["citations"]
