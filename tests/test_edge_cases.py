"""Regression tests for recovery boundaries and policy enforcement."""
import uuid

from fastapi.testclient import TestClient

from conftest import new_session, submit, wait_run


def test_explicit_device_change_survives_followup(client):
    session=new_session(client)
    run=wait_run(client,submit(client,session["id"],"请查询 DEV-1002 的设备和订单状态")["id"])
    assert run["status"]=="completed"
    assert "DEV-1002" in run["answer"]
    run=wait_run(client,submit(client,session["id"],"还是不行，请创建工单")["id"])
    assert run["status"]=="waiting_human"
    assert client.post(f"/api/runs/{run['id']}/resume",json={"approved":True}).status_code==202
    final=wait_run(client,run["id"])
    assert final["ticket"]["device_id"]=="DEV-1002"


def test_ticket_cannot_reference_foreign_device_even_without_diagnostic_intent(client):
    session=new_session(client)
    run=wait_run(client,submit(client,session["id"],"给 DEV-2001 建工单")["id"])
    assert run["status"]=="waiting_human"
    assert run["interrupt"]["kind"]=="missing_info"
    assert client.post(f"/api/runs/{run['id']}/resume",json={"device_id":"DEV-2001"}).status_code==422
    assert client.get("/api/tickets").json()["items"]==[]


def test_restoring_injected_service_keeps_original_request_identity(client):
    session=new_session(client)
    payload={"message":"更新后连不上网，查询设备状态","request_id":uuid.uuid4().hex,
             "fault":"tool_unavailable","retrieval_mode":"hybrid_rerank"}
    run=client.post(f"/api/sessions/{session['id']}/messages",json=payload).json()
    assert wait_run(client,run["id"])["status"]=="failed"
    assert client.post(f"/api/runs/{run['id']}/retry").status_code==202
    assert wait_run(client,run["id"])["status"]=="completed"
    replay=client.post(f"/api/sessions/{session['id']}/messages",json=payload)
    assert replay.status_code==202
    assert replay.json()["id"]==run["id"]


def test_hazardous_fault_does_not_mix_ordinary_reboot_instructions(client):
    session=new_session(client)
    run=wait_run(client,submit(client,session["id"],"网关冒烟了还有焦味，要怎么处理？")["id"])
    assert run["status"]=="completed"
    assert [c["id"] for c in run["citations"]]==["KB-014"]
    assert "重新接通" not in run["answer"]
    assert "长按复位" not in run["answer"]


def test_network_diagnosis_does_not_output_unrelated_warranty_policy(client):
    session=new_session(client)
    run=wait_run(client,submit(client,session["id"],"我的 Aster Hub S1 更新后连不上网，请帮我排查。")["id"])
    assert run["status"]=="completed"
    assert "2.4" in run["answer"]
    assert "保修范围" not in run["answer"]
    assert "退货窗口" not in run["answer"]


def test_llm_cannot_generate_past_insufficient_evidence_gate(tmp_path,monkeypatch):
    from app.main import create_app
    from app.provider import Provider
    calls=[]
    monkeypatch.setenv("CARE_MODE","llm")
    monkeypatch.setattr(Provider,"plan",lambda *args:{"intent":"network","query":"支持什么网络", "needs_device":False,"ticket_requested":False})
    def compose(*args):
        calls.append(True)
        return "不应生成的答案 [KB-001]",{}
    monkeypatch.setattr(Provider,"compose",compose)
    app=create_app(tmp_path / "low-evidence")
    with TestClient(app) as client:
        monkeypatch.setattr(app.state.retriever,"relevance",lambda *args:0.01)
        session=new_session(client)
        run=wait_run(client,submit(client,session["id"],"支持什么网络？")["id"])
        assert run["status"]=="completed"
        assert "不足" in run["answer"]
        assert not calls
