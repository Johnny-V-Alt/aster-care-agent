"""Verify real process restarts and the commit/checkpoint crash window.

This script starts and terminates its own isolated uvicorn subprocesses. It never
touches the normal runtime directory or an existing application process.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import time
import uuid

import httpx


ROOT = Path(__file__).resolve().parents[1]
STOPPED = {"completed", "waiting_human", "interrupted", "failed"}


def available_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


class Server:
    def __init__(self, directory: Path, *, wrapper: Path | None = None):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.port = available_port()
        self.env = os.environ.copy()
        self.env.update(CARE_MODE="demo", CARE_DATA_DIR=str(directory),
                        PYTHONPATH=str(ROOT) + (os.pathsep + str(wrapper.parent) if wrapper else ""))
        for key in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "EMBEDDING_BASE_URL",
                    "EMBEDDING_API_KEY", "EMBEDDING_MODEL"):
            self.env.pop(key, None)
        module = "crash_probe:app" if wrapper else "app.main:app"
        self.log_path = directory / f"process-{uuid.uuid4().hex[:6]}.log"
        self.log = self.log_path.open("wb")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", module, "--host", "127.0.0.1",
             "--port", str(self.port), "--log-level", "info"],
            cwd=ROOT, env=self.env, stdout=self.log, stderr=subprocess.STDOUT,
            creationflags=flags,
        )
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{self.port}", timeout=8, trust_env=False)

    def __enter__(self):
        deadline = time.monotonic() + 35
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self.close()
                raise RuntimeError("Server exited during startup: " + self.log_path.read_text(encoding="utf-8", errors="replace")[-4000:])
            try:
                if self.client.get("/api/health").status_code == 200:
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        self.close()
        raise RuntimeError("Timed out waiting for isolated server startup: " + self.log_path.read_text(encoding="utf-8", errors="replace")[-4000:])

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.client.close()
        if not self.log.closed:
            self.log.close()

    def __exit__(self, *args):
        self.close()


def post(client, path, data=None):
    response = client.post(path, json=data)
    response.raise_for_status()
    return response.json()


def get(client, path):
    response = client.get(path)
    response.raise_for_status()
    return response.json()


def wait_run(client, run_id, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        run = get(client, f"/api/runs/{run_id}")
        if run["status"] in STOPPED:
            return run
        time.sleep(0.05)
    raise AssertionError(f"Run never stopped: {run}")


def submit(client, message, fault="none"):
    session = post(client, "/api/sessions", {"customer_id": "C1001", "device_id": "DEV-1001"})
    run = post(client, f"/api/sessions/{session['id']}/messages", {
        "message": message, "request_id": str(uuid.uuid4()),
        "retrieval_mode": "hybrid_rerank", "fault": fault,
    })
    return session, wait_run(client, run["id"])


def waiting_restart(directory):
    with Server(directory) as first:
        first_pid = first.process.pid
        session, run = submit(first.client, "DEV-1001 更新后仍然无法连接，请创建工单并转人工。")
        assert run["status"] == "waiting_human", run
        assert get(first.client, "/api/tickets")["items"] == []
        run_id = run["id"]
    with Server(directory) as restarted:
        assert restarted.process.pid != first_pid
        recovered = get(restarted.client, f"/api/runs/{run_id}")
        assert recovered["status"] == "waiting_human", recovered
        post(restarted.client, f"/api/runs/{run_id}/resume", {"approved": True, "note": "跨进程恢复后批准"})
        final = wait_run(restarted.client, run_id)
        assert final["status"] == "completed", final
        tickets = get(restarted.client, "/api/tickets")["items"]
        assert len(tickets) == 1
        return {"first_pid": first_pid, "second_pid": restarted.process.pid,
                "run_id": run_id, "ticket_id": tickets[0]["id"],
                "detail": "等待人工确认时终止进程；新进程读取同一检查点，批准后完成且仅一张工单。"}


def retrieval_restart(directory):
    with Server(directory) as first:
        first_pid = first.process.pid
        _, run = submit(first.client, "DEV-1001 更新后连不上 Wi-Fi，请查询设备并排查。", "pause_after_retrieve")
        assert run["status"] in {"interrupted", "waiting_human"}, run
        run_id = run["id"]
    with Server(directory) as restarted:
        assert restarted.process.pid != first_pid
        recovered = get(restarted.client, f"/api/runs/{run_id}")
        assert recovered["status"] in {"interrupted", "waiting_human"}, recovered
        post(restarted.client, f"/api/runs/{run_id}/resume", {"approved": True})
        final = wait_run(restarted.client, run_id)
        assert final["status"] == "completed", final
        assert final["citations"]
        return {"first_pid": first_pid, "second_pid": restarted.process.pid,
                "run_id": run_id,
                "detail": "检索后暂停，终止并重建进程后继续，保留证据并完成回答。"}


def commit_crash(directory, workspace):
    marker = directory / "commit-marker.json"
    wrapper = workspace / "crash_probe.py"
    wrapper.write_text(
        "import json, time\n"
        "from pathlib import Path\n"
        "from app.tools import Tools\n"
        "original = Tools.create_ticket\n"
        "def stop_after_commit(self, *args, **kwargs):\n"
        "    ticket = original(self, *args, **kwargs)\n"
        f"    Path({str(marker)!r}).write_text(json.dumps(ticket), encoding='utf-8')\n"
        "    time.sleep(120)  # Parent terminates process before workflow node returns.\n"
        "    return ticket\n"
        "Tools.create_ticket = stop_after_commit\n"
        "from app.main import app\n",
        encoding="utf-8",
    )
    with Server(directory, wrapper=wrapper) as first:
        first_pid = first.process.pid
        _, run = submit(first.client, "DEV-1001 的问题无法解决，请创建售后工单。")
        assert run["status"] == "waiting_human", run
        run_id = run["id"]
        post(first.client, f"/api/runs/{run_id}/resume", {"approved": True})
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not marker.exists():
            time.sleep(0.05)
        assert marker.exists(), "Ticket tool did not reach committed crash window"
        committed = json.loads(marker.read_text(encoding="utf-8"))
        assert len(get(first.client, "/api/tickets")["items"]) == 1
        # Leaving the context terminates this exact process while act() is blocked.
    with Server(directory) as restarted:
        assert restarted.process.pid != first_pid
        final = wait_run(restarted.client, run_id)
        if final["status"] in {"failed", "interrupted"}:
            post(restarted.client, f"/api/runs/{run_id}/retry")
            final = wait_run(restarted.client, run_id)
        assert final["status"] == "completed", final
        tickets = get(restarted.client, "/api/tickets")["items"]
        assert len(tickets) == 1, tickets
        assert tickets[0]["id"] == committed["id"]
        assert final["ticket"]["id"] == committed["id"]
        return {"first_pid": first_pid, "second_pid": restarted.process.pid,
                "run_id": run_id, "ticket_id": committed["id"],
                "detail": "在真实工单提交后、工作流节点返回前终止进程；新进程重放节点时命中同一工单，未重复写入。",
                "fault_method": "test-only monkeypatch after Tools.create_ticket returns; not a production code branch"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    with tempfile.TemporaryDirectory(prefix="aster-process-recovery-") as raw:
        workspace = Path(raw)
        for name, operation in (
            ("waiting_human_process_restart", lambda: waiting_restart(workspace / "waiting")),
            ("retrieval_pause_process_restart", lambda: retrieval_restart(workspace / "retrieval")),
            ("crash_after_ticket_commit_before_checkpoint", lambda: commit_crash(workspace / "commit", workspace)),
        ):
            stamp = time.perf_counter()
            try:
                detail = operation()
                cases.append({"name": name, "passed": True, **detail,
                              "elapsed_ms": round((time.perf_counter() - stamp) * 1000, 2)})
            except Exception as error:
                cases.append({"name": name, "passed": False,
                              "detail": f"{type(error).__name__}: {error}",
                              "elapsed_ms": round((time.perf_counter() - stamp) * 1000, 2)})
            print(f"{'PASS' if cases[-1]['passed'] else 'FAIL'} {name}", flush=True)
            if not cases[-1]["passed"]:
                print(cases[-1]["detail"], flush=True)
    report = {"generated_at": datetime.now(timezone.utc).isoformat(),
              "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
              "method": "Real uvicorn OS subprocess termination and restart, isolated temporary data directories, offline demo mode",
              "passed": sum(case["passed"] for case in cases), "total": len(cases), "cases": cases}
    (output / "process_recovery.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 跨进程恢复验证", "", f"通过 {report['passed']} / {report['total']} 项。", "",
             "方法：真实启动和终止本脚本创建的 uvicorn 子进程，使用隔离临时数据目录和离线演示模式。", "",
             "| 场景 | 结果 | 说明 |", "| --- | --- | --- |"]
    for case in cases:
        detail = case["detail"].replace("|", "/").replace("\n", " ")
        lines.append(f"| {case['name']} | {'通过' if case['passed'] else '失败'} | {detail} |")
    lines.extend(["", "报告验证本机单进程实现，不能推广为分布式容错、真实设备故障或外部模型供应商的可靠性指标。", ""])
    (output / "process_recovery.md").write_text("\n".join(lines), encoding="utf-8")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
