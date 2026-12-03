"""Local-first FastAPI application. Run: python -m uvicorn app.main:app."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import asyncio
import json
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, Header, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict

from . import __version__
from .config import ROOT, Settings
from .store import Store, uid, now, dumps
from .tools import Tools
from .workflow import Workflow
from .retrieval import Retriever

Mode = Literal["vector","hybrid","hybrid_rerank"]
Fault = Literal["none","device_timeout_once","ticket_timeout_after_commit","pause_after_retrieve","tool_unavailable","llm_unavailable"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionIn(StrictModel):
    customer_id: str = Field(default="C1001",min_length=1,max_length=64)
    device_id: str | None = Field(default="DEV-1001",max_length=64)


class MessageIn(StrictModel):
    message: str = Field(min_length=1,max_length=4000)
    request_id: str = Field(default_factory=lambda:uuid.uuid4().hex,min_length=1,max_length=128)
    retrieval_mode: Mode = "hybrid_rerank"
    fault: Fault = "none"


class ResumeIn(StrictModel):
    approved: bool | None = None
    note: str = Field(default="",max_length=1000)
    device_id: str | None = Field(default=None,max_length=64)
    resolved: bool | None = None


class TicketIn(StrictModel):
    status: Literal["open","in_progress","resolved"]
    note: str = Field(default="",max_length=1000)


class KnowledgeIn(StrictModel):
    title: str = Field(min_length=2,max_length=120)
    text: str = Field(min_length=5,max_length=12000)
    category: str = Field(default="general",min_length=1,max_length=64)


class KnowledgePatch(StrictModel):
    title: str | None = Field(default=None,min_length=2,max_length=120)
    text: str | None = Field(default=None,min_length=5,max_length=12000)
    category: str | None = Field(default=None,min_length=1,max_length=64)
    active: bool | None = None


class SearchIn(StrictModel):
    query: str = Field(min_length=1,max_length=2000)
    mode: Mode = "hybrid_rerank"
    top_k: int = Field(default=4,ge=1,le=10)


def create_app(data_dir=None):
    settings=Settings.from_env(data_dir)
    tasks=set()
    pending=set()
    dispatch_lock=threading.Lock()
    evaluation_lock=asyncio.Lock()

    async def dispatch(application,run_id,resume=None):
        with dispatch_lock:
            if run_id in pending:
                return
            pending.add(run_id)
        async def execute():
            try:
                await asyncio.to_thread(application.state.workflow.run,run_id,resume)
            finally:
                with dispatch_lock:
                    pending.discard(run_id)
        task=asyncio.create_task(execute())
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def wait_published_task(run_id):
        # The graph publishes a terminal/waiting state just before its worker exits.
        # Give that worker time to release its lock before accepting an immediate resume.
        for _ in range(200):
            with dispatch_lock:
                busy = run_id in pending
            if not busy:
                return
            await asyncio.sleep(.01)
        raise HTTPException(409,"任务仍在保存状态，请稍后重试")

    @asynccontextmanager
    async def lifespan(application):
        store=Store(settings.data_dir)
        store.seed_knowledge(json.loads((ROOT / "data" / "knowledge.json").read_text(encoding="utf-8")))
        retriever=await asyncio.to_thread(Retriever,store.knowledge(),settings.embedding_config)
        tools=Tools(store)
        workflow=Workflow(settings,store,retriever,tools)
        application.state.store=store
        application.state.retriever=retriever
        application.state.tools=tools
        application.state.workflow=workflow
        application.state.settings=settings
        # Runs interrupted by process termination retain queued/running status.
        # Replaying a checkpoint is safe because write effects use a stable key.
        for run in store.runs():
            if run["status"] in {"queued","running"}:
                store.event(run["id"],"trace","recovery",{"message":"服务启动后发现未完成任务，从持久化检查点恢复"})
                await dispatch(application,run["id"])
        yield
        if tasks:
            await asyncio.gather(*list(tasks),return_exceptions=True)
        workflow.close()

    application=FastAPI(title="Aster Care · Recoverable Support Agent",version=__version__,lifespan=lifespan)

    def store():
        return application.state.store

    def require_session(session_id):
        session=store().session(session_id)
        if not session:
            raise HTTPException(404,"会话不存在")
        return session

    def require_run(run_id):
        run=store().run(run_id)
        if not run:
            raise HTTPException(404,"任务不存在")
        return run

    @application.get("/api/health")
    def health():
        return {"status":"ok","mode":settings.mode,"llm_configured":settings.llm_configured,
                "model":settings.llm_model if settings.mode=="llm" else "本地规则演示",
                "embedding_backend":application.state.retriever.backend,
                "product":"Aster Hub S1","version":__version__,"synthetic_data":True,
                "notice":"本地单工作区演示；客户、订单、设备、政策均为虚构数据"}

    @application.get("/api/demo")
    def demo():
        return {"customer_id":"C1001","device_id":"DEV-1001","samples":[
            {"title":"更新后无法联网","message":"我的 Aster Hub S1 更新后连不上网，请帮我排查。"},
            {"title":"查询保修记录","message":"帮我查一下设备的保修和订单记录。"},
            {"title":"转人工建工单","message":"我已尝试重新配网，还是不行，请帮我建工单。"},
            {"title":"超时后幂等建单","message":"设备仍然离线，请创建工单。","fault":"ticket_timeout_after_commit"},
            {"title":"暂停与重启恢复","message":"网关更新后无法联网，请帮我诊断。","fault":"pause_after_retrieve"},
        ]}

    @application.get("/api/sessions")
    def sessions():
        return {"items":store().sessions()}

    @application.post("/api/sessions",status_code=201)
    def new_session(body:SessionIn):
        tools=application.state.tools
        if not tools.customer_exists(body.customer_id):
            raise HTTPException(422,"未知演示客户")
        if body.device_id and not tools.owns_device(body.customer_id,body.device_id):
            raise HTTPException(422,"设备不存在或不属于当前演示客户")
        return store().create_session(body.customer_id,body.device_id)

    @application.get("/api/sessions/{session_id}")
    def session_detail(session_id:str):
        session=require_session(session_id)
        return {"session":session,"messages":store().messages(session_id),"runs":store().runs(session_id)}

    @application.post("/api/sessions/{session_id}/messages",status_code=202)
    async def message(session_id:str,body:MessageIn):
        require_session(session_id)
        if not body.message.strip():
            raise HTTPException(422,"消息不能为空")
        try:
            run,created=store().create_run(session_id,body.request_id,body.message.strip(),body.retrieval_mode,body.fault)
        except ValueError as exc:
            raise HTTPException(409,str(exc)) from exc
        if created:
            store().event(run["id"],"status","runtime",{"status":"queued"})
            await dispatch(application,run["id"])
        return run

    @application.get("/api/runs/{run_id}")
    def run_detail(run_id:str):
        run=require_run(run_id)
        return {**run,"events":store().events(run_id)}

    @application.get("/api/runs/{run_id}/events")
    async def run_events(run_id:str,after:int=Query(default=0,ge=0),last_event_id:str|None=Header(default=None)):
        require_run(run_id)
        try:
            cursor=max(after,int(last_event_id or 0))
        except ValueError:
            raise HTTPException(422,"Last-Event-ID 必须为非负整数")
        if cursor<0:
            raise HTTPException(422,"Last-Event-ID 必须为非负整数")
        async def generate():
            nonlocal cursor
            heartbeats=0
            while True:
                events=store().events(run_id,cursor)
                for event in events:
                    cursor=event["id"]
                    yield f"id: {cursor}\nevent: {event['type']}\ndata: {dumps(event)}\n\n"
                current=store().run(run_id)
                if current["status"] not in {"queued","running"}:
                    yield f"event: done\ndata: {dumps({'type':'done','node':'runtime','data':{'run_id':run_id,'status':current['status']}})}\n\n"
                    break
                heartbeats+=1
                if heartbeats%50==0:
                    yield ": heartbeat\n\n"
                await asyncio.sleep(.1)
        return StreamingResponse(generate(),media_type="text/event-stream",headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})

    @application.post("/api/runs/{run_id}/resume",status_code=202)
    async def resume_run(run_id:str,body:ResumeIn):
        run=require_run(run_id)
        if run["status"] not in {"waiting_human","interrupted"}:
            raise HTTPException(409,"任务当前没有等待人工输入")
        payload=run["interrupt"] or {}
        if payload.get("kind")=="ticket_approval" and body.approved is None:
            raise HTTPException(422,"请明确批准或取消创建工单")
        if payload.get("kind")=="missing_info":
            session=require_session(run["session_id"])
            if not body.device_id or not application.state.tools.owns_device(session["customer_id"],body.device_id):
                raise HTTPException(422,"设备编号不存在或不属于当前演示客户")
        await wait_published_task(run_id)
        run=require_run(run_id)
        if run["status"] not in {"waiting_human","interrupted"}:
            raise HTTPException(409,"任务已经恢复，无需重复提交")
        store().update_run(run_id,status="queued")
        await dispatch(application,run_id,body.model_dump(exclude_none=True))
        return {**store().run(run_id),"events":store().events(run_id)}

    @application.post("/api/runs/{run_id}/retry",status_code=202)
    async def retry_run(run_id:str):
        run=require_run(run_id)
        if run["status"]=="completed":
            return run
        if run["status"] not in {"failed","interrupted"}:
            raise HTTPException(409,"当前任务无需重试")
        await wait_published_task(run_id)
        run=require_run(run_id)
        if run["status"] not in {"failed","interrupted"}:
            raise HTTPException(409,"任务已经恢复，无需重复提交")
        resume={} if run["status"]=="interrupted" else None
        # Clear only injected service outage, modeling restoration of that service.
        if run["fault"]=="tool_unavailable":
            store().consume_fault(run_id,"tool_service_restored")
            store().event(run_id,"trace","recovery",{"message":"已移除本次演示工具故障，从失败节点重试"})
        store().update_run(run_id,status="queued")
        await dispatch(application,run_id,resume)
        return {**store().run(run_id),"events":store().events(run_id)}

    @application.get("/api/tickets")
    def tickets():
        return {"items":store().tickets()}

    @application.patch("/api/tickets/{ticket_id}")
    def update_ticket(ticket_id:str,body:TicketIn):
        ticket=store().update_ticket(ticket_id,body.status,body.note)
        if not ticket:
            raise HTTPException(404,"工单不存在")
        return ticket

    @application.get("/api/knowledge")
    def knowledge():
        return {"items":store().knowledge()}

    @application.post("/api/knowledge",status_code=201)
    async def new_knowledge(body:KnowledgeIn):
        doc={**body.model_dump(),"id":uid("KB"),"source":"local://workspace","active":True,"version":1,"updated_at":now(),"synthetic":True}
        store().put_knowledge(doc)
        await asyncio.to_thread(application.state.retriever.replace_documents,store().knowledge())
        return doc

    @application.patch("/api/knowledge/{doc_id}")
    async def update_knowledge(doc_id:str,body:KnowledgePatch):
        doc=next((d for d in store().knowledge() if d["id"]==doc_id),None)
        if not doc:
            raise HTTPException(404,"文档不存在")
        changes=body.model_dump(exclude_none=True)
        if not changes:
            raise HTTPException(422,"至少提供一个更新字段")
        doc.update(changes)
        doc.update(version=int(doc.get("version",1))+1,updated_at=now())
        store().put_knowledge(doc)
        await asyncio.to_thread(application.state.retriever.replace_documents,store().knowledge())
        return doc

    @application.post("/api/search")
    async def search(body:SearchIn):
        started=time.perf_counter()
        items=await asyncio.to_thread(application.state.retriever.search,body.query,body.mode,body.top_k)
        return {"items":items,"backend":application.state.retriever.backend,"mode":body.mode,"latency_ms":round((time.perf_counter()-started)*1000,3)}

    @application.get("/api/metrics")
    def metrics():
        runs=store().runs()
        completed=[r for r in runs if r["status"]=="completed"]
        terminal=[r for r in runs if r["status"] in {"completed","failed"}]
        latencies=sorted(r["latency_ms"] for r in completed)
        p95=latencies[min(len(latencies)-1,int((len(latencies)-1)*.95))] if latencies else 0
        return {"sessions":len(store().sessions()),"tickets":len(store().tickets()),"runs":len(runs),"completed":len(completed),
                "waiting_human":sum(r["status"] in {"waiting_human","interrupted"} for r in runs),
                "p95_latency_ms":round(p95,2),"task_success_rate":round(len(completed)/len(terminal),4) if terminal else None,
                "metric_notice":"task_success_rate 为完成运行占终态运行比例，不代表回答正确率；延迟为最近一次执行段，不包含人工等待时间"}

    def latest_report():
        path=settings.data_dir / "reports" / "evaluation.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    @application.get("/api/evaluation/latest")
    def evaluation_latest():
        return {"report":latest_report()}

    @application.post("/api/evaluation")
    async def evaluation():
        if evaluation_lock.locked():
            raise HTTPException(409,"评测正在运行，请稍候")
        async with evaluation_lock:
            from scripts.evaluate_retrieval import evaluate
            rows=json.loads((ROOT / "data" / "eval_queries.json").read_text(encoding="utf-8"))
            # Support either flat list or explicit fixture metadata wrapper.
            if isinstance(rows,dict):
                rows=rows.get("queries",rows.get("items",[]))
            snapshot=await asyncio.to_thread(Retriever,store().knowledge(),settings.embedding_config)
            report=await asyncio.to_thread(evaluate,snapshot,rows)
            modes=[{"mode":mode,"query_count":report["query_count"],**values} for mode,values in report["summary"].items()]
            composed={"generated_at":now(),"retrieval":{"modes":modes,"backend":report["backend"],"query_count":report["query_count"],"methodology":report.get("methodology"),"details":report.get("details")},
                      "reliability":{"passed":0,"total":0,"cases":[],"notice":"可靠性独立测试请运行 pytest 与 scripts/verify_process_recovery.py，网页不伪造测试结果"}}
            verified=ROOT / "reports" / "reliability.json"
            if verified.exists():
                composed["reliability"]=json.loads(verified.read_text(encoding="utf-8"))
            directory=settings.data_dir / "reports"
            directory.mkdir(exist_ok=True)
            temporary=directory / "evaluation.tmp"
            temporary.write_text(json.dumps(composed,ensure_ascii=False,indent=2),encoding="utf-8")
            temporary.replace(directory / "evaluation.json")
            return {"report":composed}

    @application.get("/")
    def index():
        return FileResponse(ROOT / "app" / "static" / "index.html")

    application.mount("/static",StaticFiles(directory=str(ROOT / "app" / "static"),check_dir=False),name="static")
    return application


app=create_app()
