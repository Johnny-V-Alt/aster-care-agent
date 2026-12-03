"""Checkpointed SOP with model routing, grounded retrieval and interruptible effects."""
import re
import sqlite3
import threading
import time
from typing import TypedDict, Any

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.sqlite import SqliteSaver

from .provider import Provider
from .store import now


class SupportState(TypedDict, total=False):
    run_id: str
    session_id: str
    message: str
    intent: str
    query: str
    needs_device: bool
    ticket_requested: bool
    device_id: str
    customer_id: str
    device: dict
    order: dict
    citations: list
    evidence_strength: float
    approved: bool
    approval_note: str
    ticket: dict | None
    answer: str
    provider_used: str


class Workflow:
    def __init__(self, settings, store, retriever, tools):
        self.settings, self.store, self.retriever, self.tools = settings, store, retriever, tools
        self.provider = Provider(settings)
        self.connection = sqlite3.connect(settings.data_dir / "checkpoints.sqlite3", check_same_thread=False, timeout=15)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.checkpointer = SqliteSaver(self.connection)
        self.locks = {}
        self.lock_guard = threading.Lock()
        graph = StateGraph(SupportState)
        for name in ("plan","retrieve","collect_device","inspect","decide","approval","act","compose"):
            graph.add_node(name,getattr(self,name))
        graph.add_edge(START,"plan")
        graph.add_edge("plan","retrieve")
        graph.add_edge("retrieve","collect_device")
        graph.add_edge("collect_device","inspect")
        graph.add_edge("inspect","decide")
        graph.add_conditional_edges("decide",lambda s:"approval" if s.get("ticket_requested") else "compose")
        graph.add_edge("approval","act")
        graph.add_edge("act","compose")
        graph.add_edge("compose",END)
        self.graph = graph.compile(checkpointer=self.checkpointer)

    def close(self):
        self.connection.close()

    def _lock(self, run_id):
        with self.lock_guard:
            return self.locks.setdefault(run_id,threading.Lock())

    def trace(self, state, node, message, **extra):
        self.store.event(state["run_id"],"trace",node,{"message":message,**extra})

    def plan(self, state):
        message = state["message"]
        history = [m for m in self.store.messages(state["session_id"]) if m["run_id"]!=state["run_id"]]
        context = message
        if any(x in message for x in ("还是","仍然","没用","不行","上述","刚才","继续")):
            context = " ".join(m["content"][:500] for m in history[-4:] if m["role"]=="user") + " " + message
        lower = context.lower()
        intent = "unknown"
        groups = [
            ("returns",("退货","退款","七天","7天","换货")),
            ("warranty",("保修","质保","发票","维修","订单")),
            ("reset",("恢复出厂","重置","reset")),
            ("power",("电源","不亮","开不了机","没电","发热","冒烟","供电")),
            ("led",("指示灯","灯闪","灯常亮","红灯","蓝灯","绿灯")),
            ("network",("连不上","连接不上","网络","联网","离线","掉线","wifi","wi-fi","配网","路由器","2.4","5ghz")),
            ("firmware",("固件","升级","更新","回滚","降级","版本")),
            ("general",("规格","型号","产品","网关","支持","手册")),
        ]
        for category, words in groups:
            if any(word in lower for word in words):
                intent = category
                break
        foreign = any(x in lower for x in ("小米","华为","iphone","打印机","空调","股票","天气","做饭","编程","电池","蓝牙音箱"))
        if foreign:
            intent = "unknown"
        hazardous = any(x in message for x in ("冒烟", "焦味", "烧焦", "进水", "液体进入", "外壳破损"))
        if hazardous:
            intent = "safety"
        wants = any(x in message for x in ("工单","转人工","找人工","人工客服","人工处理"))
        conditional = any(x in message for x in ("解决不了就","不行就","如果","再建","先不要"))
        unresolved = bool(history) and any(x in message for x in ("还是不行","仍然不行","没解决","没有解决","没用"))
        needs = intent in {"network","power","firmware","led","warranty","returns"} and not any(x in message for x in ("有哪些","有什么","是否支持","支持吗","规定","政策","多少天","多久","怎么重置","如何重置"))
        plan = {"intent":intent,"query":context[-1800:],"needs_device":needs,
                "ticket_requested":(wants and not conditional) or unresolved,"provider_used":"demo"}
        run = self.store.run(state["run_id"])
        if self.settings.mode == "llm" and run["fault"] != "llm_unavailable":
            try:
                remote = self.provider.plan(message,history)
                if foreign:
                    remote.update(intent="unknown",needs_device=False)
                # Explicit user boundaries always win over a model-proposed action.
                if conditional:
                    remote["ticket_requested"] = False
                if hazardous:
                    remote.update(intent="safety",needs_device=False)
                plan.update(remote,provider_used="llm")
                self.trace(state,"plan","模型通过 plan_support 工具返回结构化路由",intent=plan["intent"])
            except Exception as exc:
                self.trace(state,"plan","模型路由不可用，降级为本地规则；未调用外部写工具",error_code=type(exc).__name__)
        else:
            self.trace(state,"plan","本地演示规则完成任务路由",intent=intent)
        if run["fault"] == "llm_unavailable":
            self.trace(state,"plan","已注入模型不可用故障，使用可追溯资料回退",error_code="INJECTED_LLM_OUTAGE")
        match = re.search(r"DEV-\d{4}",message,re.I)
        plan["device_id"] = match.group().upper() if match else state.get("device_id","")
        return plan

    def retrieve(self, state):
        run = self.store.run(state["run_id"])
        stamp = time.perf_counter()
        docs = self.retriever.search(state["query"],mode=run["retrieval_mode"],top_k=6)
        # Keep neighboring technical evidence, but do not answer a network fault
        # with a coincidentally matched warranty/return policy. Raw retrieval
        # baselines remain unfiltered in the evaluation laboratory.
        categories = {
            "network":{"network","firmware","device","led","product"},
            "power":{"power","safety","product"},
            "firmware":{"firmware","network","led"},
            "led":{"led","firmware"},
            "reset":{"reset"},
            "warranty":{"warranty","order","invoice"},
            "returns":{"returns","order"},
        }.get(state["intent"])
        if categories:
            docs = [d for d in docs if d.get("category") in categories]
        docs = docs[:3]
        if state["intent"] == "safety":
            # Safety instructions must not be mixed with ordinary reboot/reset steps.
            docs = [d for d in self.retriever.documents if d.get("active",True) and d["id"] == "KB-014"]
        strength = self.retriever.relevance(state["query"],docs)
        if state["intent"] == "unknown":
            docs, strength = [], 0.0
        self.trace(state,"retrieve","已检索并保存证据快照",mode=run["retrieval_mode"],backend=self.retriever.backend,
                   document_ids=[d["id"] for d in docs],evidence_strength=round(strength,3),elapsed_ms=round((time.perf_counter()-stamp)*1000,2))
        return {"citations":docs,"evidence_strength":strength}

    def collect_device(self, state):
        run = self.store.run(state["run_id"])
        if run["fault"] == "pause_after_retrieve":
            # Interrupt persists exact checkpoint. It is a controlled fault, NOT a process crash.
            self.trace(state,"collect_device","检索完成后暂停；可关闭并重启服务验证检查点恢复")
            interrupt({"kind":"checkpoint_pause","message":"已在检索后保存检查点。可以重启服务，再点击继续任务。"})
        device_id = state.get("device_id","")
        must_check_device = state.get("needs_device") or state.get("ticket_requested")
        if must_check_device and (not device_id or not self.tools.owns_device(state["customer_id"],device_id)):
            result = interrupt({"kind":"missing_info","message":"请提供属于当前演示客户的设备编号，例如 DEV-1001。","fields":["device_id"]})
            device_id = result.get("device_id","")
            if not self.tools.owns_device(state["customer_id"],device_id):
                raise ValueError("设备不存在或不属于当前客户")
            self.store.set_device(state["session_id"],device_id)
        if device_id and self.tools.owns_device(state["customer_id"],device_id):
            self.store.set_device(state["session_id"],device_id)
        return {"device_id":device_id}

    def inspect(self, state):
        if not state.get("needs_device"):
            self.trace(state,"inspect","当前问题不需要读取客户设备")
            return {"device":{},"order":{}}
        device = self.tools.lookup_device(state["run_id"],state["customer_id"],state["device_id"])
        order = self.tools.lookup_order(state["run_id"],state["customer_id"],device["order_id"])
        return {"device":device,"order":order}

    def decide(self, state):
        self.trace(state,"decide","需要人工审批后建单" if state.get("ticket_requested") else "根据资料与工具结果生成答复",
                   evidence_gate="supported" if state.get("citations") and state.get("evidence_strength",0)>=0.16 else "insufficient")
        return {}

    def approval(self, state):
        result = interrupt({"kind":"ticket_approval","message":"是否将本次问题和设备信息提交到演示工单？确认后创建一张工单。","fields":["approved","note"]})
        self.trace(state,"approval","用户已确认创建工单" if result.get("approved") else "用户取消建单")
        return {"approved":bool(result.get("approved")),"approval_note":str(result.get("note", ""))[:1000]}

    def act(self, state):
        if not state.get("approved"):
            return {"ticket":None}
        # This node may replay after a crash. Business DB run_id uniqueness protects the effect.
        ticket = self.tools.create_ticket(state["run_id"],state.get("device_id", ""),state["message"],state.get("approval_note",""))
        return {"ticket":ticket}

    def _demo_answer(self, state):
        docs = state.get("citations",[])
        ticket = state.get("ticket")
        if ticket:
            return f"已创建演示工单 {ticket['id']}，状态为待处理。问题与排查记录已保存，坐席可在工单中心跟进。\n\n设备：{state.get('device_id') or '未指定'}。此操作只写入本地演示数据库，不会联系真实客服。"
        prefix = "已取消创建工单，本次没有新增工单。\n\n" if state.get("ticket_requested") and not state.get("approved") else ""
        if not docs or state.get("evidence_strength",0) < 0.16:
            return prefix + "现有 Aster Hub S1 资料不足以可靠回答这个问题。我不会据此推断其他产品或未记录的功能。请补充具体故障、指示灯状态和设备型号；需要时可以明确要求转人工。"
        parts = []
        device = state.get("device",{})
        if device:
            parts.append(f"已查询演示设备 {device['id']}：当前状态 {device['status']}，固件 {device['firmware']}，网络频段 {device['network_band']}。")
        if device.get("last_error") == "WIFI_BAND_UNSUPPORTED":
            parts.append("设备记录提示 Wi-Fi 频段不匹配，请优先核对连接的无线网络频段。")
        for doc in docs[:2]:
            parts.append(f"{doc['title']} [{doc['id']}]\n{doc['text']}")
        if state.get("order") and state["intent"] in {"warranty","returns"}:
            order=state["order"]
            parts.append(f"演示订单 {order['id']}：购买日期 {order['purchased_at']}，记录的保修截止日期 {order['warranty_until']}，退货窗口截止日期 {order['return_window_ends']}。这些日期记录不代表已经通过资格审核。")
        parts.append("完成上述排查后可以告诉我结果；如果仍未解决，我可以继续处理并在你确认后创建工单。")
        return prefix + "\n\n".join(parts)

    def compose(self, state):
        answer = self._demo_answer(state)
        used = "demo"
        run = self.store.run(state["run_id"])
        if state.get("provider_used")=="llm" and state.get("citations") and state.get("evidence_strength",0)>=0.16 and state.get("intent")!="safety" and run["fault"] != "llm_unavailable" and not state.get("ticket_requested"):
            try:
                context={k:state.get(k) for k in ("device","order","citations","ticket")}
                candidate,usage=self.provider.compose(state["message"],context,
                    lambda delta:self.store.event(state["run_id"],"answer_delta","compose",{"text":delta}))
                supplied={d["id"] for d in state["citations"]}
                cited=set(re.findall(r"KB-[A-Za-z0-9_-]+",candidate))
                if not cited or not cited <= supplied:
                    raise ValueError("模型引用缺失或引用了未提供的资料")
                answer,used=candidate,"llm"
                self.trace(state,"compose","模型流式生成完成，引用ID校验通过；语义正确性仍需评测",usage=usage)
            except Exception as exc:
                self.store.event(state["run_id"],"answer_reset","compose",{"message":"模型输出未通过检查或调用失败，改用完整资料摘录"})
                self.trace(state,"compose","回退至已检索资料摘录",error_code=type(exc).__name__)
        if used == "demo":
            self.store.event(state["run_id"],"answer_delta","compose",{"text":answer})
        self.trace(state,"compose","答复完成",provider=used)
        return {"answer":answer,"provider_used":used}

    def run(self, run_id, resume=None):
        lock=self._lock(run_id)
        if not lock.acquire(blocking=False):
            return
        stamp=time.perf_counter()
        try:
            run=self.store.run(run_id)
            if run["status"]=="completed":
                return
            self.store.update_run(run_id,status="running",error="",interrupt=None,started_at=run["started_at"] or now())
            self.store.event(run_id,"status","runtime",{"status":"running"})
            config={"configurable":{"thread_id":run_id},"recursion_limit":30}
            snapshot=self.graph.get_state(config)
            if resume is not None:
                inp=Command(resume=resume)
            elif snapshot.values:
                inp=None
            else:
                session=self.store.session(run["session_id"])
                inp={"run_id":run_id,"session_id":session["id"],"message":run["message"],
                     "customer_id":session["customer_id"],"device_id":session.get("device_id") or ""}
            result=self.graph.invoke(inp,config)
            snapshot=self.graph.get_state(config)
            waiting=[]
            for task in snapshot.tasks:
                waiting.extend(task.interrupts)
            if waiting:
                payload=waiting[0].value
                status="interrupted" if payload["kind"]=="checkpoint_pause" else "waiting_human"
                self.store.update_run(run_id,status=status,interrupt=payload,citations=result.get("citations",[]),latency_ms=round((time.perf_counter()-stamp)*1000,2))
                self.store.event(run_id,"status","runtime",{"status":status,"interrupt":payload})
            else:
                answer=result.get("answer","")
                citations=result.get("citations",[])
                self.store.save_answer(run_id,answer,citations)
                self.store.update_run(run_id,status="completed",answer=answer,citations=citations,ticket=result.get("ticket"),interrupt=None,
                                      completed_at=now(),latency_ms=round((time.perf_counter()-stamp)*1000,2))
                self.store.event(run_id,"status","runtime",{"status":"completed"})
            final=self.store.run(run_id)
            self.store.event(run_id,"done","runtime",{"run_id":run_id,"status":final["status"]})
        except Exception as exc:
            # No raw provider errors/URLs/keys are persisted or sent to the browser.
            from .tools import ToolFailure
            public=str(exc) if isinstance(exc,(ToolFailure,PermissionError,ValueError)) and "Provider" not in str(exc) else "任务执行中断，已保存检查点。请查看执行记录并重试。"
            self.store.update_run(run_id,status="failed",error=public[:300],latency_ms=round((time.perf_counter()-stamp)*1000,2))
            self.store.event(run_id,"error","runtime",{"message":public[:300],"error_code":type(exc).__name__})
            self.store.event(run_id,"done","runtime",{"run_id":run_id,"status":"failed"})
        finally:
            lock.release()

    def interrupted_payload(self, run_id):
        config={"configurable":{"thread_id":run_id}}
        snapshot=self.graph.get_state(config)
        for task in snapshot.tasks:
            if task.interrupts:
                return task.interrupts[0].value
        return None
