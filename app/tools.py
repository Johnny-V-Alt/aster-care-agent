"""Allowlisted, scoped tools over fictional fixture data."""
import json
from pathlib import Path
import time

from .config import ROOT


class ToolFailure(RuntimeError):
    pass


class Tools:
    def __init__(self, store):
        self.store = store
        self.fixture = json.loads((ROOT / "data" / "business.json").read_text(encoding="utf-8"))

    def customer_exists(self, customer_id):
        return any(x["id"] == customer_id for x in self.fixture["customers"])

    def owns_device(self, customer_id, device_id):
        return any(x["id"]==device_id and x["customer_id"]==customer_id for x in self.fixture["devices"])

    def lookup_device(self, run_id, customer_id, device_id):
        run = self.store.run(run_id)
        for attempt in range(1, 4):
            stamp = time.perf_counter()
            try:
                if run["fault"] == "tool_unavailable" and not self.store.fault_used(run_id,"tool_service_restored"):
                    raise TimeoutError("Injected persistent tool outage")
                if run["fault"] == "device_timeout_once" and self.store.consume_fault(run_id,"device_timeout_once"):
                    raise TimeoutError("Injected first device lookup timeout")
                device = next((x for x in self.fixture["devices"] if x["id"]==device_id and x["customer_id"]==customer_id),None)
                if device is None:
                    raise PermissionError("设备不存在或不属于当前演示客户")
                self.store.event(run_id,"trace","lookup_device",{"message":"设备状态查询成功","attempt":attempt,"elapsed_ms":round((time.perf_counter()-stamp)*1000,2),"result":device})
                return device
            except TimeoutError:
                self.store.event(run_id,"trace","lookup_device",{"message":"设备查询超时，准备重试" if attempt<3 else "设备查询暂不可用","attempt":attempt,"error_code":"TOOL_TIMEOUT","elapsed_ms":round((time.perf_counter()-stamp)*1000,2)})
                if attempt == 3:
                    raise ToolFailure("设备服务暂不可用，状态尚未确认。请恢复服务后重试。")
                time.sleep(0.05 * 2**(attempt-1))

    def lookup_order(self, run_id, customer_id, order_id):
        order = next((x for x in self.fixture["orders"] if x["id"]==order_id and x["customer_id"]==customer_id),None)
        if order is None:
            raise PermissionError("订单不存在或不属于当前演示客户")
        self.store.event(run_id,"trace","lookup_order",{"message":"订单记录查询成功；日期仅供人工审核参考","result":order})
        return order

    def create_ticket(self, run_id, device_id, summary, note):
        run = self.store.run(run_id)
        session = self.store.session(run["session_id"])
        if device_id and not self.owns_device(session["customer_id"],device_id):
            raise PermissionError("设备不存在或不属于当前客户，不能创建关联工单")
        for attempt in range(1, 4):
            ticket, created = self.store.create_ticket(run_id, device_id, summary, note)
            if run["fault"] == "ticket_timeout_after_commit" and self.store.consume_fault(run_id,"ticket_timeout_after_commit"):
                self.store.event(run_id,"trace","create_ticket",{"message":"模拟工单已提交但响应丢失，使用同一幂等键重试","attempt":attempt,"error_code":"TIMEOUT_AFTER_COMMIT"})
                time.sleep(0.05)
                continue
            self.store.event(run_id,"trace","create_ticket",{"message":"工单已创建" if created else "幂等重试命中已有工单，未重复创建","attempt":attempt,"created":created,"ticket_id":ticket["id"],"idempotency_key":run_id})
            return ticket
        raise ToolFailure("工单结果待核实，请重试原任务")
