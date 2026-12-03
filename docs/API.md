# API 速查

默认地址 `http://127.0.0.1:8765`。交互式完整 schema 位于 `/docs`，它由实际代码生成，字段约束以该 schema 为准。下表描述本项目的主要约定。

## 会话和消息

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 模式、模型、检索后端、版本和健康状态 |
| GET | `/api/demo` | 模拟客户、设备与示例问题 |
| GET | `/api/metrics` | 本地工作区实际任务统计 |
| GET | `/api/sessions` | 会话列表，返回 `items` |
| POST | `/api/sessions` | 新建会话 |
| GET | `/api/sessions/{session_id}` | 会话、消息与任务记录 |
| POST | `/api/sessions/{session_id}/messages` | 提交消息并创建异步任务 |

新建会话：

```json
{"customer_id":"C1001","device_id":"DEV-1001"}
```

提交消息：

```json
{
  "message":"更新后连接不上 Wi-Fi，请查询设备状态并帮我排查。",
  "request_id":"demo-unique-request-001",
  "retrieval_mode":"hybrid_rerank",
  "fault":"none"
}
```

`request_id` 应由调用方为一次逻辑提交生成，并在网络重试时复用。一个新问题应使用新键。不要通过反复生成新键模拟同一请求的重试。

## 任务

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/runs/{run_id}` | 当前状态、回答、证据、人工中断和执行事件 |
| GET | `/api/runs/{run_id}/events` | SSE 执行流 |
| POST | `/api/runs/{run_id}/resume` | 提交人工输入，恢复等待或中断任务 |
| POST | `/api/runs/{run_id}/retry` | 对可重试任务继续执行 |

人工批准：

```json
{"approved":true,"note":"已完成基础排查，授权创建工单。"}
```

人工拒绝：

```json
{"approved":false,"note":"暂不创建，用户稍后继续排查。"}
```

补充设备信息：

```json
{"device_id":"DEV-1001","note":"已核对设备标签。"}
```

任务终态与人工等待需分别处理：`waiting_human` 不是任务失败。界面不能在收到该状态后继续自动批准。

SSE 事件包含事件 ID、类型、节点、数据和创建时间。事件类型包括 `trace`、`answer_delta`、`answer_reset`、`status`、`done`、`error`。`answer_reset`表示已流出的模型草稿被撤回，最终使用经过回退处理的结果。应先读取最终任务记录再展示最终结果，避免把网络中途断开当成业务成功。

## 工单与知识库

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/tickets` | 工单列表 |
| PATCH | `/api/tickets/{ticket_id}` | 状态和备注更新 |
| GET | `/api/knowledge` | 知识文档列表 |
| POST | `/api/knowledge` | 新增文档 |
| PATCH | `/api/knowledge/{document_id}` | 编辑、发布、下架 |
| POST | `/api/search` | 独立检索实验 |

工单更新示例：

```json
{"status":"in_progress","note":"已转二线工程师。"}
```

新增知识：

```json
{"title":"S1 配网补充说明","text":"这里填写可独立引用的产品说明。","category":"network"}
```

下架知识：

```json
{"active":false}
```

检索：

```json
{"query":"更新后连接不上 Wi-Fi","mode":"hybrid_rerank","top_k":3}
```

支持的检索模式为 `vector`、`hybrid`、`hybrid_rerank`。返回 `items`、后端标识、模式和本次耗时。

## 评测与故障注入

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/evaluation/latest` | 最新实际报告，尚未运行时 `report` 为 null |
| POST | `/api/evaluation` | 运行项目评测并返回报告 |

消息的 `fault` 可选值：

| 值 | 模拟的问题 |
| --- | --- |
| `none` | 正常执行 |
| `device_timeout_once` | 设备查询第一次超时 |
| `ticket_timeout_after_commit` | 工单已提交，响应返回前超时 |
| `pause_after_retrieve` | 检索后主动中断，便于检查恢复 |
| `tool_unavailable` | 工具不可用 |
| `llm_unavailable` | 模型调用不可用 |

这些是受控模拟故障，用于验证本地实现的行为。它们不能替代真实网络、数据库和供应商的故障测试。

评测接口的`reliability`来自交付目录`reports/reliability.json`，属于该版本的历史验证快照，包含业务、检索和模型适配协议检查。点击网页评测只重新计算检索结果，不会重跑pytest和跨进程验证。该通过数不等于当前机器的测试结果或真实线上可靠性。
