# Aster Care · 可恢复的企业售后 Agent

基于 FastAPI、LangGraph 与 SQLite 的售后工作台，围绕虚构智能网关 Aster Hub S1，串联知识检索、设备／订单查询、人工审批、幂等工单和任务恢复。

[架构与状态流](docs/ARCHITECTURE.md) · [完整演示步骤](docs/DEMO.md) · [验证记录](docs/VALIDATION.md) · [检索评测](docs/EVALUATION.md) · [简历与面试材料](docs/PORTFOLIO.md)

![Aster Care 工作台实际运行截图](reports/screenshots/02-answer-and-evidence.png)

## 重点展示

- LangGraph checkpoint 与 `interrupt` 保存执行状态，人工补充信息或批准后继续。
- 在等待人工确认、检索后暂停、工单提交后节点返回前终止进程，再重启验证恢复。
- 业务数据库通过幂等键与唯一约束，保证已提交工单重放时不重复创建。
- BM25、TF-IDF/SVD、RRF和启发式重排对照，包含正样本误拒绝和负样本漏拦截记录。
- SSE执行轨迹、工单和知识库界面；默认规则演示无需模型密钥，可选OpenAI兼容服务。

## 已提交证据与边界

| 范围 | 结果与口径 |
| --- | --- |
| 自动检查 | 49项业务、接口、检索与模型协议测试；模型响应使用可控模拟 |
| 实际进程恢复 | 3项独立进程终止／重启案例，包含提交后重放不重复建单 |
| 检索基准 | 26条模拟知识、71题，其中63题可回答；混合Recall@3约96.83% |
| 重排取舍 | 启发式重排MRR提升，但Recall@3低于纯混合；非神经重排模型 |
| 尚待验证 | 真实生成模型质量、预训练embedding／神经重排收益、容器实机运行与生产部署 |

本版主要是LangGraph固定售后流程，模型提供结构化路由与回答，尚未形成完整的动态工具执行循环。以上数字属于已提交版本、自建数据与本机环境，不是生产任务成功率。单机SQLite验证不能推广为分布式执行保证。

## 快速开始

需要 Python 3.11 或以上版本。首次安装依赖需要网络，默认演示运行不需要联网。启动脚本明确使用官方 PyPI 索引 `https://pypi.org/simple`，避免本机配置的镜像缺包；Windows 可用 `-IndexUrl`，Linux 可用 `ASTER_PIP_INDEX_URL` 指定自己的索引。

Windows PowerShell：

```powershell
cd path\to\aftercare-agent
.\start.ps1
```

如果执行策略禁止运行脚本，直接运行以下命令即可，无需改变系统执行策略：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://pypi.org/simple -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8765
```

macOS / Linux：

```bash
sh start.sh
```

打开 [本地工作台](http://127.0.0.1:8765)。[接口文档](http://127.0.0.1:8765/docs)可以直接试用 API。默认模拟客户是 `C1001`，设备是 `DEV-1001`。

服务以前台方式运行，按 `Ctrl+C` 停止。会话、任务、工单、执行事件和 LangGraph 检查点保存到 `runtime/`；重新启动后继续读取这些记录。更换 `CARE_DATA_DIR` 相当于切换数据工作区。

## 演示什么

| 页面 | 可验证行为 |
| --- | --- |
| 服务工作台 | 多轮排障、证据引用、设备与订单查询、执行轨迹、人工处理后继续 |
| 工单中心 | 工单创建、状态流转、备注；重试时保持业务操作幂等 |
| 知识库 | 查看、增加、编辑、发布或下架文档，检索结果随之更新 |
| 评测实验室 | 对比三种检索方式；选择故障注入，查看实际报告 |

建议先发送：

> 我的 Aster Hub S1 更新后连不上 Wi-Fi，设备编号 DEV-1001，请帮我排查。

接着发送：

> 这些方法都试过了，还是不行，请帮我创建工单。

查看人工确认卡片、批准或拒绝，再检查执行轨迹和工单中心。更多完整操作见 [演示脚本](docs/DEMO.md)。

## 技术实现

- **FastAPI + Pydantic**：请求验证、会话与工单 API、SSE 事件。
- **LangGraph + SQLite checkpoint**：有状态工作流、人工中断、重启后的继续执行。
- **SQLite**：业务记录和持久化事件；幂等键防止请求重放产生重复业务操作。
- **检索**：本地 TF-IDF/SVD 向量、BM25、RRF 融合，以及可解释的本地启发式重排；可选配置外部 embedding 服务。
- **界面**：无构建依赖的 HTML/CSS/JavaScript，本地可用，包含工作台、工单、知识库与评测视图。
- **pytest**：面向业务结果的接口与恢复测试；固定数据集上的检索对照评测。

本地向量是用于可复现演示的统计表示，重排也是本地启发式规则。它们没有被表述为预训练语义模型或神经 cross-encoder。检索参数、评测数据规模和具体实现以代码与生成报告为准。

架构、模块责任与取舍见 [架构说明](docs/ARCHITECTURE.md)。

## 配置模型接口

将 `.env.example` 复制为 `.env`，填写以下配置并重启：

```dotenv
CARE_MODE=llm
LLM_BASE_URL=https://your-provider.example/v1
LLM_API_KEY=your-key
LLM_MODEL=your-model-id
```

选择支持 chat completion 和工具调用的 OpenAI 兼容接口。密钥只在后端读取，不进入浏览器代码或示例报告。不要将 `.env` 提交到版本控制。

如需外部 embedding，再配置 `EMBEDDING_BASE_URL`、`EMBEDDING_API_KEY`、`EMBEDDING_MODEL`。留空时使用本地向量。外部模型的质量、费用、延迟和供应商兼容性需要用自己的配置单独验证；本项目离线报告不能代表外部模型效果。

## 运行测试与评测

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts/evaluate_retrieval.py --output-dir reports
.\.venv\Scripts\python.exe scripts/verify_process_recovery.py --output-dir reports
```

Linux 使用 `.venv/bin/python` 替代上述解释器路径。也可以在评测实验室生成报告。阅读 [评测说明](docs/EVALUATION.md)，区分检索命中、任务完成与工具调用成功。

提交的 `reports/` 是随项目附带的实际运行记录。它们描述本地环境、自建模拟知识库和项目测试集，不代表真实企业上线指标。

随交付版本的知识库包含 **26** 条文档，检索集包含 **71** 条问题（63条有标注证据，8条不支持或含糊问题）。本次 Recall@3 为 vector **0.936508**、hybrid **0.968254**、hybrid_rerank **0.952381**；MRR@3 分别为 **0.828042 / 0.862434 / 0.894180**。重排提高了首条相关结果的排名，但相对纯混合检索降低了 Recall@3，不能称为所有指标都改善。完整限制见 [验证记录](docs/VALIDATION.md)。

网页中的测试通过数来自随交付包保存的验证报告，属于该版本的历史运行结果；点击检索评测不会重新运行全部接口、模型适配和跨进程测试。

## Docker

```bash
docker compose up --build
```

仍访问 `http://127.0.0.1:8765`。数据目录挂载到 `./runtime`。需要 Docker Engine 和 Compose；Docker 构建是否在交付环境实测，会记录在验证报告中。

## 项目目录

```text
app/              API、工作流、业务工具、存储、模型适配、检索和界面
data/             模拟知识库、检索问题和相关配置
scripts/          可复现评测脚本
tests/            业务与故障恢复测试
reports/          实际执行生成的评测和验证记录
docs/             架构、API、演示、评测、简历与面试说明
runtime/          本地运行数据，首次启动生成，不提交
```

## 当前边界

这是单机作品项目，使用模拟外部系统。在线大模型并非离线模式的前提条件，默认模式的规划和回答包含规则逻辑。SQLite 和单进程调度适合本地演示；多租户权限、高可用、分布式任务所有权、真实设备接入和企业部署需要进一步设计及验证。

本项目的价值是把一个有明确边界的售后流程做成可以运行、暂停、恢复和测量的系统。[简历与面试材料](docs/PORTFOLIO.md)提供了如何基于实测结果描述贡献的方法。
