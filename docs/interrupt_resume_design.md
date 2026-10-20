# §28 中断与续跑（Interrupt / Resume）能力设计与落地方案

> 目标：让「任务执行」与「知识库检索」在**任何中断**之后都能继续，覆盖
> ① 用户主动结束 / 停止生成；② LLM 异常、超时、连接失败；③ 进程崩溃 / 重启；
> ④ 既有的等待人工介入（HITL 审批、澄清追问）。
>
> 本文只描述设计与落地步骤，不改动现有代码。所有引用均给出文件与符号名，便于逐条核对。

---

## §28.0 现状盘点

### §28.0.1 已经具备的能力（复用，不要重造）

| 能力 | 实现位置 | 说明 |
|---|---|---|
| 持久化检查点 | `agent/graph_builder.py::init_checkpointer()` → `AIOMySQLSaver` | 检查点落 **MySQL 业务库**，进程重启不丢 |
| 主图 thread | `api/routes/agent.py:193` | `thread_id = conversation_id` |
| 内层任务 Agent thread | `agent/nodes/task_node.py::_inner_thread_id()` | `f"{conv}::task_agent::{task_execution_id}"`，**稳定可复用** |
| 中断 ①：写操作审批 | `HumanInTheLoopMiddleware`（`_interrupt_on_config()`） | 载荷 `hitl_request`，恢复载荷 `{decisions:[...]}` |
| 中断 ②：澄清追问 | `agent/tools/agent_tool.py::ask_user()` | 载荷 `{"type":"clarification","questions":[...]}`，恢复载荷 `{answers}/{canceled}` |
| 恢复入口 | `POST /api/approval/{id}/decision`、`POST /api/agent/clarify/{id}/answer|cancel` | 经 `configurable.approval_resume` / `clarify_resume` 二次透传进内层 |
| 恢复配对护栏 | `_classify_resume_payload` / `_classify_interrupt` / `_match_resume_target` / `_build_resume_command` | 投递前一刻重新读悬挂中断，多中断按 `Command(resume={interrupt_id: value})` 定向投递 |
| 陈旧记录防护 | `_find_running_task(reject_stale=...)` + `_close_stale_running_tasks` | 按「内层检查点是否仍有悬挂中断」判活 |
| 断连轮询兜底 | `GET /api/agent/tasks/{task_execution_id}` | 前端离开会话后轮询任务状态 |
| 知识分支结果保活 | `knowledge_node` 的 `buffer` + `_recover_knowledge_branch` | LLM 超时/连接失败**保留已生成的部分回答**；并行模式可重跑补偿 |
| 检索缓存 | `cache_retrieve_enabled` / `rag/retrieval_cache.py` | 命中后**跳过 embedding 与向量检索**，只重跑生成 |

### §28.0.2 缺口清单（本文要解决的）

| # | 缺口 | 现状行为 | 影响 |
|---|---|---|---|
| G1 | **无显式取消接口** | 前端 `useChat.ts::stopGenerating()` 只做客户端 abort | 服务端协程被 `task.cancel()` 杀掉（`api/routes/agent.py:270-276`），但**任务记录停留在 `running`** → 僵尸记录 |
| G2 | **「断连继续跑」的注释与代码矛盾** | 注释声称断连后靠轮询兜底（即任务继续跑），但 `event_generator.finally` 直接 `task.cancel()` | 任务实际被停掉；`get_task_status` 的兜底价值大打折扣 |
| G3 | **无失败续跑入口** | 异常分支一律落 `status="failed"`（`task_node.py:1088-1181`） | 环境类故障（LLM 超时/网络抖动）与确定性失败（预算耗尽/同参空转）**混为一谈**，用户只能从零重问 |
| G4 | **状态机缺「可续跑」语义** | `task_model.py` 只有 `running/completed/rejected/failed/canceled` | 无法表达「中断了但检查点还在、可以接着做」 |
| G5 | **检查点续跑（`invoke(None)`）完全未使用** | 恢复只有 `Command(resume=...)` 一条路 | LangGraph 原生能力闲置（见 §28.1.2） |
| G6 | **续跑缺幂等护栏** | 无「已执行写操作台账」消费方 | 直接重放 `next=('tools',)` 会导致**写操作被执行两次**（事故级） |
| G7 | **知识分支粒度太粗** | `knowledge_node` 是一个整体节点（embedding→缓存→检索→生成→落库） | LLM 失败后无法只重跑生成、复用已检索的 `context_text` |
| G8 | **进程重启无自动恢复** | `app/main.py` lifespan 只做建表/预热/初始化 checkpointer | 崩溃时正在跑的任务成为永久孤儿 |
| G9 | **无任务与业务写操作的幂等键** | 写工具无幂等设计 | 续跑与重试的安全性依赖模型自觉 |
| G10 | ⚠️ **`_is_stale_running_record` 的 `next` 判据是死代码** | `Checkpoint` TypedDict **没有 `next` 字段**（实测），`cpt.checkpoint["next"]` 永远取不到 → 该分支永不执行，实际判据只剩 `pending_writes` 一条 | 「无 pending_writes 一律判陈旧」→ 中途取消的任务被误判为「已终结」，续跑信息全丢 |
| G11 | ⚠️ **任务轮从不写 `last_intents`** | 该字段唯一写入点是 `chat_node.py:159`；`intent_router_node` 只读不写；任务轮落库的 AIMessage 也不带 `lingxi_intents` 元数据 | 首轮即任务的会话里 `followup_inherit` 规则**永不命中** → 用户说「继续」被判成 chat |
| G12 | ⚠️ **稳定 HumanMessage id 在新轮复用 thread 时有害** | 本轮输入 id 恒为 `f"task-input-{task_execution_id}"`，`add_messages` 按 id 去重 → 原地替换 | 用户说「继续」会把上一轮的原始问题**覆盖掉**，模型连问题都看不到 |

> G10 / G11 / G12 是 §28.11 的场景实证中实测出来的，见
> `scripts/diag_cancel_resume_gap.py`（离线、可重复、断言不变量）。

### §28.0.3 关键库事实（已核实）

- `langgraph==1.2.10`：`.venv/Lib/site-packages/langgraph/pregel/_loop.py:856`
  明确写明 **`None input: resume after interrupt (invoke(None, config))`**；
  `is_resuming` 判据为 `self.input is None or isinstance(self.input, Command)`（同文件 `:861-872`）。
  → **`graph.ainvoke(None, config)` 会从检查点的 `next` 续跑待执行任务**，这是 G5 的机制基础。
- 同文件 `:1327-1334`：**节点抛异常时也会落一次检查点**（`exc_value is not None` 分支），
  因此失败后检查点仍在，`next` 指向失败的那个节点。
- `_is_stale_running_record` 的读取口径必须保持：`cpt.checkpoint["next"]` / `cpt.pending_writes`
  （`CheckpointTuple` 顶层**没有** `next`/`tasks`/`interrupts`）。

---

## §28.1 语义分层：先把「中断」分成三类

三类中断的**可续跑性**完全不同，必须先分类再谈实现。

```
                          ┌─ A. 可等待（Wait）     需人工输入 → 保持 running，等 resume
                          │     HITL 审批 / 澄清追问
   中断 ──────────────────┼─ B. 可续跑（Retryable）环境类故障 → 落 interrupted，可续
                          │     LLM 超时/5xx/连接失败、DB 抖动、进程崩溃
                          └─ C. 不可续跑（Terminal）确定性失败 / 用户取消 → 落 failed / canceled
                                预算耗尽、同参空转、参数非法、能力不可达、用户主动停止
```

### §28.1.1 分类判据已有现成实现（直接复用）

`task_node.py::_run_task_agent` 的**不回落白名单**（`:572-652`）就是现成的 B/C 分界线：

| 异常 | 现行为 | §28 归为 | 理由 |
|---|---|---|---|
| `GraphInterrupt` | 冒泡，保持 `running` | **A** | 等人工 |
| `ResumeMismatchError` | 保持 `running` | **A** | 卡片仍在，用户按提示重试即可 |
| `asyncio.TimeoutError` | `failed` | **B → interrupted** | 环境类，重跑有意义 |
| 兜底 `Exception`（LLM 连接失败等） | `failed` | **B → interrupted** | 环境类 |
| `GraphRecursionError` | `failed` | **C** | 确定性，重跑必再撞 |
| `ModelCallLimitExceededError` | `failed` | **C** | 计数在检查点，重跑必再撞（§25 E6） |
| `RepeatedToolCallError` | `failed` | **C** | 同参空转，重跑必再撞 |
| 用户显式取消（新增） | — | **C → canceled** | 用户意图明确终止 |

> ⚠️ 关键约束：**B 类续跑必须换新的 `task_execution_id`（新内层 thread）或使用安全续跑点**——
> 因为预算/守卫计数持久化在检查点里，在原 thread 上重跑会直接撞同一闸门（§25 E6 已论证）。

### §28.1.2 两层续跑策略

```
续跑请求
  ├─ 存在内层检查点？ ── 否 ──> 补偿式续跑（新 thread + 台账注入）
  │
  └─ 是 → 读 cpt.checkpoint["next"]
           ├─ next 含 "tools" ──────> 【危险】补偿式续跑（不得原地重放，防写重放）
           ├─ next = () 且 pending_writes 非空 ──> 这是 A 类悬挂中断，走既有 resume（不是本章范畴）
           └─ next 为 model / after_model 等安全点 ──> 断点续跑（同 thread，invoke(None)）
```

- **断点续跑（checkpoint replay）**：`agent.ainvoke(None, invoke_config)`，
  同一内层 thread，LangGraph 从 `next` 继续。**省掉已完成的模型/工具往返**。
- **补偿式续跑（replay with ledger）**：新建 `task_execution_id`（新内层 thread），
  但把上一轮的**执行台账**注入 system prompt（复用 §27.5 的 `context_text` 注入位与机制），
  让模型「接着做」而不是「从头做」。

**为什么必须两层**：断点续跑快但不安全（写重放风险）；补偿式续跑安全但有重复推理成本。
按 `next` 落点分流，把成本花在安全的地方。

### §28.1.3 ⚠️ 复用 §26 的坑：内层 config 必须过滤内部键

任何新增的续跑路径，构造内层 `config` 时**必须**走 `task_node.py::_build_subgraph_config()`
（已剔除 `__pregel*` 与 `checkpoint_*` 前缀）。否则会重现 §26 的两类事故：
内层 `interrupt()` 抛 `GraphInterrupt`（而非返回值形态）、恢复落点错位到 `model` 节点重跑 LLM
→ **写操作从未执行**。铁证脚本 `scripts/diag_nested_interrupt_form.py`。

---

## §28.2 P0-1：用户主动停止（任务级取消）

### §28.2.1 先纠正「断连」与「取消」的语义

两者必须分开，不能共用一条路径：

| 场景 | 语义 | 服务端动作 | 任务状态 |
|---|---|---|---|
| 用户关页面 / 切会话 / 网络抖动 | **断连** | **任务继续跑**，SSE 队列保留，靠 `GET /tasks/{id}` 轮询取结果 | 保持 `running`，跑完落 `completed` |
| 用户点「停止生成」并确认 | **取消** | 协作式终止，落库 | `canceled`（终态） |
| 用户取消追问卡片 | **取消**（已实现） | `clarify_service.submit_cancel` → `{canceled: True}` | `canceled` |

**G2 的修法**：`api/routes/agent.py::event_generator` 的 `finally` 不得再无差别 `task.cancel()`。
应改为「断连只注销队列、不杀协程」，由 `run_graph` 自己跑完（结果仍写库，前端轮询可取）。

```python
# api/routes/agent.py::event_generator  finally 段（改法）
finally:
    # 客户端断开 ≠ 用户取消：
    # 任务继续进行，结果落库，前端可通过 GET /agent/tasks/{id} 轮询取回。
    # 仅当队列已无人消费且任务已完成时才回收；协程不主动取消。
    if task.done():
        with contextlib.suppress(Exception):
            await task
    else:
        # 标记为「无消费者」，put_* 内部据此限时丢弃，避免有界队列阻塞任务
        _orphan_tasks.add(task)
        task.add_done_callback(_orphan_tasks.discard)
```

> 需要一个进程内弱引用集合 `_orphan_tasks` 持有引用（防 GC 提前回收），
> 并在任务结束时清理。`streaming.put_*` 已是有界队列 + 限时丢弃，行为兼容。

### §28.2.2 新增取消接口

```
POST /api/agent/tasks/{task_execution_id}/cancel
  → 校验归属（复用 get_task_status 的归属校验逻辑）
  → 校验状态 ∈ {running, interrupted}
  → configurable.cancel_token.set()  （协作式）
  → 兜底：cancel_token 未被消费时，2s 后直接 aupdate_state 落 canceled
  → 返回 {status: "canceling" | "canceled"}
```

**协作式取消的实现（关键）**：不要依赖 `asyncio.Task.cancel()` 强杀协程——强杀会让
「已执行的写操作」与「已落库的审计」不一致，且 §24 的僵尸记录问题会原样复现。

```python
# core/ 或 agent/runtime.py 新增
class CancelToken:
    """协作式取消令牌：由 API 置位，由任务 Agent 在安全检查点轮询。"""
    def __init__(self) -> None:
        self._event = asyncio.Event()
    def set(self) -> None: self._event.set()
    @property
    def canceled(self) -> bool: return self._event.is_set()

class TaskCanceledError(RuntimeError):
    """协作式取消：任务被用户显式终止（确定性，不可续跑）。"""
```

**检查点位置**（三处，代价极低）：

1. `agent/task_guards.py` 新增 `CancelCheckMiddleware`，放在中间件链**最前**
   （顺序：`CancelCheck → ModelCallLimit → HITL → RepeatGuard`），
   在每次模型节点前后判 `cancel_token.canceled`，命中抛 `TaskCanceledError`。
2. `task_node` 的工具执行包装处（`@_audited` 同一层）判断一次。
3. `task_node` 的流式消费循环（`_run_task_agent_streaming`）每帧判断一次，及时停止 SSE 输出。

**异常归口**：`TaskCanceledError` 加入 `_run_task_agent` 的**不回落白名单**（与预算/守卫同级），
并在 `task_agent_node` 新增 except 分支：

```python
except TaskCanceledError:
    error_msg = "任务已被你终止。已完成的写操作不会回滚。"
    await _update_task_record(db, task_execution_id, status="canceled",
                              tool_calls=_merge_tool_calls(executor, kb_executor))
    await _save_conversation_messages(db, conversation_id, user_input, error_msg)
    return {"task_answer": error_msg, "error": error_msg}
```

> **必须如实告知**：写操作一旦落库**不回滚**，取消只保证「后续不再执行」。
> 当前 `_persist_write_audit` 已保证已成功的写在中断前就独立落库，取消路径同样要把
> `tool_calls` 写回，否则用户无从知晓「停之前到底做了什么」。

### §28.2.3 前端改动（`D:\lingxi-agent-portal`）

- `useChat.ts::stopGenerating()`：先取当前 `task_execution_id`（`pausedFor*` / SSE 帧里已有），
  调取消接口 → **成功后再 abort fetch**；取消接口失败（网络问题）则保持原行为。
- 新增取消确认弹窗（复用 `ClarificationCard` 的 `window.confirm` 风格）。
- 取消后 assistant 气泡渲染取消文案 + 「已执行的写操作清单」（来自 `task_calls` 回读）。
- 断连场景（页面刷新）走 `GET /tasks/{id}` 轮询恢复，**不再**当作取消。

---

## §28.3 P0-2：LLM 异常 / 超时后的断点续跑

### §28.3.1 状态机扩展：新增 `interrupted`

`models/task_model.py::TaskExecution.status` 取值扩为：
`running / completed / rejected / failed / canceled / interrupted`

```
running ──成功──────────────> completed
   │
   ├─ 等待人工（A 类）────────> 保持 running（审批单状态在 approval_request.status）
   ├─ 用户取消（C 类）────────> canceled      【终态，不可续跑】
   ├─ 确定性失败（C 类）──────> failed        【终态，重跑必撞同一闸门】
   └─ 环境故障（B 类）────────> interrupted   【可续跑】
                                  │
                                  └─ 续跑成功 → completed
                                     续跑失败 → interrupted（次数上限后 → failed）
```

**判据直接复用 §28.1.1 的表**：`asyncio.TimeoutError` 与兜底 `Exception` 分支
从 `status="failed"` 改为 `status="interrupted"`；其余 three 个确定性分支保持 `failed`。

新增两列（迁移脚本 `scripts/migrate_task_interrupted.py`，与现有 best-effort 风格一致）：

```python
interrupted_at: Mapped[Optional[datetime]]  # 进入 interrupted 的时刻（供失效判定）
resume_count: Mapped[int] = mapped_column(Integer, default=0)  # 续跑次数（防无限续跑）
```

### §28.3.2 续跑接口

```
POST /api/agent/tasks/{task_execution_id}/resume
  body: { "mode": "auto" | "checkpoint" | "ledger" }   # 默认 auto
  前置校验：
    1. 归属校验（同 get_task_status）
    2. status ∈ {interrupted, running(仅当内层有悬挂中断时才允许，走 A 类路径)}
    3. resume_count < settings.agent_task_max_resume_count（默认 2）
    4. 距 interrupted_at 未超 settings.agent_task_resume_ttl_hours（默认 24h）
  执行：后台任务（复用 approval_service 的 spawn 模式）+ SSE 队列注册
```

### §28.3.3 续跑执行体（新模块 `agent/resume_service.py`）

```python
async def resume_task(db, task: TaskExecution, *, mode: str = "auto") -> None:
    """环境类故障后的续跑。分两层（§28.1.2）。"""
    inner_cfg = {"configurable": {"thread_id": _inner_thread_id(task.conversation_id, task.id)}}

    # 1) 读内层检查点，判定落点
    cpt = await _inner_checkpoint(get_checkpointer(), inner_cfg)
    ledger = _completed_write_ledger(task.tool_calls)   # 已成功的写操作清单

    plan = _plan_resume(cpt, mode)          # → "checkpoint" | "ledger" | "replay"
    if plan == "checkpoint" and not ledger:
        # 安全续跑：next 指向 model 等安全点，且没有写操作风险
        await _resume_by_checkpoint(task, inner_cfg)
    elif plan == "checkpoint" and ledger:
        # 有写操作历史 → 必须注入台账，走补偿式（宁可慢，不可重放）
        await _resume_by_ledger(db, task, ledger)
    else:
        await _resume_by_ledger(db, task, ledger)
```

**`_plan_resume` 判定表**：

| 内层检查点 | `next` | 判定 | 理由 |
|---|---|---|---|
| 不存在 | — | `ledger` | 无断点可续 |
| 存在 | 含 `"tools"` | `ledger` | 工具可能部分执行，重放会**写两次** |
| 存在 | 含 `HumanInTheLoopMiddleware.after_model` | 不属于本章 | 这是 A 类，走既有审批恢复 |
| 存在 | `model` / `__start__` 等 | `checkpoint`（无写历史时）/ `ledger` | 安全边界 |
| 存在 | `()` 且 `pending_writes` 空 | `ledger` | 上一轮已到 END，检查点无意义 |

**`_resume_by_checkpoint`**：同内层 thread，`agent.ainvoke(None, invoke_config)`。
必须先 `_update_task_record(status="running")` 并把 `resume_count += 1`。
返回后**必须**判 `result.get("__interrupt__")`（§20 铁律：否则是静默假成功）。

**`_resume_by_ledger`**：新建 `task_execution_id`（新内层 thread），
把台账拼成 system prompt 附加段。**复用 §27.5 的注入机制**——
`create_agent(system_prompt=...)` 是闭包变量、不进 state，因此可每轮前置而不污染检查点：

```
【本轮为中断续跑，以下是上一轮已完成的工作，请勿重复执行】
- 已成功执行的写操作：
  · delete_data(table=user, where=id=3) → affected_rows=1
- 已获得的检索/查询结果：
  · select_data(table=order, ...) → 12 行（摘要）
- 上一轮已生成的部分回答（如需接着写，请勿推翻）：
  · "已删除用户 3 的 5 条消息，剩余……"
【要求】
1. 上述写操作**禁止**再次调用；
2. 从中断处继续，不要重新规划已完成步骤；
3. 若无法安全继续，明确说明原因与建议。
```

同时新增配置项按 §28.7 控制该段注入（默认开启，上限 2000 字）。

### §28.3.4 幂等护栏（G6，根治项）

**最小可用版（P0）**：`_run_task_agent` 之外，在 `task_node` 的写工具包装层加一层
「本轮已执行写操作集合」去重：**同一 `resume` 周期内，参数指纹相同的写操作只执行一次**，
第二次直接返回上一次的结果（附「该操作已在本次任务中执行过，未重复执行」）。

**根治版（P1）**：新增 `tool_idempotency` 表：

```sql
CREATE TABLE tool_idempotency (
  idempotency_key VARCHAR(128) PRIMARY KEY,   -- sha1(task_execution_id|tool|sorted_params)
  task_execution_id VARCHAR(36) NOT NULL,
  tool VARCHAR(64) NOT NULL,
  result_summary TEXT,
  created_at DATETIME NOT NULL,
  INDEX idx_ti_task (task_execution_id)
);
```

写工具入口先查键：命中即直接返回缓存结果，**根本不进 DB**。
`idempotency_key` 的生成口径必须与 §25 的 `RepeatToolCallGuardMiddleware` 指纹**分开**
（前者按 `task_execution_id` 分域，后者是同参数空转检测），但可复用参数排序函数。

> 教训引用：连接池/幂等这类「改变高频路径」的改造，必须在目标依赖组合下实测
> （见 §25 E12 的 `pool_pre_ping` 事故）。幂等表要先做**压测 + 唯一键冲突回放测试**。

### §28.3.5 与 §25 预算机制的边界

- **`resume_count` 上限**（默认 2）必须存在：否则 `interrupted → resume → interrupted`
  可被无限续跑，等价于绕过 `ModelCallLimitMiddleware`。
- **补偿式续跑换新 thread ⇒ 预算计数重置**，这是刻意的（环境故障不该消耗用户预算），
  但必须由 `resume_count` 兜住上界。
- 指标：`agent.task.resume.checkpoint` / `agent.task.resume.ledger` / `agent.task.resume.rejected`。

---

## §28.4 P0-3：进程崩溃 / 重启后的孤儿任务

### §28.4.1 lifespan 增加孤儿收尾

`app/main.py::lifespan` 在 checkpointer 初始化之后（`:194-198` 之后）新增：

```python
# §28.4 孤儿任务收尾：进程崩溃时正在执行的任务不会自行恢复，
# 需在启动时按「内层是否仍有悬挂中断」分流处理，避免永久 running。
if settings.agent_orphan_task_sweep_on_start:
    try:
        await _sweep_orphan_tasks()
    except Exception as e:
        logger.warning(f"孤儿任务收尾失败（不阻塞启动）: {e}")
```

**`_sweep_orphan_tasks()`** 逻辑：

```
扫描 status='running' 且 updated_at < now - agent_orphan_stale_minutes（默认 10 分钟）
  ├─ 内层仍有悬挂中断（pending_writes 非空）→ 保留 running，落一条日志
  │    这是「进程崩溃前正在等审批」→ 卡片仍在，用户点一下就能续（既有链路）
  ├─ 内层 next 非空（停在中间，无中断）→ status = 'interrupted'（可续跑）
  └─ 内层已到 END / 检查点不存在 → status = 'completed'（复用 _close_stale_running_tasks 口径）
```

**多 worker 安全**：必须用**乐观锁抢占**，不能裸 UPDATE：

```sql
UPDATE task_execution SET status='interrupted', updated_at=NOW()
WHERE id=? AND status='running' AND updated_at < ?     -- 影响行数=1 才算抢占成功
```

> 复用现有 `_is_stale_running_record` 的判据读取方式（`cpt.checkpoint["next"]` /
> `cpt.pending_writes`），**不要**换成 `aget_state`（需要 Pregel 实例，且字段位置不同）。

### §28.4.2 可选：自动续跑

默认**关闭**（`agent_task_auto_resume_on_start=False`）。理由：
自动续跑会消耗 LLM 预算且用户不在场，失败时的错误文案无人看到。
开启后仅对 `interrupted` 且 `resume_count < max` 且 `resume_count==0` 的任务自动跑一次。

---

## §28.5 知识库检索中断的续跑

### §28.5.1 现状：已经「半边续跑」，但检索阶段没有断点

`knowledge_node` 现有行为（`agent/nodes/knowledge_node.py:180-233`）：

- LLM 流式**超时**或**连接失败** → **保留已生成的部分回答**（`full_response`），
  有产出就**不写 `error`**（注释里明确：`error` 只在零产出时写，否则 finalize 会把
  用户已完整收到的回答覆盖成错误文案）。→ 用户侧体验已经是「中断不丢内容」。
- **缺陷**：整节点是一体化的，`embedding → 缓存 → 检索 → 生成` 全在一步里。
  LLM 失败后没有「复用已检索的 `context_text` 只重跑生成」的能力（G7）。

### §28.5.2 P0：拆节点，让检查点粒度覆盖「贵且不可重跑」的部分

把 `knowledge_node` 拆成两个节点（主图改动最小）：

```
knowledge_retrieve（贵：embedding + 向量检索 + 重排序）
   → 产出写入 state：context_docs / context_text / query_embedding（经 configurable 传递）
knowledge_generate（贵：LLM 流式生成）
   → 产出 rag_answer
```

收益：

1. **检索结果天然落检查点**：LLM 失败后续跑只重跑 `knowledge_generate`，
   直接复用 `state["context_text"]`，**省掉 embedding + 向量检索 + 重排序**（最贵的一段）。
2. **检索阶段可独立重试**：`knowledge_retrieve` 失败（向量库抖动）时，
   靠 `cache_retrieve_enabled` 命中检索缓存快速自愈（`cache_retrieve_threshold=0.90`）。
3. **串行模式天然受益**：§27 的多意图串行下，`knowledge` 先跑完并落检查点，
   任务分支的审批中断不会影响它（`next` 只含 `task_agent`，knowledge 不会被重跑）。
   → 这是现有架构**已经白拿**的能力，文档要写清楚，不要被误改。

**改动边界（风险最高的一点）**：`executed_branches` 由入口每轮**覆盖**写入，
拆分后的节点名需同步进 `route_by_intents` / `route_after_knowledge` / `merge_node` 的
分支判定，否则 `merge` 会因 `"knowledge" not in executed` 把 `rag_answer` 当跨轮残留**丢弃**。
回归用 `scripts/smoke_cross_turn_isolation.py` + `scripts/smoke_multi_intent_serial.py`。

### §28.5.3 P1：知识分支的「部分回答续写」

场景：KB 生成了 60% 后超时。现在保留 60% 就结束了；进一步可以让用户点「继续生成」时，
以「已生成部分 + 剩余检索上下文」为输入续写。

- 需要把 `partial_answer` 与 `context_text` 从本轮落库（可复用 `task_execution.rag_answer`
  或新增 `knowledge_progress` JSON 列）。
- prompt 约定：「以下是已生成的部分，请**接着写**，不要重复前文，不要新起标题」。
- 优先级低于 §28.5.2，**建议先不做**（收益低于复杂度），仅在用户明确要求时再排期。

---

## §28.6 风险与护栏（必读）

| 风险 | 后果 | 护栏 |
|---|---|---|
| **写操作重放** | 重复删除/重复扣款（事故级） | §28.3.3 的 `_plan_resume` 遇 `next=('tools',)` **绝不原地重放**；§28.3.4 幂等键 |
| 内层 config 污染 | 写操作从未执行却报成功（§26 事故） | 所有续跑路径**必须**走 `_build_subgraph_config` |
| 原地重放撞预算闸门 | 续跑必失败，用户困惑 | B 类续跑**换新 thread**（§28.3.5） |
| 静默假成功 | 决策/续跑未生效但上报成功 | 任何 resume/replay 后**必须**判 `result.get("__interrupt__")`（§20） |
| 僵尸 running 记录 | 跨轮串味、重复审批卡（§24 事故） | 取消/续跑/孤儿收尾都要**明确落终态**；复用 `_find_running_task(reject_stale=...)` |
| 无限续跑 | 绕过成本预算 | `resume_count` 上限 + `agent_task_resume_ttl_hours` |
| 强杀协程 | 审计与业务库不一致 | §28.2.2 用协作式 `CancelToken`，不用 `Task.cancel()` |
| 断连误判为取消 | 用户切个页面任务就没了 | §28.2.1 严格分离「断连」与「取消」 |
| 自动恢复打爆启动 | 重启雪崩 | §28.4.2 自动续跑**默认关闭** |
| `executed_branches` 与节点名脱节 | `merge` 丢弃 `rag_answer` | §28.5.2 拆分节点时同步改三处判定 |

---

## §28.7 新增配置项（`core/config.py`）

```python
# ---- §28 中断与续跑 ----
agent_task_cancel_enabled: bool = True            # 任务级取消接口总开关
agent_cancel_grace_seconds: int = 2               # 协作式取消兜底强停等待（秒）
agent_task_resume_enabled: bool = True            # 续跑接口总开关
agent_task_max_resume_count: int = 2              # 单任务最大续跑次数
agent_task_resume_ttl_hours: int = 24             # interrupted 记录的可续跑时效
agent_task_resume_ledger_max_chars: int = 2000    # 补偿式续跑台账注入长度上限
agent_task_auto_resume_on_start: bool = False     # 启动时自动续跑（默认关）
agent_orphan_task_sweep_on_start: bool = True     # 启动时孤儿任务收尾
agent_orphan_stale_minutes: int = 10              # 判定孤儿任务的 updated_at 阈值（分钟）
agent_sse_orphan_keep_alive: bool = True          # 断连后任务继续跑（§28.2.1 G2 修复）
knowledge_split_nodes_enabled: bool = True        # §28.5.2 知识节点拆分开关（回滚用）
```

---

## §28.8 验收用例（新增脚本，全部离线可重复）

| 脚本 | 断言的不变量 |
|---|---|
| `scripts/smoke_task_cancel.py` | 取消后 `status='canceled'`；已执行的写操作**留在** `tool_calls`；不产生新的写调用 |
| `scripts/smoke_disconnect_keeps_running.py` | 客户端断开后协程**未被取消**，任务最终落 `completed`，`GET /tasks/{id}` 可取回结果 |
| `scripts/smoke_resume_checkpoint.py` | 在 `next=('model',)` 的人工失败点上 `invoke(None)` 续跑成功，且**未重复执行**已完成的工具 |
| `scripts/smoke_resume_no_write_replay.py` | **核心断言**：`next` 含 `tools` 且存在已成功写操作时，`_plan_resume` 返回 `ledger`，全程**写工具零调用** |
| `scripts/smoke_resume_ledger_inject.py` | 补偿式续跑的 system prompt 含台账段，且**不进入内层检查点**（`_LLMProbe` 被实例化即 raise，证明注入发生在 model 节点而非落库） |
| `scripts/smoke_resume_status_machine.py` | 环境类异常 → `interrupted`；预算/守卫异常 → `failed`；两者**不混**；`resume_count` 上限生效 |
| `scripts/smoke_orphan_task_sweep.py` | 三种检查点形态分别落到 `running`/`interrupted`/`completed`；乐观锁抢占在并发下只成功一次 |
| `scripts/smoke_knowledge_split_resume.py` | 拆节点后 `context_text` 落检查点；生成失败续跑**不重跑检索**（用 spy 断言 `retrieve` 调用次数为 0） |
| `scripts/smoke_knowledge_branch_preserved.py` | 任务审批中断后 `rag_answer` 仍被 merge 采纳（防 `executed_branches` 脱节） |
| `scripts/smoke_task_intent_inherit.py` | §28.11 根因 1：任务轮之后 `state["last_intents"]` 非空，且「继续」命中 `followup_inherit` |
| `scripts/diag_cancel_resume_gap.py`（已交付） | §28.11 实证：`Checkpoint` 无 `next` 字段；取消态被误判陈旧；稳定 id 覆盖原问题 |

> 断言规范遵守项目约定：**写不变量，不写「某源码串出现 N 次」**（§25 已踩两次）；
> 回归脚本必须 `import` 生产实现，不得重写逻辑（否则假绿）。

---

## §28.9 落地顺序（建议）

| 阶段 | 内容 | 依赖 | 价值 |
|---|---|---|---|
| **P0-1** | §28.2 取消：`CancelToken` + 取消接口 + 前端接线 + `event_generator` 断连修复（G1/G2） | 无 | 立刻消除僵尸 `running` 与「关页面任务就没了」的困惑 |
| **P0-2** | §28.3.1 + §28.3.2 状态机 `interrupted` + 续跑接口（先只支持 `ledger` 模式） | P0-1 的取消错误归口 | 让环境类故障可续，成本可控 |
| **P0-3** | §28.4 孤儿任务收尾 | P0-2 的 `interrupted` 状态 | 崩溃不再留永久孤儿 |
| **P1-1** | §28.3.3 的 `checkpoint` 模式（安全点原地续跑） | P0-2 稳定后 | 省掉重复的模型/工具往返 |
| **P1-2** | §28.3.4 幂等表 | 压测环境 | 根治写重放 |
| **P1-3** | §28.5.2 知识节点拆分 | `executed_branches` 三处同步 | KB 检索不再重复付费 |
| **P2** | §28.5.3 部分回答续写、§28.4.2 自动续跑 | — | 体验优化 |

**每个阶段都必须交付四件套**：根因 / 影响范围 / 回归风险 / 验收用例（项目约定）。

---

## §28.10 一句话总结

> 这个项目的续跑基础设施**已经具备一半**：MySQL 检查点、稳定的内层 thread 命名、
> 两类中断的完整恢复链路、任务审计表。
> 缺的不是机制，而是**分类与归口**——
> 把「等人工（A）/ 环境故障（B）/ 确定性失败与用户取消（C）」三类分开，
> 给 B 类一个 `interrupted` 状态和两条续跑路径（安全点原地续、有写历史就带台账换新线程），
> 并把「断连」与「取消」解耦。
> 所有新增路径都必须遵守两条既有铁律：**内层 config 走 `_build_subgraph_config`**、
> **resume 后必判 `__interrupt__`**。

---

## §28.11 场景实证：用户点「结束」后说「继续」，能接上吗

**场景**：`查询用户 dada 的信息` → LLM 执行中 → 用户点前端「结束」→ 再说「继续」。

**验证方式**：`scripts/diag_cancel_resume_gap.py`（离线、不连 DB、不调 LLM，
用 InMemorySaver + **真实生产判据 `_is_stale_running_record`**）。

### §28.11.1 结论：四道关卡，第一道就断了

| 关卡 | 期望 | 实测 | 结论 |
|---|---|---|---|
| ① 意图继承 | 「继续」继承为 `task` | `gate('继续', last_intents=None)` → `kind=none` | ❌ **断**（G11） |
| ② 复用内层 thread | 复用 `task_execution_id` | 取消态 `pending_writes=0` → `stale=True` → 拒收 | ❌ **断**（G10） |
| ③ 从断点续跑 | `Command(resume)` / `invoke(None)` | 只传新 input dict → 从 `__start__` 重跑 | ❌ **不是续跑，是重跑** |
| ④ 模型能看到原问题 | 看到「查询用户 dada 的信息」 | 稳定 id 被「继续」原地替换（合并后 `len=1`） | ❌ **断**（G12） |

**唯一例外**：LLM 异常（而非用户取消）时，`pending_writes` 恰有 1 条 `__error__`
→ 判据得 `stale=False` → 内层 thread **会被复用** → 模型能看到上一轮的
`AIMessage.tool_calls`（含 `table=user, where=name='dada'`）与 `ToolMessage` 结果
→ **有可能**推断出在查 dada 并接着做。
**但这是 `__error__` 内部频道恰好命中宽松判据的巧合，不是设计**。

### §28.11.2 三种终止形态的实测分流

```
形态                pending_writes        判据              下一轮
------------------ --------------------- ---------------- -------------------------
点结束（取消）      0 条                  stale=True       拒收 → 新 task_execution_id
                                                          → 全新内层 thread（信息全丢）
节点异常            1 条（__error__）      stale=False      复用旧 thread（但重跑规划）
停在中断            1 条（__interrupt__）  stale=False      复用旧 thread（但重跑规划）
```

### §28.11.3 三个根因与修法

**根因 1（G11，最先断）**：`followup_inherit`（`intent_gate.py:366`）要求
`last_intents` 为真，但 `intent_router_node` 只**读**（`graph_builder.py:103/160`），
全仓唯一写入点是 `chat_node.py:159` —— **任务轮从不写**。

- **修法**：`task_node` 在**所有出口**（completed / interrupted / canceled / failed /
  GraphInterrupt）都把本轮 `intents` 写回 `state["last_intents"]`（返回 dict 里带一个键
  即可，字段已在 `AgentState` 声明），并让 `_save_conversation_messages` 复用
  `chat_node._intent_metadata` 把 `lingxi_intents` 落进 AIMessage 元数据。
- 备选（零新增写入）：`task_execution.intent` 列**已经**记录了本轮意图，且
  `_find_running_task` 本来就在查它 → `intent_router_node` 在 `last_intents` 缺失时
  回落到该列。代价是入口多一次 DB 读，且只在「无 last_intents」时发生。
- 验收：新增 `scripts/smoke_task_intent_inherit.py` —— 断言「任务轮之后，
  `gate('继续', last_intents=state['last_intents'])` 命中 `followup_inherit`」。

**根因 2（G10）**：`Checkpoint` 没有 `next` 字段，判据退化为「无 pending_writes 即陈旧」。

- **修法（推荐）**：**不要用检查点推断活跃性**。取消 / 异常 / 收尾路径显式写
  `task_execution.status`（§28.2 / §28.3 / §28.4 本来就要做这件事），
  `_find_running_task` 改为**信任 `status`**，检查点只作续跑的数据源。
- 若坚持保留检查点判据：改用内层 compiled agent 的 `aget_state(cfg).next`
  （`StateSnapshot` 才有顶层 `next`），或自行从 `versions_seen` + `updated_channels` 推导。
  ⚠️ 两者都比现在贵，且 §28.4 的乐观锁抢占仍需要 `status` —— 不如统一走 `status`。
- 顺手修：把 `_is_stale_running_record` 的死分支删掉或标注，避免下一个人再被注释误导。

**根因 3（G12）**：稳定 id `task-input-{task_execution_id}` 在「新轮复用同 thread」时
会原地替换上一轮的 HumanMessage。

- **修法**：id 的生成要区分轮次性质 ——
  - **恢复轮**（`is_resume_round=True`，走 `Command(resume)`）：保持稳定 id
    （§23 的幂等去重依赖它，**不能动**）；
  - **新轮复用同 thread**（如「继续」）：改用轮次唯一的 id
    （`f"task-input-{task_execution_id}-{turn_seq}"`）或先裁掉上一轮那条 HumanMessage。
  判据用现成的 `is_resume_round`（`task_node.py:832`）。
- 验收：`smoke_cancel_resume_gap.py` 断言「新轮复用 thread 时，上一轮 HumanMessage 仍在
  messages 里且原始问题未被覆盖」。

### §28.11.4 落地优先级（针对本场景）

| 顺序 | 改动 | 直接解决 |
|---|---|---|
| 1 | 修 G11：任务轮写 `last_intents` | 「继续」至少能路由到 task 分支 |
| 2 | 修 G10：`status` 即真相（配合 §28.2 的取消落 `canceled`/`interrupted`） | 不再误判陈旧、不再静默丢线索 |
| 3 | 修 G12：id 按轮次性质生成 | 原始问题不被覆盖 |
| 4 | §28.3 的 `interrupted` + 续跑接口（先 `ledger` 模式） | 真正「接着做」而非「重做」 |

> ⚠️ **不要**直接给取消路径接 `invoke(None)` 续跑：取消态检查点 `pending_writes=0`，
> 且写操作可能已部分执行 —— 原地重放会撞 §28.6 的「写操作重放」事故级风险。
> 必须先有 §28.3.4 的台账 / 幂等键。

