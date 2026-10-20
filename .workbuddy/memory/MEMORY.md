# 项目长期记忆（灵犀 Agent）

> 细节见 `.workbuddy/memory/YYYY-MM-DD.md` 与 `docs/*.md`；本文件只留跨会话必须记住的结论与坑。

## 0. 工程约定
- 章节用 `§` 编号（当前到 §31），代码注释引用编号。每个修复四件套：根因+影响范围+回归风险+验收用例。
- 冒烟 `scripts/smoke_*.py`（离线、断言不变量），诊断 `scripts/diag_*.py`。
- 断言写**不变量**，绝不写「某源码串出现 N 次」（C2/C8 踩过两次）；回归脚本必须 import 生产实现（C3）。
- 审计字段口径 `tool`/`params_summary`/`result_summary`；观测走 `agent/observability.py::metrics`，键 `agent.*`/`task.*`/`cache.*`。
- Windows+中文长文本**禁止 heredoc 追加**，用 Write 或 `write_text(encoding='utf-8')`（C6，踩过三次）。
- 跑脚本用 `.venv/Scripts/python.exe`。栈：langgraph 1.2.10 / langchain 1.3.10 / langchain-core 1.6.1 / checkpoint 4.2.0 / checkpoint-mysql 3.0.0 / aiomysql 0.2.0。

## 1. 架构骨架
- 主图 `intent_router → 条件路由(knowledge/chat/task_agent) → merge → finalize`；merge 是 **barrier**。§27 起多意图 `{task,kb}` **串行接力**，回滚开关 `agent_multi_intent_serial=False`。
- **StateGraph 只认 schema 声明的 channel**：未声明字段写入**静默丢弃且不报错**。新字段没生效 → 先查 `agent/state.py::AgentState`。
- `executed_branches`/`cache_policy`/`pushed_contents`/`final_push_suppressed` 由入口或 merge **每轮覆盖**写入；检查点会累积残留，不能按「字段非空」判。
- 任务 Agent 是**嵌套子 Agent**（`agent/nodes/task_node.py` ~2060 行，改前必重读），内层独立 thread + 独立 checkpointer。
- thread：主图 `thread_id=conversation_id`；内层 `f"{conv}::task_agent::{task_execution_id}"`。
- checkpointer 只有 **MySQL `AIOMySQLSaver`**（`init_checkpointer()` 失败 → `_checkpointer=None` → **无审批模式**）；MemorySaver/SqliteSaver 只在测试脚本。
- 意图 L0 规则 / L1 进程内缓存 / L2 向量就近 / L3 LLM 结构化输出；LLM 是兜底非必经，任何失败**降级 chat**。韧性原则：优化项失败必须降级，不得击穿主链路。

## 2. 中断与恢复（§20/§22/§24/§26/§28）
- **两类中断共存于内层图**：`ask_user` 的 `interrupt({"type":"clarification"})`（要 `{answers}`/`{canceled}`）与 HITL `after_model`（要 `{decisions}`）。`human_in_the_loop.py:435` 下标取值**无兜底** → 投错必 `KeyError('decisions')`。
- **主图 `Command(resume)` 到不了内层**：恢复轮经 `configurable.approval_resume`/`clarify_resume` 下发，`task_node` 转 `Command(resume=)`。**不要**摘内层 checkpointer（§19）。
- **投递前一刻重读悬挂中断并配对**（`_classify_*`/`_match_resume_target`）；多中断按 `Command(resume={interrupt_id: value})` 逐个投；判据不足归「未知」放行。
- **任何 resume 后必判 `result.get("__interrupt__")`**，命中即失败+告警（否则静默假成功）。
- **冗余中断就地消化**（`_absorb_reissued_interrupt`）：仅当「载荷已批准」∧「本轮确有写成功」才抹 `__interrupt__`。禁止 `aupdate_state(None, as_node=after_model)`（`next` 被置 `('tools',)` → 写操作再跑一遍，事故级）。
- **`_build_subgraph_config` 必须剔除 LangGraph 内部键**（§26）：照抄主图 configurable 会带 `__pregel_*`/`checkpoint_*` → ① 内层 interrupt 抛 `GraphInterrupt` 而非返回值；② 恢复落点错位到 model 重跑 LLM ⇒ 写操作从未执行。剔 `__`/`checkpoint_` 前缀只留业务键。铁证 `scripts/diag_nested_interrupt_form.py`。结构事实：`after_model` 是独立节点（`langchain/agents/factory.py:1543`），正常恢复不重跑 model。
- **入口按「内层检查点是否仍有悬挂中断」判活**（§24）：僵尸 `running` → 复用 task_execution_id → 复用内层 thread → 旧中断带出 → 重复审批卡。修法 `_find_running_task(reject_stale=not is_resume_round)` + `_close_stale_running_tasks`；判据失败**保守放行**。
- ⚠️ **检查点字段口径**：`aget_tuple` 返回 `CheckpointTuple`，**顶层没有** `next`/`tasks`/`interrupts`；`next` 只在 `StateSnapshot`（`aget_state`）上。`Checkpoint` TypedDict 只有 v/id/ts/channel_values/channel_versions/versions_seen/updated_channels → `_is_stale_running_record:1912` 的「`checkpoint["next"]` 非空则放行」是**死代码**，实际只剩 `pending_writes` 判据。实测（`scripts/diag_cancel_resume_gap.py`）：取消 → 0 pending → 判陈旧 → 拒收 → 全新内层 thread；节点异常 → 1 条 `__error__` → 复用；停中断 → 1 条 `__interrupt__` → 复用。后两者也只是重跑规划，**不是 resume**。
- **写操作执行与上报解耦**：写成功当下 `_persist_write_audit` 独立落库。`_successful_writes` = 写工具 ∧ `ok=True` ∧ 含 `affected_rows`/`inserted_id`。
- **`GraphInterrupt` 绝不走降级重跑**（B4）：`except (GraphInterrupt, asyncio.TimeoutError): raise`。
- 超时：resume 300 / request 180 / task 120 / task_approval 180 / tool 30 / llm 60 / approval_wait 7200（仅 SSE 心跳）。
- **缺口**：无任务级 `/cancel`（前端 `stopGenerating` 只是客户端 abort，服务端 `task.cancel()` 杀协程 → 记录滞留 running）；无失败续跑；重启不自动重放。
- **审批恢复轮硬失败路径（§30 遗留，待产品决策）**：`approval_service.py:372-383` 恢复轮再中断且本轮无写成功即判 failed+「请重新发起」；若该中断是模型工具报错后的**重试**，用户拿不到新审批卡。建议：审计有**确定性类工具错误**时把新中断转成**新审批单**推送前台。

## 3. 流式与思考（§21/§23）
- 思考两断点：① `extra_body={"enable_thinking": True}`（DashScope Qwen3 默认不返回；非思考模型传会报错 → **前缀白名单**）；② `langchain_openai` 静默丢 `reasoning_content` → 覆盖 `_convert_chunk_to_generation_chunk` 捞回（`core/llm.py`）。`<think>` 过滤必须**有状态**（`StreamingThinkScrubber`）。
- 思考型模型 `max_tokens` 要算 reasoning 预算，否则 `finish_reason=length` → `LengthFinishReasonError`。分类/摘要关思考。
- `stream_mode="messages"` 会吐 ToolMessage → 按 `meta["langgraph_node"]=="model"` 过滤。
- **回落只对「环境类故障」有效**：输入类确定性错误（载荷不匹配/参数非法）不得回落，转 `ResumeMismatchError`。校验下沉到每次投递/异常出口；`astream` **外层**包 try 转译 `KeyError('decisions')`（用 `exc.args[0]` 比对，`str(KeyError)` 带引号）。
- `put_*` 推送函数必须 `-> bool` 并显式 return（上层当判据）。SSE 帧必须带 `branch`；协议 `content`/`status`/`ping`/`done` + `thinking`/`tool`。
- 前端「内容消失」查渲染条件：卡片与正文**并列**不是互斥（`{!hasApproval && ...}` 短路）；`hasThinking = Boolean(thinkingContent?.trim())`。

## 4. 任务预算与循环防护（§25）
溯源 trace=0e7fc2dd93554f24「统计某用户消息数」→ 24 次 LLM / 136s / 未解决。根因优先级：**工具能力不可达** > 无迭代预算 > 失败不可见+文案喂空转 > 提示词无能力边界。
- `recursion_limit` **不是** LLM 预算（计超步，每次 invoke 用 checkpoint 的 step 重发整份预算）；真闸门是 `ModelCallLimitMiddleware`，必须 `exit_behavior="error"`（`"end"` 注入英文 AIMessage 直出中文界面）。
- thread_limit 主、run_limit 辅（run 计数 `UntrackedValue`，每次 invoke 重置）。
- 中间件链**不能挂在 `if approval_mode:` 里**（否则非审批模式零预算）。顺序 ModelCallLimit → HITL → RepeatGuard。
- 审批模式**也要**墙钟上限（`interrupt()` 立即抛出，人类等待不占预算）。
- 同参空转守卫 `agent/task_guards.py::RepeatToolCallGuardMiddleware`（参数排序后指纹，≥3 抛 `RepeatedToolCallError`）。
- 预算/守卫类异常进**不回落白名单**；被拒调用必须留痕（`@_audited` 包 6 个工具方法）。
- 错误回灌文案区分可重试/禁止重试（对所有错误都回「请修正参数后重试」= 喂养空转）。
- 熔断器：任何失败计 total/fail，但**只有系统级故障**计 consecutive_failures；成功必须清 `last_error`。
- 提示词要定义**能力边界**（做不到的：JOIN/LIKE/时间范围/TopN + 动作顺序）。

## 5. 多意图串行 × merge 拼接（§27）
溯源：并行 fan-out 三重代价（重复检索 / merge 调 LLM ~120s / 并行审批中断取消知识分支）。
- ① 串行：`route_by_intents` 返回单个 `NODE_KNOWLEDGE`；`knowledge` 出边改 `add_conditional_edges(route_after_knowledge)`。**判据只看意图与节点可用性，不看知识分支成败**（失败也必须进任务分支自愈）。
- ② merge 拼接省 LLM：`_concat_answers` 用「【知识依据】/【执行结果】」，`agent_merge_llm_enabled=False`。拼接前必须先修 finalize 补推。
- ③ 上游 context 注入：`state["context_text"]` 限长 3000 字拼进任务 Agent system prompt（`create_agent(system_prompt=)` 是闭包变量、不进 state，故恢复轮不重复 SystemMessage）。
- ④ `_push_final_response` 真正用 `pushed_contents` 去重；抑制标记**不作用于兜底文案**。`pushed_contents` 曾三重失效（未声明/无调用点/分支不写）→ 由 `merge_node` 单点覆盖写入。
- 配置：`agent_multi_intent_serial`(T) / `agent_merge_llm_enabled`(F) / `agent_task_kb_context_inject`(T) / `agent_task_kb_context_max_chars`(3000)。
- 并行模式的 `_recover_knowledge_branch` 补偿**只在 serial=False 时生效**。验收 `scripts/smoke_multi_intent_serial.py`（`_LLMProbe` 实例化即 raise → 证明拼接零 LLM 构造）。

## 5.5 Langfuse 观测栈（§31，2026-10-16 起；**LangSmith 已于 10-20 全部移除**）
- LangSmith 已彻底下线：`init_tracing`、3 个 langsmith_* 配置、.env 的 LANGSMITH_*、requirements 的显式锁定、
  evaluation 的 4 个远程数据集函数与 `RunEvaluator` 依赖全部清除。**⚠️ `langsmith` 包删不掉**
  （langchain-core 传递依赖），但无 `LANGSMITH_TRACING` 时不会挂 tracer、不上报。
- ⚠️ **`docs/langfuse_observability_migration_plan.md` 已被用户删除（从未入库）**，
  代码/文档里**不要再引用它**。设计要点现集中在 `agent/observability.py` 的 §31 段注释 +
  `docs/langfuse_deployment_guide.md`（含 §10 LangSmith 下线记录）。
- 栈 `langfuse>=5,<6`（5.0.1）+ 服务端 v4（SDK v5 要求 server ≥ v4.59.0，**自托管 v3 不支持**）。⚠️ **otel 家族整体对齐 1.45.1**（chromadb grpc exporter 钉死兄弟包版本），只装 langfuse 会让 `pip check` 报 3 条冲突。
- 开关 `langfuse_enabled`（默认 False，**False 时全链路零行为**）；**`langfuse_base_url` 为空即拒绝启用**（SDK 默认指向云端 `cloud.langfuse.com`，留空会把数据静默发往第三方）。
- **LangSmith 靠全局 tracer，Langfuse 必须显式传 `config["callbacks"]`**（入口 + 恢复轮 + 内层子图三处）。
- **trace_id 单一事实源**：入口 `new_langfuse_trace_id()`(32hex) → `bind_trace_id()`，开 span 用 `trace_context={"trace_id":...}`；无参时回落自造 16 位。
- **恢复轮续接用进程内映射** `approval_service._pending_trace_ids`（与 `_pending_queues` 同生命周期）。用 `configurable.trace_id` 透传**行不通**：恢复轮是另一 HTTP 请求的后台任务，且 `models/` 无 trace_id 列、`callback_payload` 决策时被整体覆盖。局限：重启/多 worker 丢映射 → 退回 session_id 聚合；升级路径 = 落库后改两个函数，调用点零改动。
- **root span 只包图执行段**，不包 SSE/人类等待（否则两小时 span）。
- 脱敏 `agent/observability_mask.py::mask_otel_spans`（**不是** legacy `mask`，后者见不到 LangChain span）。⚠️ 钩子**抛异常 = Langfuse 丢整批 span**，必须吞异常；`OtelSpanPatch` 两字段均必填；v5 metadata 值是 JSON 编码（要 loads/dumps）；值字符类**不得排除 `]`**。
- SDK 默认值地雷：`LANGFUSE_MEDIA_UPLOAD_ENABLED=True`（传文件本体，本仓关）、`LANGFUSE_OBSERVE_DECORATOR_IO_CAPTURE_ENABLED=True`（`@observe` 采集返回值，检索类须 `capture_output=False`）。
- v5 方法名 **`update_current_span`**（非 `update_current_observation`）、`score_current_trace`；`blocked_instrumentation_scopes` 已移除、`otel_tracer_provider` **不存在**。
- `@traceable` 替换必须用 `observability.traced()`（双栈叠加+可选导入兜底）：装饰器在 **import 期**执行，直接 import langfuse 会炸掉未装环境的检索器。
- 回归 `scripts/smoke_langfuse_integration.py`（I1~I9 离线）。未完成：实例级 T2/T3、`evaluation/` 迁移（**必须先于删 langsmith**）、双跑 ≥1 周、下线 LangSmith。

## 6. 通用陷阱
- **C1 提示词治不住就上机制**：写意图检测→强制调用 / 告警指标（`task.clarify_answer_no_write`）。
- **C4+ 判据读的字段必须对着依赖库真实 schema 核**：字段不存在**不报错、只是分支静默失效**。已踩三次：① `agent_delete_flag_column` 默认 `is_deleted` 而真列 `deleted`（逻辑删除静默变物理删除）；② `checkpoint["next"]`；③ 反例 —— `aget_state` 的 `StateSnapshot` 才有顶层 `next`/`tasks`/`interrupts`。
- **C5 先分清「哪条 UPDATE」**：`task_execution`/`tool_registry`/审计表 = 框架记账，业务表才算用户期待的写。
- **C7/C9 跨分支不对称是隐性缺陷高发区**：
  - `chat_node` 有历史、`task_node` 曾没有（§23 修 `_load_task_history`）。边界：末条 human 必须裁、历史不带 id、上限 `agent_task_history_recent_num`=10；失败返回空列表+告警。
  - **`last_intents` 只有 `chat_node` 写**，任务轮从不写 → `followup_inherit` 短追问继承在任务场景**永不命中** → 「继续」被判成 chat。
  - 同源：本轮输入 HumanMessage id 恒为 `f"task-input-{task_execution_id}"`（跨轮稳定）+ `add_messages` 按 id 去重 → 复用同 thread 时「继续」**原地替换**上一轮原始问题。
- **E12 ⚠️ 千万别给 aiomysql 开 `pool_pre_ping`**：登录正常但会话接口**全 400**（`ping() missing 1 required positional argument: 'reconnect'`）。**只有复用连接才 pre_ping** → 「第一条成功、后续全挂」。现状默认关闭；要开需同时 `DB_POOL_PRE_PING_SHIM=true`。回归 `smoke_db_pool_pre_ping.py`。教训：连接池参数改的是**每次取连接**的高频路径，不能照搬最佳实践。
- **E10 连接池 non-checked-in**：根因 `asyncio.wait_for` 取消在途 DB 操作，来不及 checkin。**未根治**（需把超时下沉到服务端 `MAX_EXECUTION_TIME`）。
- **§30 写工具对象型参数容错必须做在 schema 层**（trace=324c3282c3a243ba）：`StructuredTool.from_function` 依函数签名推断 `args_schema`，`BaseTool._parse_input` 在**执行体之前**校验 → 把容错写在执行体（`_validate_filters`）对类型不符是**死代码**。已修：`agent/tools/agent_tool.py` 用 `Annotated[..., BeforeValidator(...)]` 别名（`JsonObjectArg` 等）标注 `filters/values/columns/group_by/questions`，schema 形态不变，不可解析抛中文 `ValueError`。回归 `smoke_tool_arg_coercion.py`（19 项）。
- **诊断内层中断/恢复**用 `scripts/diag_inner_checkpoint_dump.py`（只读，真实 `AIOMySQLSaver.alist()` 打印检查点历史+pending_writes）：中断 id、resume 投递、工具报错的 ToolMessage 都在里面。日志显示「恢复轮又调了一次 LLM」时先看检查点，别急着归因 §26 config 污染。

## 7. 前端（D:\lingxi-agent-portal）
- React 19 + TS + Vite + Tailwind；SSE 用 `fetch` + `ReadableStream`（**非 EventSource**）。
- `useChat.ts::stopGenerating()` 只是**客户端 abort**，服务端无对应取消接口。
- 无测试框架，纯逻辑校验 `scripts/verify-*.mjs` 用 node 跑；类型检查 `./node_modules/.bin/tsc -b`。
- 既有 lint 报错（非本轮引入）：`App.tsx:46` setState-in-effect、`llm.ts:39` explicit-any。
- 审批/追问卡片：实时路径挂同一 assistant 消息，刷新重建走 `reconcile*Messages` 独立消息 —— 改渲染两边都要考虑。
