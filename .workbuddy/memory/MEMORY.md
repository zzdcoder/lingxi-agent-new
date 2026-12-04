# 项目长期记忆（灵犀 Agent）

> 只留「跨会话必须记住的结论」。细节见 `docs/*.md`、`.workbuddy/memory/YYYY-MM-DD.md` 与代码 § 注释（当前到 §35）。

## 0. 工程约定
- 冒烟 `scripts/smoke_*.py`（离线、只断言不变量）；诊断 `scripts/diag_*.py`；回归必须 import 生产实现。
- 观测走 `agent/observability.py::metrics`（键 `agent.*`/`task.*`/`cache.*`）；审计字段 `tool`/`params_summary`/`result_summary`。
- Windows + 中文长文本**禁止 heredoc 追加**，用 Write 或 `write_text(encoding='utf-8')`。
- 跑脚本用 `.venv/Scripts/python.exe`（Py3.13）。栈：langgraph 1.2.10 / langchain 1.3.10 / langchain-core 1.6.1 / qdrant-client 1.19.0 / checkpoint-mysql 3.0.0 / aiomysql 0.2.0 / torch 2.6.0+cpu。

## 1. 架构骨架
- 主图 `intent_router → 条件路由(knowledge/chat/task_agent) → finalize → END`，**4 个 superstep**（单意图 3）。**merge 节点已删除**（2026-10-22），别按 5 节点找。
- §27 起多意图 `{task,kb}` **串行接力**，回滚开关 `agent_multi_intent_serial=False`。
- **节点该不该存在**：看收尾逻辑是否需中断恢复后重放。需要（审计落库/状态迁移）→ 必须是节点；不需要 → 图外钩子。
- **StateGraph 只认 schema 声明的 channel**：未声明字段写入**静默丢弃** → 新字段没生效先查 `agent/state.py::AgentState`。
- `executed_branches` 每轮覆盖写入；`rag_answer`/`task_answer`/`final_response`/`error` 每轮 `_reset_outputs()` 清零。检查点会累积残留，**不能按「字段非空」判**。
- 表现层状态（用户已看到什么）**不进 AgentState**：用 `agent/streaming.pushed_chars_of(queue)` 记账。
- 任务 Agent 是嵌套子 Agent（`agent/nodes/task_node.py` ~2060 行），内层独立 thread + 独立 checkpointer。
- checkpointer 只有 MySQL `AIOMySQLSaver`：初始化失败 → `_checkpointer=None` → **静默退化成无审批模式**。
- 意图 L0 规则 / L1 进程内缓存 / L2 向量就近 / L3 LLM 兜底；LLM 非必经，失败**降级 chat**。

## 2. 中断与恢复（§20/22/24/26/28，详见 `docs/interrupt_resume_design.md`）
- 内层两类中断共存：`ask_user` 的 `clarification`（要 `{answers}`）与 HITL `after_model`（要 `{decisions}`）。`human_in_the_loop.py:435` 取值无兜底 → 投错必 `KeyError('decisions')`。
- **主图 `Command(resume)` 到不了内层**：经 `configurable.approval_resume`/`clarify_resume` 下发，`task_node` 转 `Command(resume=)`。
- 投递前重读悬挂中断并配对（`_match_resume_target`）；判据不足归「未知」放行。**任何 resume 后必判 `result.get("__interrupt__")`**。
- 冗余中断就地消化（`_absorb_reissued_interrupt`）：仅「载荷已批准」∧「本轮确有写成功」。**禁止** `aupdate_state(None, as_node=after_model)`（会把 next 置成 `('tools',)` → 写操作重跑）。
- **`_build_subgraph_config` 必须剔除 LangGraph 内部键**（`__*`/`checkpoint_*`），否则内层抛 `GraphInterrupt` / 恢复落点错位。铁证 `diag_nested_interrupt_form.py`。
- 入口按「内层检查点是否仍有悬挂中断」判活：`_find_running_task(reject_stale=...)` + `_close_stale_running_tasks`，判据失败**保守放行**。
- ⚠️ `aget_tuple` 顶层无 `next`（只在 `aget_state` 的 `StateSnapshot`）→ 相关判据曾是死代码，实际只剩 `pending_writes`。
- 写操作执行与上报解耦：`_persist_write_audit` 独立落库；`_successful_writes` = 写工具 ∧ `ok=True` ∧ 含 `affected_rows`/`inserted_id`。
- 超时：resume 300 / request 180 / task 120 / tool 30 / llm 60。`GraphInterrupt`/超时不走降级重跑。
- 缺口：无任务级 `/cancel`；无失败续跑；重启不自动重放。

## 3. 流式与思考（§21/23）
- 思考两断点：`extra_body={"enable_thinking": True}`（非思考模型会报错 → 前缀白名单）；`langchain_openai` 静默丢 `reasoning_content` → 覆盖 `_convert_chunk_to_generation_chunk`（`core/llm.py`）。`<think>` 过滤必须**有状态**。
- 思考型模型 `max_tokens` 要留 reasoning 预算，否则 `finish_reason=length`。分类/摘要关思考。
- `stream_mode="messages"` 会吐 ToolMessage → 按 `meta["langgraph_node"]=="model"` 过滤。
- **回落只对环境类故障有效**：输入类确定性错误转 `ResumeMismatchError`；`astream` 外层转译 `KeyError('decisions')`（比对 `exc.args[0]`）。
- `put_*` 必须 `-> bool` 并显式 return；SSE 帧必须带 `branch`。

## 4. 任务预算与循环防护（§25）
- 溯源 trace=0e7fc2dd93554f24。根因优先级：工具能力不可达 > 无迭代预算 > 失败不可见 > 提示词无能力边界。
- `recursion_limit` **不是** LLM 预算；真闸门是 `ModelCallLimitMiddleware`（`exit_behavior="error"`）。
- thread_limit 主、run_limit 辅；中间件链**不能挂在 `if approval_mode:` 里**；顺序 ModelCallLimit → HITL → RepeatGuard（`task_guards.py`，同参指纹 ≥3 抛 `RepeatedToolCallError`）。
- 预算/守卫异常进**不回落白名单**；被拒调用必须留痕。熔断器只有系统级故障计 `consecutive_failures`，成功必须清 `last_error`。
- 提示词必须写**能力边界**。

## 5. 多意图串行（§27，`docs/multi_intent_serial_and_context_injection_plan.md`）
- 串行：`route_by_intents` 返回单个 `NODE_KNOWLEDGE`，**判据只看意图与节点可用性**，不看知识分支成败。
- **拼接**在 `finalize_node`（§33 从 merge 迁入）：`_concat_answers` 用「【知识依据】/【执行结果】」，纯字符串无 LLM。
- 上游 context：`state["context_text"]` 限 3000 字拼进任务 Agent system prompt。
- 验收 `smoke_multi_intent_serial.py` + `smoke_cross_turn_isolation.py`。

## 5.5 Langfuse 观测栈（§31；LangSmith 已删净）
- `langsmith` 包删不掉（传递依赖），但无 `LANGSMITH_TRACING` 就不挂 tracer。`docs/langfuse_observability_migration_plan.md` **已不存在，勿引用**。
- 栈 `langfuse>=5,<6` + 服务端 v4（SDK v5 要求 ≥ v4.59.0，自托管 v3 不支持）。⚠️ otel 家族整体对齐 1.45.1。
- 开关 `langfuse_enabled` 默认 False；**`langfuse_base_url` 为空即拒绝启用**。
- Langfuse **必须显式传 `config["callbacks"]`**（入口 + 恢复轮 + 内层子图三处）。
- 脱敏 `observability_mask.py::mask_otel_spans`。⚠️ 钩子抛异常 = 丢整批 span，必须吞。
- `@traceable` 替换必须用 `observability.traced()`（直接 import langfuse 会炸掉未装环境）。

## 6. 通用陷阱
- **改 `prompt_storage.py` 提示词 = 改契约**：`ChatPromptTemplate` 是 f-string 模板，新增 `{xxx}` 不会自动填充，两处 inputs（`knowledge_node` + `rag_conversation_service._stream_rag_response`）必须同步给值，否则 `KeyError` 被吞成「处理失败」。改系统提示词要 bump `cache_prompt_version`。
- **C4+ 判据字段必须对着依赖库真实 schema 核**：字段不存在不报错、只是分支静默失效（踩过：`is_deleted` vs 真列 `deleted`；`checkpoint["next"]`）。
- **跨分支不对称是隐性缺陷高发区**：`last_intents` 只有 `chat_node` 写 → 任务场景短追问继承永不命中。
- **E12 千万别给 aiomysql 开 `pool_pre_ping`**：会「第一条成功、后续全 400」。要开需同时 `DB_POOL_PRE_PING_SHIM=true`。
- 写工具对象型参数容错必须做在 **schema 层**（`Annotated[..., BeforeValidator]`），写在执行体里是死代码。
- 诊断内层中断/恢复用 `scripts/diag_inner_checkpoint_dump.py`。
- **Qdrant 本地磁盘模式有两个硬限制**：① **不支持多实例并发**（`QdrantClient(path=...)` 遇 `.lock` 被占会 `PermissionError`），离线查库要先复制 `qdrant_data/collection` + `meta.json` 到临时目录（跳过 `.lock`）；② **payload 索引无效**（官方告警 "Payload indexes have no effect in the local Qdrant"），过滤永远全量扫描，切服务端 Qdrant 才有效。
- **Qdrant payload 嵌套一层**：写入侧 payload 是 `{"page_content", "metadata": {...}}` → filter key 必须是 **`metadata.doc_id`** 而不是 `doc_id`。查全量 chunk 用 **scroll**（过滤语义）而非 **search**（向量检索语义，受相似度/top_k 影响、漏得更多且看起来正常）。

## 7. 前端（D:\lingxi-agent-portal）
- React 19 + TS + Vite + Tailwind；SSE 用 `fetch` + `ReadableStream`（**非 EventSource**）。
- `stopGenerating()` 只是客户端 abort，服务端无取消接口。无测试框架：逻辑校验 `scripts/verify-*.mjs`（node），类型检查 `tsc -b`。

## 8. 内网依赖与私有源（`docs/offline_deployment_guide.md`、`docs/internal_pypi_guide.md`）
- 四类依赖：pip 包 / 本地模型 `bge-reranker-base`（**在 .gitignore 里**）/ 容器镜像 / 外网 SaaS（搬不进去，必须换实现）。
- 私有源分层：`pypi-proxy`(缓存) + `pypi-hosted-dev`(开发) + `pypi-hosted-release`(测试/生产只读)。
- **启动时只校验不安装**：`deps_sync.py --check` 不一致 exit 2 → fail-fast。增量粒度是 lock 的 sha256。
- **最大阻塞不是 pip**：`llm_base_url` 是 DashScope 公网，`embeddings/embedding_deal.py` 把 base_url **硬编码**成 DashScope → 上线前必须先有内网 LLM 网关。

## 9. 父子检索（§34）
- 两个开关**解耦**：请求级 `segment_mode=parent_child` 决定「怎么写」，全局 `parent_child_enabled` 决定「怎么读」。
- 契约：`/file/process` 一次请求返回扁平 `deal_result`，层级写在 metadata，前端只做一次 group。
- 排除父块只能 `must_not: is_parent==True`，**不能** `must: is_parent==False`（老数据没该字段 → 全量历史瞬间检索不到）。
- 排序用子块、回填用父块（父块不送 bge-reranker，`max_length=512` 会截断）。回填点 id 必须复用 `point_id_of(chunk_id)`。
- `doc_id` 由 `file_id` 兜底；否则 `delete_by_doc_id` 删不掉父块。
- 缓存 `_cache_kb_version()` 必须并入开关维度（`v1|pc1`）。
- 引用溯源：`sources` 帧在正文之前推送；落库写 `AIMessage.additional_kwargs.sources`。**引用帧绝不能计入 `pushed_chars_of`**。

## 10. 分段表（§35，P0：关系存储从向量库迁到 MySQL）
- 表 `document_segment`：父/子同表 + `parent_id` 自引用；**`id = point_id_of(chunk_id)`**，向量点 ID 与主键同算法。仓里**没有 Alembic**。
- `auth_option`/`create_username` 上提为独立列（回填要二次校验，走不了 JSON 索引）。
- 写入顺序：**先分段表、后向量**。分段成功后向量库**只写子块**。
- 回填分流：`HybridRetriever._expand_parents` 是**旧数据兼容路径**；新数据走 `RAGConversationService._expand_parents_from_store`。组装规则统一在 `assemble_with_parents`，**禁止两条路径各写一遍**。
- 回归 `scripts/smoke_segment_store.py`（SQLite 内存库；aiosqlite 不 dispose 会拖住进程退出，需 `_safe_main`）。

## 11. 知识库文档表（§37，详见 `docs/knowledge_document_management.md`）
- 新表 `knowledge_document`（一行 = 一篇已向量化文档，`doc_id` 唯一，与 `document_segment.doc_id` 同口径）。前端 `KnowledgeBasePage` 的数据源；此前整页是 `MOCK_DOCS` 硬编码，后端没有「一篇文档」这一层实体。
- `vector_status`（有没有进检索）与 `status`（让不让它参与检索）**必须分两个字段**：混用会把「向量化失败」显示成「已禁用」，用户点启用无效。
- **upsert 不覆盖 `status` / `recall_count`**：否则重新上传一次，用户显式禁用的文档会悄悄复活并参与检索。
- **禁用/归档必须真的退出检索**：Qdrant payload 没有文档状态字段，只改 MySQL 等于按钮是装饰品。实现在检索后、父块回填前做后过滤（禁用集合 30 秒进程内缓存，读失败按空处理，缺 doc_id 的命中保留）。
- **删除级联顺序不能反**：向量库 → 分段表 → 文档行。反了会留下「列表看不见但仍被检索命中」的幽灵文档。
- 召回次数：**累加**、同文档一次检索只 +1、用**独立会话**（不能在问答主链路的事务里 commit）、异常全吞。
- 接口前缀 `/api/knowledge/documents`，**静态路径必须定义在 `/{doc_id}` 之前**（否则 `/counts` 被当成 doc_id → 404）。
- `_document_stats` 口径：父子模式 `char_count` 取**父块之和**（全相加会重复计入子块）；`chunk_count` 取**实际写进向量库的点数**（§35 后父块不向量化）。
- 历史数据用 `scripts/backfill_knowledge_documents.py` 回填（幂等、只插不存在的 doc_id）。`segment_mode` 在分段表里**没有独立列**（`_LIFTED_KEYS` 剔除了却没落列），只能按有无父块反推。
- 回归：`smoke_document_store.py` / `smoke_document_retrieval_filter.py` / `smoke_knowledge_api.py`（TestClient 必须给 `get_db` 覆盖成 NullPool 独立引擎，复用全局 engine 会跨事件循环在关闭时抛 `'NoneType' object has no attribute 'send'`）。

## 12. 分块管理与 gold chunk（§38，详见 `docs/chunk_management_and_gold_chunk.md`）
- 新列 `document_segment.is_gold` / `chunk_recall_count` / `is_edited`（**没有 Alembic，必须手工幂等 DDL**：`scripts/migrate_chunk_columns.py`）。`is_edited` 用独立布尔，不能比较 created_at/updated_at（入库时两者本身就有毫秒差，刚入库就显示「已编辑」）。
- ⚠️ **Qdrant `set_payload` 的嵌套语义是致命坑（已实测）**：`{"metadata.x": v}` 只在 payload **顶层**造字面键；`{"metadata": {...}}` **整个 metadata 被替换**（doc_id/auth_option 全丢、无报错）。局部更新只能「retrieve → 合并 → 整个 metadata 写回」（`update_chunk_metadata`）。
- 改**子块**正文 = 重算该块向量 + upsert **同一个 point id**（换 id 会召回两份且按 chunk_id 的操作全部失配）；改**父块**正文**不动向量库**（父块不向量化，凭空建点会让它开始参与召回）。
- 块级禁用用 payload `metadata.chunk_enabled=false` + **`must_not`** 过滤（老点没这字段，正向 `must` 会让全量历史瞬间搜不到，同 `is_parent` 的坑）。在过滤阶段排除而非检索后丢弃，否则 top_k 名额被白占。
- 父子模式**分页单位必须是父块**（按扁平分页会翻出「没有上下文的碎片」）；**筛选要看子块**（筛「已禁用」时被禁用的往往是子块，只匹配父块会「列表空空」）。子块按 `parent_id`（父块**行 UUID**）归组，不是 chunk_id。
- gold chunk：**候选内部有界上移**（默认最多 2 位），不做分数加权（RRF≈0.016 与 reranker 0~1 尺度不同，同一权重必坏一套）。**召回集合不变 → 数学上不可能降低召回率**。开关 `gold_chunk_boost_enabled` / `gold_chunk_max_promote`。
- 写操作顺序：**先向量、后 MySQL**（反了会「库里是新文本、检索命中旧文本」且无报错）；改完必须同时清**语义缓存 + 检索缓存**。
- 回归：`smoke_chunk_store.py` / `smoke_chunk_vector_ops.py`（真实副本，断言 payload 不丢 doc_id）/ `smoke_chunk_api.py`（向量写被 patch，真实 MySQL）。


