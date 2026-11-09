"""
Agent 图状态定义

使用 LangGraph 的 StateGraph 管理主图状态。状态字段按职责分块：
- 会话上下文：会话/用户/模型/消息
- 意图识别：多标签意图 + 理由 + 置信度
- 知识库问答：检索文档与 RAG 分支产出
- 任务执行：任务记录 / 工具调用 / 审批相关
- 输出：收尾节点（finalize）产出的最终回答
"""
from typing import TypedDict, Annotated, Optional
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    # ---- 会话上下文 ----
    conversation_id: str                 # 会话 ID（= LangGraph thread_id）
    user_id: Optional[str]               # 用户 ID
    username: Optional[str]              # 用户名（用于知识库权限过滤）
    model: str                           # 模型名
    messages: Annotated[list, add_messages]   # 消息列表（含历史 + 当前输入）

    # ---- 意图识别（多标签） ----
    intents: list                        # 多意图列表，如 ["task","knowledge_base"] / ["chat"]
    intent_reason: Optional[str]         # LLM 分类理由（可观测）
    intent_confidence: Optional[float]   # 置信度
    last_intents: Optional[list]         # 上一轮意图（会话内），供短追问继承（§16）
    slash_command: Optional[str]         # 命中的斜杠命令名（§16 规则层短路）
    slash_args: Optional[str]            # 斜杠命令参数
    slash_handoff: Optional[str]         # 斜杠命令本地回执文案（免 LLM 直接输出）

    # ---- 答案缓存准入（§18.2，由入口节点每轮覆盖写入） ----
    # 语义「答案缓存」命中会跳过整条执行链路（不检索、不生成、不执行工具、
    # 不留审计），因此必须先由意图判定它的准入结果，再决定是否去查缓存。
    # 这两项与 executed_branches 同理，由 intent_router_node 每轮无条件覆盖，
    # 避免检查点里上一轮的策略残留影响本轮。
    cache_policy: Optional[str]          # allow / short / deny
    cache_ttl_seconds: Optional[int]     # 本轮答案缓存可用的 TTL（deny 时为 0）

    # ---- 知识库问答 ----
    context_docs: list                   # 检索到的文档
    context_text: Optional[str]          # 格式化后的上下文
    cached_answer: Optional[str]         # 语义缓存命中时直接使用
    rag_answer: Optional[str]            # 知识库分支产出（并行场景下与任务分支隔离）

    # ---- 任务执行 ----
    task_execution_id: Optional[str]     # 任务执行记录 ID
    tool_calls: list                     # 本次任务的工具调用序列（审计）
    tool_results: list                   # 工具执行结果
    pending_write: Optional[dict]        # 待审批的写操作（工具名/表/参数）
    approval_required: bool              # 是否需要审批
    approval_status: Optional[str]       # pending / approved / rejected
    approval_id: Optional[str]           # 审批单 ID

    # ---- 输出 ----
    task_answer: Optional[str]           # 任务分支产出（含审批后结果，供汇总节点合并）
    final_response: Optional[str]        # 汇总节点合并后的最终回答（供落库与回溯）
    error: Optional[str]                 # 错误信息

    # ---- 推送去重（§33：相关字段已移除）----
    # 原 `pushed_contents` / `final_push_suppressed` 表达的是「用户已经看到过什么」
    # —— 这是**传输层事实**，被塞进领域 state 并落 MySQL 检查点。历史上那套机制
    # 「三重失效」（未声明 → 无调用点 → 分支不写）不是偶然 bug，而是这种跨层耦合
    # 的必然症状：领域 schema 变更会静默打断一个纯表现层的功能。
    #
    # §33 起改由 `agent.streaming.pushed_chars_of(queue)` 在队列对象上记账，
    # 本 schema 不再承载任何表现层状态。新增字段前请先自问：
    # 「这个值只影响用户看到什么，还是会影响下一步算什么？」
    # 只影响前者 → 不要放这里。

    # ---- 本轮分支标记（§17.2 跨轮状态隔离） ----
    # 由入口节点 intent_router_node 每轮**无条件覆盖**写入，值为本轮**计划执行**
    # 的分支名列表（"knowledge" / "task_agent"）。
    #
    # 为什么需要它：LangGraph 检查点（挂 MySQLAsyncSaver，thread_id=conversation_id）
    # 是**按 thread 累积的 channel 存储**——节点只写自己产出的字段，未执行的节点
    # 对应字段会**保留上一轮的旧值**。
    #
    # §33 起主防线已上移为「入口清零」（`_reset_outputs()`），本字段退回**观测与
    # 兜底判据**：`_persist_final_snapshot` 用它决定 rag_answer 该不该回写，
    # 避免审计里出现「本轮任务是删除用户，rag_answer 却是上一轮的退货流程」。
    #
    # 注意：**不要**改成在入口清空 executed_branches 之外还去清其他业务字段的
    # 「兜底副本」—— 清零只做一次，判据只留一处，这是 §33 的核心收敛目标。
    executed_branches: list
