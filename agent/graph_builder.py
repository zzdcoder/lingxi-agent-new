"""
主图组装

基于 StateGraph 构建 Agent 主图（§33 起 merge 节点已移除）：
intent_router → 条件路由（knowledge / chat / task_agent）→ finalize → END

为什么没有 merge 节点（§33 决策记录）：
1. §27 把多意图从并行改为**串行**后，每个 superstep 只有一个前驱，barrier 语义已失效；
2. 其 LLM 合并路径早已默认关闭（原开关 `agent_merge_llm_enabled`，§33 已连同代码删除），
   实际只剩字符串拼接；
3. `_recover_knowledge_branch` 在串行模式下是死代码（仅并行回滚路径需要）。

于是 merge 的 5 项子职责按性质重新分配：
- **输出编排（拼接）** → 下移到 `finalize`（唯一的 final_response 生产点）；
- **跨轮状态隔离** → 上移到 `intent_router` 入口清零（上游保证优于下游防御）。
  安全性依据：`Command(resume)` 从断点继续、**不会重跑**入口节点，因此清零不会
  误伤「并行审批中断场景下必须保留给 resume 的 rag_answer」（§17.2.4）；
- **推送去重记账** → 下移到 SSE 队列自身（`agent.streaming.pushed_chars`）。
  「用户已经看到过什么」是传输层的事实，不该进领域 state、更不该进 MySQL 检查点；
- **barrier 汇聚 / LLM 合并 / recover 补跑** → 删除。

`finalize` **保留**且职责加重（§33 契约节点原则）：
它是企业级系统的「契约节点」——输入是任意形态的中间态，输出是唯一形态的终态。
判断一段收尾逻辑该不该是图节点，看它**是否需要中断恢复后重放**：
- 需要重放（审计落库、状态迁移）→ 必须是节点，才能跟着检查点一起 resume；
- 不需要重放（拼字符串、去重推送）→ 不该是节点，否则白占 superstep、
  白写一次检查点、还被 recursion_limit 计数。

**观测与加固**：
- 全部节点挂载 `agent.observability.node_trace`：记录调用量 / 耗时 / 异常，消除零日志盲区；
- finalize 为**出边可达 END 的唯一汇聚点**，其异常绝不允许中断图执行（内层全部 best-effort）；
- finalize 节点将 `final_response` / `rag_answer` 快照回写 task_execution（补齐 §8.1 审计字段）。
"""
import logging
from typing import Optional, Union
from urllib.parse import quote_plus

from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END

from agent.state import AgentState
from core.config import settings
from agent.streaming import get_sse_queue, pushed_chars_of, put_content
from agent.observability import (
    K_INTENT_PREFIX,
    get_trace_id,
    metrics,
    node_trace,
)

logger = logging.getLogger(__name__)

# 节点名常量
NODE_INTENT_ROUTER = "intent_router"
NODE_KNOWLEDGE = "knowledge"
NODE_CHAT = "chat"
NODE_TASK_AGENT = "task_agent"
NODE_FINALIZE = "finalize"

# 拼接模式的分段标题（§27.4.1，finalize 免 LLM 路径使用）
CONCAT_RAG_HEADER = "【知识依据】"
CONCAT_TASK_HEADER = "【执行结果】"


# =============================================================================
# 节点导入（惰性，避免阶段间强依赖）
# =============================================================================

def _import_node_modules() -> dict:
    """导入已实现的节点模块（缺失时跳过，保证图可逐步扩展）。"""
    nodes = {}
    try:
        from agent.nodes.knowledge_node import knowledge_node
        from agent.nodes.chat_node import chat_node
        nodes[NODE_KNOWLEDGE] = knowledge_node
        nodes[NODE_CHAT] = chat_node
    except ImportError as e:
        logger.warning(f"基础节点导入失败: {e}")
    try:
        from agent.nodes.task_node import task_agent_node
        nodes[NODE_TASK_AGENT] = task_agent_node
    except ImportError:
        logger.info("任务节点未注册（阶段 2 尚未实现），task 意图暂路由到 chat 兜底")
    return nodes


# =============================================================================
# 节点实现
# =============================================================================

@node_trace(NODE_INTENT_ROUTER)
async def intent_router_node(
    state: AgentState, config: RunnableConfig | None = None
) -> dict:
    """
    意图识别节点：分层判定（规则门控 → 决策缓存 → 向量就近 → LLM 兜底）。

    §16 优化：规则层命中时**完全不调用 LLM**（斜杠命令、寒暄、数据库强信号、
    短追问继承），LLM 只负责真正需要语义理解的长尾输入。

    :param state: 图状态
    :param config: 运行配置
    :return: 状态增量（intents / intent_reason / intent_confidence）
    """
    from agent.intent_router import IntentResult, IntentRouter, get_router
    from agent.intent_gate import KIND_NONE, KIND_SLASH, gate as _gate

    user_input = state["messages"][-1].content
    model = state.get("model", "qwen-turbo")

    # ---- §42：带图消息的前置规则 ----
    # 意图识别以用户文字为依据，和纯文本消息走同一套流程，不单独做图片意图识别。
    # 图片只经 configurable 传递，不进检查点（§42）。
    configurable = (config or {}).get("configurable", {}) if config else {}
    has_image = bool(configurable.get("has_image"))
    if has_image:
        policy, ttl = "deny", 0
        # 纯图片（无文字）：直接走知识库检索，不调用意图分类
        if not user_input.strip() and settings.image_enabled:
            await _prefetch_query_vectors(user_input, config)
            return {
                "intents": ["knowledge_base"],
                "cache_policy": "deny",
                "cache_ttl_seconds": 0,
                "suggested_response": "",
                "rag_answer": None,
                "agent_response": None,
                "final_response": None,
                "task_error": None,
                "tool_calls": [],
                "tool_results": [],
            }

    def _cache(intents: list[str]) -> dict:
        """带图消息一律禁用答案缓存（§42），其余沿用既有判定。"""
        if has_image:
            return {"cache_policy": "deny", "cache_ttl_seconds": 0}
        return _cache_fields(intents)

    # §17.2 跨轮状态隔离：本节点是图入口，**每轮必执行**，因此由它无条件覆盖写入
    # 「本轮计划执行的分支」标记。
    #
    # 为什么必须放在入口节点：LangGraph 检查点按 thread 累积，未执行节点的字段会
    # 保留上一轮旧值。入口节点每轮都跑 → 它的返回值必然覆盖上一轮 → 无需 reducer
    # （单节点写入，不存在并行写冲突），也无需清空任何业务字段。
    if settings.intent_gate_enabled and settings.intent_slash_enabled:
        decision = _gate(user_input, last_intents=state.get("last_intents"))
        if decision.kind == KIND_SLASH:
            metrics.incr(f"{K_INTENT_PREFIX}slash")
            handoff = _slash_handoff(decision.slash_name or "", decision.slash_args or "")
            logger.info(
                f"[Agent-意图] 斜杠命令短路 /{decision.slash_name} "
                f"trace_id={get_trace_id()}"
            )
            # 把指令说明写入 state.reason，chat 分支据此作答（见 chat_node 的 slash 分支）
            return {
                "intents": ["chat"],
                "intent_reason": decision.reason,
                "intent_confidence": 1.0,
                "slash_command": decision.slash_name,
                "slash_args": decision.slash_args,
                "slash_handoff": handoff,
                # 斜杠短路由 chat 节点输出回执（chat 写 rag_answer）
                "executed_branches": ["knowledge"],
                **_reset_outputs(),
                **_cache(["chat"]),
            }
        if decision.kind != KIND_NONE:
            # 规则层其它命中（寒暄/强信号/追问继承）：直接给确定性意图，省掉 LLM
            metrics.incr(f"{K_INTENT_PREFIX}{decision.rule}")
            result = IntentRouter._to_result(decision)
            logger.info(
                f"[Agent-意图] 规则命中 rule={decision.rule} intents={result.intents} "
                f"trace_id={get_trace_id()}"
            )
            for intent in result.intents:
                metrics.incr(f"{K_INTENT_PREFIX}{intent}")
            return {
                "intents": result.intents,
                "intent_reason": result.reason,
                "intent_confidence": result.confidence,
                "executed_branches": _planned_branches(result.intents),
                **_reset_outputs(),
                **_cache(result.intents),
            }

    # §18.5：入口预计算 query 双向量（稠密 + 稀疏，一次 API 调用全链路复用）。
    #
    # 原实现里 query_embedding 由**下游**的 knowledge_node 计算并回写 state，
    # 而本节点更早执行，因此传给意图层的向量恒为 None
    # → L2「向量就近原型」判定层从不生效（§16 设计的能力实际是死代码）。
    # 改为入口算一次，供 L2 判定 / 知识检索 / 语义缓存三层复用。
    #
    # 传递方式用 `config["configurable"]` 而**不是** state：1024 维稠密向量写进
    # state 会被检查点（MySQL）逐轮序列化落库，既撑大存储又拖慢 checkpoint 写入；
    # configurable 不进检查点，且同一次 run 内对下游节点可见。
    query_embedding = None
    if settings.cache_embed_prefetch_enabled:
        query_embedding = await _prefetch_query_vectors(user_input, config)

    router = get_router(model)
    try:
        result = await router.classify(
            user_input,
            query_embedding=query_embedding,
            last_intents=state.get("last_intents"),
        )
    except Exception as e:
        # §19.1 最后一道防线：意图判别是「优化项」而非「必经项」，任何漏出来的
        # 异常都不得击穿主链路。线上曾因 max_tokens 被思考 token 吃满导致
        # LengthFinishReasonError 上抛，整条请求 500——这里兜住，降级 chat 继续跑。
        logger.error(
            f"[Agent-意图] 分类异常，降级为 chat: {type(e).__name__}: {e} "
            f"trace_id={get_trace_id()}"
        )
        metrics.incr(f"{K_INTENT_PREFIX}degraded")
        result = IntentResult(
            intents=["chat"], reason=f"意图识别异常降级: {type(e).__name__}", confidence=0
        )
    logger.info(
        f"[Agent-意图] intents={result.intents}, "
        f"confidence={result.confidence:.2f}, reason={result.reason[:80]} "
        f"trace_id={get_trace_id()}"
    )
    # 意图分布观测（多为粗粒度标签，避免高基数）
    for intent in result.intents:
        metrics.incr(f"{K_INTENT_PREFIX}{intent}")
    return {
        "intents": result.intents,
        "intent_reason": result.reason,
        "intent_confidence": result.confidence,
        "executed_branches": _planned_branches(result.intents),
        **_reset_outputs(),
        **_cache(result.intents),
    }


def _reset_outputs() -> dict:
    """
    本轮输出字段清零（§33，替代 merge 的跨轮残留隔离）。

    **为什么放在入口节点**：LangGraph 检查点按 thread 累积，未执行节点的字段会
    保留上一轮的旧值。本轮只路由 task 单分支时，上一轮的 `rag_answer` 仍在 channel
    里，下游若按「字段非空」判定就会把无关的历史内容拼进回答（串味幻觉）。

    改由入口节点每轮无条件覆盖写入 None，把「下游防御」换成「上游保证」：
    下游（finalize）读到的业务输出字段必然是**本轮**的，判据从两处收敛到零处。

    **为什么这不会误伤审批恢复**：`Command(resume=...)` 是从检查点断点继续，
    入口节点**不会重跑**，因此并行审批中断场景下「必须保留给 resume 合并的
    rag_answer」天然不受影响（§17.2.4 的约束继续成立）。

    受 `agent_merge_cross_turn_guard` 控制：关闭时退回旧行为（不清零，
    由 finalize 内的 executed_branches 兜底判据防御）。
    """
    if not getattr(settings, "agent_merge_cross_turn_guard", True):
        return {}
    return {
        "rag_answer": None,
        "task_answer": None,
        "final_response": None,
        "error": None,
    }


def _cache_fields(intents: list) -> dict:
    """
    生成本轮的答案缓存准入字段（§18.2）。

    与 `executed_branches` 同理：由入口节点每轮覆盖写入，避免检查点里
    上一轮的策略残留影响本轮判定。

    容错：本函数在主链路的**必经路径**上（每次 merge 前的路由返回都要走到），
    因此任何异常都不得向上抛——按「保守」原则降级为 DENY（不缓存），
    保证主链路永远能拿到两个字段。
    """
    try:
        from agent.intent_gate import cache_policy_for

        policy, ttl = cache_policy_for(intents)
    except Exception as e:
        # 缓存准入是加速项而非功能项：取不到策略就禁用缓存，不影响作答
        logger.warning(f"[Agent-意图] 缓存策略计算失败，降级为不缓存: {e}")
        policy, ttl = "deny", 0
    return {"cache_policy": policy, "cache_ttl_seconds": ttl}


async def _prefetch_query_vectors(user_input: str, config) -> Optional[list]:
    """
    预计算 query 稠密 + 稀疏向量，写入 configurable 供下游复用（§18.5）。

    三个消费方：
    1. 意图层 L2「向量就近原型」判定（此前恒为 None，从未生效）；
    2. knowledge_node 的混合检索（稠密 + 稀疏）；
    3. 语义缓存的相似查询（复用预计算向量，省一次 embedding）。

    best-effort：失败时返回 None，下游各自按需重算，不影响主链路。

    :return: 稠密向量（失败为 None）
    """
    try:
        import asyncio

        from embeddings.embedding_deal import DashScopeEmbedding

        dense, sparse = await asyncio.to_thread(
            DashScopeEmbedding(api_key=settings.api_key).embed_query_with_sparse,
            user_input,
        )
    except Exception as e:
        logger.warning(f"[Agent-意图] query 向量预计算失败（下游按需重算）: {e}")
        return None

    # 写入 configurable（不进检查点），供 knowledge_node 复用
    if config is not None:
        try:
            cfg = config.setdefault("configurable", {})
            if isinstance(cfg, dict):
                cfg["query_embedding"] = dense
                cfg["query_sparse"] = sparse
        except Exception as e:
            logger.debug(f"[Agent-意图] 向量写入 configurable 失败（下游按需重算）: {e}")
    return dense


def _planned_branches(intents: list) -> list:
    """
    根据本轮意图推导「计划执行的分支名」（§17.2 跨轮状态隔离）。

    映射规则与 `route_by_intents` 保持一致：
    - chat / knowledge_base 单分支 → 由 chat 或 knowledge 节点产出 rag_answer，
      故统一记为 "knowledge"（两者都写 rag_answer 字段）；
    - task 参与时 → 走 task_agent 节点，记为 "task_agent"。

    注意：返回的是**计划**而非**实际**。节点执行异常时会返回 `rag_answer: None`
    （见 knowledge_node 的 except 分支），merge 的 `if rag and task` 仍不成立，
    因此「计划」判据与实际判据在此场景下等价，无需额外区分。
    """
    intents = set(intents or [])
    planned: list = []
    if "chat" in intents or "knowledge_base" in intents:
        planned.append("knowledge")
    if "task" in intents:
        planned.append("task_agent")
    return planned


# 斜杠命令说明表（与 agent/intent_gate.SLASH_COMMANDS 对齐，仅用于回执文案）
_SLASH_HELP: dict[str, str] = {
    "clear": "「清空上下文」请使用前台按钮或 `/api/conversations` 接口，本服务不在服务端清除会话数据。",
    "new": "「新建会话」请在前台点击「新建对话」，本服务会自动分配新的会话 ID。",
    "stop": "如需中止当前生成，请直接关闭应答卡片或刷新页面；服务端会随连接断开释放资源。",
    "help": "可用指令：`/help`、`/status`、`/clear`、`/new`、`/stop`。直接在输入框用自然语言提问也可以。",
    "status": "服务状态查询请访问 `GET /health?detailed=true`；运行指标请访问 `GET /api/agent/metrics`。",
}


def _slash_handoff(name: str, args: str) -> str:
    """生成斜杠命令的本地回执（免 LLM，保证指令类输入零延迟）。"""
    tip = _SLASH_HELP.get(name)
    if tip:
        return tip
    return f"暂不支持的指令 `/{name}`。{_SLASH_HELP['help']}"



def route_by_intents(state: AgentState) -> Union[str, list[str]]:
    """
    根据多意图返回路由目标。

    - 返回节点名**列表**时，LangGraph 会在同一 superstep 并行执行多个节点；
    - 返回单个节点名则走单分支。

    意图组合规则（设计文档 §5.2 / §27.3）：
    - 仅 ["chat"] → chat
    - 仅 ["knowledge_base"] / 仅 ["task"] → 单分支
    - ["task","knowledge_base"] → **串行**：先 knowledge，再由
      `route_after_knowledge` 接力进 task_agent（§27.3.1）
    - 异常/低置信度（意图识别已降级为 chat）→ chat

    §27.3 为什么由并行改为串行：
    1. 并行时两分支各自检索知识库，任务分支看不到知识分支的产出，只能重复检索；
    2. 并行结果必须靠一次额外的 LLM 合并（原超时 60s × 重试 1 次 = 最坏 120s，
       且位于 DAG 必经汇聚点；§33 起该路径已整体删除）；
    3. 并行审批中断会**取消**仍在执行的知识分支，恢复后需 `_recover_knowledge_branch`
       补跑（§14.2）；串行时知识分支早已落检查点，天然可用。
    串行后两分支都记为已执行（`executed_branches`），由 finalize 统一拼接。

    回滚：`agent_multi_intent_serial=False` 时恢复原并行 fan-out。
    """
    intents = set(state.get("intents") or ["chat"])
    if intents == {"task", "knowledge_base"}:
        if not _is_node_registered(NODE_TASK_AGENT):
            # 任务节点未注册（阶段 1 主图）→ 退化为仅知识库
            logger.info(
                f"[Agent-路由] {sorted(intents)} -> {NODE_KNOWLEDGE}（任务节点未注册） "
                f"trace_id={get_trace_id()}"
            )
            return NODE_KNOWLEDGE
        if getattr(settings, "agent_multi_intent_serial", True):
            logger.info(
                f"[Agent-路由] {sorted(intents)} -> 串行 "
                f"{NODE_KNOWLEDGE} → {NODE_TASK_AGENT} trace_id={get_trace_id()}"
            )
            return NODE_KNOWLEDGE
        logger.info(
            f"[Agent-路由] {sorted(intents)} -> 并行 "
            f"[{NODE_KNOWLEDGE}, {NODE_TASK_AGENT}] trace_id={get_trace_id()}"
        )
        return [NODE_KNOWLEDGE, NODE_TASK_AGENT]
    if "task" in intents:
        target = NODE_TASK_AGENT if _is_node_registered(NODE_TASK_AGENT) else NODE_CHAT
    elif "knowledge_base" in intents:
        target = NODE_KNOWLEDGE
    else:
        target = NODE_CHAT
    logger.info(f"[Agent-路由] {sorted(intents)} -> {target} trace_id={get_trace_id()}")
    return target


def route_after_knowledge(state: AgentState) -> str:
    """
    知识分支执行后的去向（§27.3.2）。

    **判据只看意图与节点可用性，不看知识分支是否成功。** 知识分支失败
    （`rag_answer=None`，见 knowledge_node 的 except 分支）时仍必须进任务分支：
    任务分支自带 `search_knowledge`，可以自行补检索自愈；若因失败改道 finalize，
    会**直接丢掉任务意图**（用户明确要求的数据操作不会被执行）。

    非多意图（仅 knowledge_base / chat）→ 返回 finalize（§33：原 merge 已移除）。

    :return: 下一节点名（"task_agent" 或 "finalize"）
    """
    intents = set(state.get("intents") or [])
    if (
        "task" in intents
        and _is_node_registered(NODE_TASK_AGENT)
        and getattr(settings, "agent_multi_intent_serial", True)
    ):
        logger.info(f"[Agent-路由] 知识分支完成 -> {NODE_TASK_AGENT}（串行接力）")
        return NODE_TASK_AGENT
    return NODE_FINALIZE


_registered_nodes: set = set()


def _register_node(name: str) -> None:
    """标记某节点已注册到图。"""
    _registered_nodes.add(name)


def _is_node_registered(name: str) -> bool:
    """判断节点是否已注册。"""
    return name in _registered_nodes


def _concat_answers(rag: str, task: str) -> str:
    """
    拼接两段分支产出（§27.4.1；§33 起由 finalize 调用）。

    与裸拼接 `f"{rag}\\n\\n{task}"` 的区别：加固定小标题，让用户分得清
    「依据」与「结果」；任一段缺失时退化为单段输出，不产生空标题。

    :param rag: 知识库分支产出
    :param task: 任务分支产出
    :return: 拼接后的最终回答
    """
    if not rag:
        return task or ""
    if not task:
        return rag
    return f"{CONCAT_RAG_HEADER}\n{rag}\n\n{CONCAT_TASK_HEADER}\n{task}"


async def _recover_knowledge_branch(
    state: AgentState, config: RunnableConfig | None
) -> Optional[str]:
    """
    重新执行知识库分支以恢复 rag_answer（并行中断取消场景）。

    复用 knowledge_node 节点逻辑，但抑制其 SSE 流式输出——恢复后的合并
    结果由上层（审批服务 resume_graph / 正常流）统一推送，避免重复内容。
    恢复失败时返回 None，merge 继续按容错策略输出剩余分支结果。
    """
    try:
        from agent.nodes.knowledge_node import knowledge_node

        quiet_config = config
        if config is not None and "configurable" in config:
            quiet_config = {
                **config,
                "configurable": {**config["configurable"], "sse_queue": None},
            }
        out = await knowledge_node(state, quiet_config)
        return out.get("rag_answer")
    except Exception as e:
        logger.warning(f"[Agent-汇总] 恢复知识库分支失败: {e}")
        return None


@node_trace(NODE_FINALIZE)
async def finalize_node(
    state: AgentState, config: RunnableConfig | None = None
) -> dict:
    """
    收尾节点（§33 **契约节点**）：产出 final_response、回写审计快照、必要时补推。

    它是本图**唯一可达 END 的汇聚点**，也是唯一允许产出 final_response 的地方。
    三段职责，顺序固定：
    1. **输出编排**：分支未产出 final_response 时用 `_concat_answers` 拼接
       （这是原 merge 节点唯一有效的职责，§27.4.1）；
    2. **审计快照**：final_response / rag_answer 回写 task_execution（§8.1）；
    3. **终态兜底 + 补推**：任何分支失败都不允许空返回。

    **为什么这三件事必须在图内、而不能上移到 API 层**：它们需要「中断恢复后重放」。
    审批恢复走 `Command(resume=...)` 从断点继续，只有图内节点会跟着检查点一起
    重放；若搬到 `run_graph()` 的 finally，恢复路径必须自己再实现一遍
    （现状 `approval_service` 已有一份重复收尾，再加一份就是第三份）。

    去重判据（§33，替代原 `pushed_contents` / `final_push_suppressed` 机制）：
    读 SSE 队列自身的 `pushed_chars` 计数 ——「用户已经看到过什么」是**传输层事实**，
    不该进领域 state，更不该落 MySQL 检查点（历史上那套机制「三重失效」正是
    跨层耦合的必然症状）。计数为 0 才补推，保证：
    - 分支已推过内容 → 拼接结果/单段结果都是已推内容的组合 → 不重复推；
    - 分支一条都没推出来（静默失败 / error 兜底）→ 补推兜底文案，用户才看得到原因。
    """
    intents = set(state.get("intents") or [])
    rag = state.get("rag_answer")
    task = state.get("task_answer")

    # ---- 0. 跨轮残留兜底过滤（§17.2 → §33） ----
    # 主防线是入口节点的 `_reset_outputs()` 清零；这里是**唯一**的第二道判据，
    # 用于两种场景：① `agent_merge_cross_turn_guard=False` 关掉入口清零；
    # ② 任何绕过入口的路径（例如手工 `aupdate_state`）。
    #
    # 判据：`executed_branches` 为空视为「未知」→ 放行（保守，避免拦掉真实结果）。
    # 过滤结果**就地传给** `_persist_final_snapshot`，全流程只有这一处判据。
    executed = set(state.get("executed_branches") or [])
    if getattr(settings, "agent_merge_cross_turn_guard", True) and executed:
        if "knowledge" not in executed:
            if rag:
                metrics.incr("agent.finalize.stale_rag_ignored")
                logger.warning(
                    f"[Agent-收尾] 忽略跨轮残留的 rag_answer（本轮未执行该分支）"
                    f" len={len(rag)} trace_id={get_trace_id()}"
                )
            rag = None
        if "task_agent" not in executed:
            if task:
                metrics.incr("agent.finalize.stale_task_ignored")
                logger.warning(
                    f"[Agent-收尾] 忽略跨轮残留的 task_answer（本轮未执行该分支）"
                    f" len={len(task)} trace_id={get_trace_id()}"
                )
            task = None

    # 审批中断恢复容错（**仅并行回滚路径** `agent_multi_intent_serial=False`）：
    # 知识分支被并行中断取消时补跑。§27.3.3：串行模式下必须禁用——串行时知识
    # 分支早已跑完，在此补跑等于把「重复生成」搬到用户已看到任务结果之后。
    if (
        not rag
        and "knowledge_base" in intents
        and not getattr(settings, "agent_multi_intent_serial", True)
    ):
        rag = await _recover_knowledge_branch(state, config)

    # ---- 1. 输出编排（原 merge 的拼接职责） ----
    # **不读** `state["final_response"]`：本节点是它唯一的生产者（全仓无其他写入点），
    # 唯一可能读到的非空值就是**检查点里上一轮的残留**——那正好是 §17.2 要防的串味。
    # 拼接源只有本轮已过滤的 rag / task，判据因此闭合。
    final = _concat_answers(rag or "", task or "")
    metrics.incr(
        "agent.finalize.mode.concat" if (rag and task) else "agent.finalize.mode.passthrough"
    )

    # ---- 2. 审计快照（best-effort；置于补推之前 —— 合规优先于展示） ----
    # 传入已过滤的 rag，函数内不再重复判一次（旧实现两处各判一遍，判据会漂移）。
    await _persist_final_snapshot(config, state, final, rag)

    # ---- 3. 终态兜底 + 补推 ----
    if not final:
        error = state.get("error")
        final = f"处理失败：{error}" if error else "暂无可用结果"
        logger.info(
            f"[Agent-收尾] 无任何分支产出，兜底输出 error={error} "
            f"trace_id={get_trace_id()}"
        )

    await _push_final_response(config, final)
    # 显式回写 final_response：不再依赖「merge 写过、finalize 不写就沿用」这种
    # 隐式检查点累积约定（那种约定在 schema 变更时会静默失效）。
    return {"final_response": final}


async def _push_final_response(
    config: RunnableConfig | None, content: str
) -> None:
    """
    补推最终回答（§20 F2.4 / §33，best-effort）。

    开关 `agent_push_final_response` 关闭时直接返回。

    去重判据（§33）：SSE 队列上已有正文推送（`pushed_chars > 0`）就跳过，
    避免用户把同一段文字看两遍。这个计数跨分支、跨恢复轮累积，恰好等于
    「用户在本轮/本次审批流程里已经看到多少正文」。

    :param config: 运行配置（取 sse_queue）
    :param content: 待补推内容
    """
    if not content:
        return
    if not getattr(settings, "agent_push_final_response", True):
        return
    queue = get_sse_queue(config)
    if queue is None:
        return
    if pushed_chars_of(queue) > 0:
        metrics.incr("agent.finalize.push_skipped_duplicate")
        logger.info(
            f"[Agent-收尾] 分支已推送过内容，跳过补推 "
            f"len={len(content)} trace_id={get_trace_id()}"
        )
        return
    try:
        await put_content(queue, content, branch="final")
    except Exception as e:
        # 推送失败不得影响图执行收尾（与分支节点的容错策略一致）
        logger.warning(f"[Agent-收尾] final_response 补推失败（非致命）: {e}")


async def _persist_final_snapshot(
    config: RunnableConfig | None,
    state: AgentState,
    final: Optional[str] = None,
    rag: Optional[str] = None,
) -> None:
    """
    将最终回答与知识库分支快照写入 task_execution（补齐审计字段）。

    定位策略：优先使用状态中的 task_execution_id；缺失时取该会话最近一条
    running 记录（任务分支已在其中写 tool_calls / task_answer）。

    :param final: 本轮最终回答。§33 起由 `finalize_node` 显式传入，不再读
                  `state["final_response"]` —— 该字段在移除 merge 后不一定已被写入，
                  若继续读 state 会出现「落库值为 None」的静默失败。
    :param rag: **已按 executed_branches 过滤过**的知识库产出（§33）。由调用方
                传入而非本函数读 state，保证全流程只有一处跨轮判据、不会漂移。
    """
    db = (config or {}).get("configurable", {}).get("db") if config else None
    if db is None:
        return
    conversation_id = state.get("conversation_id")
    task_id = state.get("task_execution_id")
    if not conversation_id and not task_id:
        return
    try:
        from sqlalchemy import select

        from models.task_model import TaskExecution

        stmt = select(TaskExecution)
        if task_id:
            stmt = stmt.where(TaskExecution.id == task_id)
        else:
            stmt = stmt.where(
                TaskExecution.conversation_id == conversation_id,
                TaskExecution.status == "running",
            )
        result = await db.execute(
            stmt.order_by(TaskExecution.created_at.desc()).limit(1)
        )
        record = result.scalars().first()
        if record is None:
            return
        final_text = final if final is not None else state.get("final_response")
        if final_text:
            record.result = final_text

        # ------------------------------------------------------------------
        # §33：rag 由调用方传入，且**已在 `finalize_node` 内按 executed_branches
        # 过滤过一次**。此处不再判第二次 —— 旧实现 merge 与 finalize 各判一遍，
        # 两处实现一旦漂移，审计里就会出现「本轮任务是删除用户，rag_answer 却是
        # 上一轮退货流程」的串味记录，复盘时极易误判「任务分支也回答了知识库问题」。
        # ------------------------------------------------------------------
        if rag:
            record.rag_answer = rag
        await db.commit()
        logger.debug(f"[Agent-收尾] 审计快照已回写: task_id={record.id}")
    except Exception as e:
        try:
            await db.rollback()
        except Exception:
            pass
        logger.warning(f"[Agent-收尾] 审计快照回写失败（非致命）: {e}")


# =============================================================================
# 主图构建
# =============================================================================

def build_graph(checkpointer=None):
    """
    构建 Agent 主图。

    :param checkpointer: LangGraph 检查点（阶段 3 挂载 MySQLAsyncSaver）
    :return: 编译后的图
    """
    g = StateGraph(AgentState)

    nodes = _import_node_modules()
    _registered_nodes.clear()

    g.add_node(NODE_INTENT_ROUTER, intent_router_node)
    if NODE_KNOWLEDGE in nodes:
        g.add_node(NODE_KNOWLEDGE, nodes[NODE_KNOWLEDGE])
        _register_node(NODE_KNOWLEDGE)
    if NODE_CHAT in nodes:
        g.add_node(NODE_CHAT, nodes[NODE_CHAT])
        _register_node(NODE_CHAT)
    if NODE_TASK_AGENT in nodes:
        g.add_node(NODE_TASK_AGENT, nodes[NODE_TASK_AGENT])
        _register_node(NODE_TASK_AGENT)

    g.add_node(NODE_FINALIZE, finalize_node)

    g.add_edge(START, NODE_INTENT_ROUTER)

    # 条件路由：映射值为节点名或节点名列表（列表 → 并行 fan-out）
    path_map = {}
    if _is_node_registered(NODE_KNOWLEDGE):
        path_map[NODE_KNOWLEDGE] = NODE_KNOWLEDGE
    if _is_node_registered(NODE_TASK_AGENT):
        path_map[NODE_TASK_AGENT] = NODE_TASK_AGENT
    if _is_node_registered(NODE_CHAT):
        path_map[NODE_CHAT] = NODE_CHAT
    g.add_conditional_edges(NODE_INTENT_ROUTER, route_by_intents, path_map)

    # §27.3.2：知识分支的出边为**条件边** —— 多意图串行时由它接力进任务分支。
    # ⚠️ 不能再对同一节点同时添加固定边与条件边（LangGraph 视为重复边）。
    # 判据见 `route_after_knowledge`：只看意图，不看知识分支成败（失败也必须进任务自愈）。
    if _is_node_registered(NODE_KNOWLEDGE):
        kb_map = {NODE_FINALIZE: NODE_FINALIZE}
        if _is_node_registered(NODE_TASK_AGENT):
            kb_map[NODE_TASK_AGENT] = NODE_TASK_AGENT
        g.add_conditional_edges(NODE_KNOWLEDGE, route_after_knowledge, kb_map)

    # §33：分支直接汇入 finalize（原 merge barrier 已移除）。
    # 单意图路径下 finalize 的入边唯一；多意图串行路径下由 task_agent → finalize。
    for name in (NODE_CHAT, NODE_TASK_AGENT):
        if _is_node_registered(name):
            g.add_edge(name, NODE_FINALIZE)

    g.add_edge(NODE_FINALIZE, END)

    return g.compile(checkpointer=checkpointer)


# =============================================================================
# 全局图单例
# =============================================================================

_graph = None
_checkpointer = None
_saver_ctx = None


def set_checkpointer(checkpointer) -> None:
    """设置全局检查点（阶段 3 由 lifespan 注入 MySQLAsyncSaver）。"""
    global _checkpointer
    _checkpointer = checkpointer


def get_checkpointer():
    """获取全局检查点（None 表示未启用审批模式）。"""
    return _checkpointer


def _mysql_url() -> str:
    """构造 langgraph MySQL 检查点连接串（aiomysql 驱动）。"""
    return (
        f"mysql+aiomysql://{settings.db_user}:{quote_plus(settings.db_password)}"
        f"@{settings.db_host}:{settings.db_port}/{settings.db_name}"
    )


async def init_checkpointer() -> bool:
    """
    初始化 MySQL 检查点（lifespan 启动时调用）。

    失败降级为无审批模式：返回 False，主图不挂检查点、任务 Agent 不绑定写工具。
    """
    global _checkpointer, _saver_ctx
    if _checkpointer is not None:
        return True
    try:
        from langgraph.checkpoint.mysql.aio import AIOMySQLSaver

        _saver_ctx = AIOMySQLSaver.from_conn_string(_mysql_url())
        saver = await _saver_ctx.__aenter__()
        await saver.setup()
        _checkpointer = saver
        try:
            get_graph(rebuild=True)
        except Exception as e:
            logger.warning(f"Agent 主图重建失败（将按需重试）: {e}")
        logger.info("审批检查点初始化完成（MySQL）")
        return True
    except Exception as e:
        logger.warning(f"审批检查点初始化失败（降级为无审批模式）: {e}")
        _saver_ctx = None
        _checkpointer = None
        return False


async def close_checkpointer() -> None:
    """关闭检查点连接（lifespan 退出时调用）。"""
    global _checkpointer, _saver_ctx
    if _saver_ctx is not None:
        try:
            await _saver_ctx.__aexit__(None, None, None)
        except Exception:
            pass
        _saver_ctx = None
    _checkpointer = None


def get_graph(rebuild: bool = False):
    """
    获取编译后的主图（惰性构建 + 缓存）。

    :param rebuild: 强制重建（依赖注册变化时使用）
    :return: 编译后的图
    """
    global _graph
    if _graph is None or rebuild:
        _graph = build_graph(checkpointer=_checkpointer)
        logger.info("Agent 主图编译完成")
    return _graph
