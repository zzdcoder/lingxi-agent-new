"""
知识库问答节点

复用现有检索流程（混合检索 + 语义缓存 + 压缩历史），通过 KnowledgeService 薄适配层接入。
流程：预计算 embedding → 语义缓存检查 → 混合检索 → 组装 RAG Prompt → LLM 流式生成 → 落库。
产出写入 state["rag_answer"]（并行场景下供 merge 节点合并）。
"""
import asyncio
import logging
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig

from core.config import settings
from prompt.prompt_storage import IMAGE_PROMPT_NOTE, format_intents_for_prompt
from agent.knowledge_service import KnowledgeService, build_sources
from agent.stream_emitter import extract_reasoning, extract_text
from agent.streaming import put_content, put_sources, put_thinking, get_sse_queue
from agent.state import AgentState
from agent.observability import metrics, node_trace

logger = logging.getLogger(__name__)

# 检索返回文档数（与旧接口一致）
RETRIEVE_TOP_K = 4

# 模拟流式输出时每块字符数（语义缓存命中场景）
CACHE_CHUNK_SIZE = 20


def _intents_key(state: AgentState) -> str:
    """
    意图维度键（多意图时排序拼接，保证 put/get 两侧一致）。

    例如 ["task","knowledge_base"] → "knowledge_base+task"。
    """
    intents = state.get("intents") or []
    return "+".join(sorted({str(i) for i in intents}))


def _cache_allowed(state: AgentState) -> bool:
    """
    本轮是否允许查答案缓存（§18.2 意图准入）。

    `cache_policy` 由入口节点每轮覆盖写入；老检查点可能没有该字段，
    此时按本轮意图现算一次，行为与新版一致。
    """
    try:
        from agent.intent_gate import CACHE_DENY, cache_policy_for

        policy = state.get("cache_policy")
        if policy is None:
            policy, _ = cache_policy_for(state.get("intents"))
        return policy != CACHE_DENY
    except Exception:
        # best-effort：策略读取异常时按「允许」处理，退回改动前行为
        return True


@node_trace("knowledge")
async def knowledge_node(
    state: AgentState, config: RunnableConfig | None = None
) -> dict:
    """
    知识库问答节点。

    :param state: 图状态
    :param config: 运行配置（configurable 携带 db 会话与 sse_queue）
    :return: 状态增量（rag_answer / context_docs / context_text 等）
    """
    queue = get_sse_queue(config)
    db = (config or {}).get("configurable", {}).get("db")

    conversation_id = state.get("conversation_id", "")
    username = state.get("username")
    model = state.get("model", "qwen-turbo")
    user_input = state["messages"][-1].content

    try:
        ks = KnowledgeService(db_session=db)

        # §42/§43：带图消息先做图片转文字，检索文本 = 用户文字 + 图片提取文字。
        # 提取结果写入 configurable 供任务分支复用（多意图串行时不重复调用模型）。
        cfg = (config or {}).get("configurable") or {}
        images = cfg.get("image_attachments") or []
        image_caption = cfg.get("image_caption") or ""
        if images and not image_caption:
            from agent.multimodal import describe_images
            from agent.streaming import put_status

            await put_status(queue, "正在理解图片…")
            image_caption = await describe_images(images, user_input, model)
            cfg["image_caption"] = image_caption
            metrics.incr("agent.knowledge.image_caption")
        retrieval_query = user_input
        if images:
            from agent.multimodal import build_retrieval_query

            retrieval_query = build_retrieval_query(user_input, image_caption)

        # 1. query 双向量（稠密 + 稀疏）
        #    §18.5：优先复用入口节点预计算、经 `configurable` 传下来的向量，
        #    避免同一请求重复调用 embedding API。缺失时（审批恢复路径重建了
        #    config、或未开启预取）本节点自行计算。
        #    注意：**不再把向量回写 state** —— 1024 维向量进检查点会被逐轮
        #    序列化落库（撑大存储 + 拖慢 checkpoint），且上一轮残留的向量还会
        #    污染下一轮的意图判定。
        cfg = (config or {}).get("configurable") or {}
        query_embedding = cfg.get("query_embedding")
        query_sparse = cfg.get("query_sparse")
        if images and retrieval_query != user_input:
            # 入口预计算的向量基于用户文字，带图时必须按检索文本重算
            query_embedding = query_sparse = None
        if query_embedding is None or query_sparse is None:
            query_embedding, query_sparse = await ks.compute_embedding_with_sparse(
                retrieval_query
            )

        # 2. 语义缓存检查（§18.2：先过意图准入，再查缓存）
        #    答案缓存命中会跳过检索与生成（不再落审计、不再溯源），
        #    因此必须先由本轮意图决定「能否使用」，而不是无条件查询。
        cached = None
        if _cache_allowed(state):
            cached = await ks.get_cached(
                user_input,
                username,
                query_embedding,
                intent=_intents_key(state),
                model=model,
                ttl_override=state.get("cache_ttl_seconds"),
            )
        else:
            metrics.incr("cache.skip.intent_deny")
            logger.info(
                "[Agent-知识库] 本轮意图禁用答案缓存（§18.2），跳过缓存查询"
            )
        if cached:
            logger.info(
                f"[Agent-知识库] 语义缓存命中: score={cached.score:.4f}"
            )
            answer = cached.answer
            # §34 P3：缓存条目里存了上次的引用，命中时一并推出，
            # 否则「同一个问题问第二次引用就消失」会被当成功能坏了。
            await put_sources(
                queue, list(getattr(cached, "sources", None) or []), branch="knowledge"
            )
            # 模拟流式输出缓存回答
            for i in range(0, len(answer), CACHE_CHUNK_SIZE):
                await put_content(queue, answer[i : i + CACHE_CHUNK_SIZE], branch="knowledge")
            await ks.save_answer(
                conversation_id,
                user_input,
                answer,
                sources=list(getattr(cached, "sources", None) or []) or None,
            )
            return {
                "rag_answer": answer,
                "cached_answer": answer,
                "context_docs": [],
                "context_text": "",
            }

        # 3. 混合检索 + 格式化上下文
        docs, context_text = await ks.retrieve(
            retrieval_query, username, query_embedding,
            sparse=query_sparse, k=RETRIEVE_TOP_K,
        )
        logger.info(
            f"[Agent-知识库] 检索完成: {len(docs)} 个文档"
        )

        # 3.5 引用来源（§34 P3）：检索完成即可确定，先于正文推送。
        #     生成失败或超时时引用仍然有效 ——「依据了哪几篇」本身是确定信息。
        sources = build_sources(docs)
        await put_sources(queue, sources, branch="knowledge")

        # 4. 获取压缩历史
        history = await ks.get_history(conversation_id)

        # 5. 组装 RAG Prompt 并流式生成。
        #    阶段 4 加固：rag/ 内部链路不改动（设计文档 §12 最小改动原则），
        #    在此对整段流式生成加整体超时兜底；超时时**保留已生成的部分回答**，
        #    避免 SSE 因模型挂死而永久沉默。
        rag = ks.rag
        chain = rag.build_rag_chain_public(model, context_text)
        # 系统提示词 `RAG_SYSTEM_PROMPT_WITH_CONTEXT` 里有 `{context}` 和
        # `{intents}` 两个占位符，**都必须显式填充** —— 少给 `intents` 会让
        # format_messages 抛 KeyError，被本函数外层 except 捕获后变成
        # `rag_answer=None` + error，前端看到的是「处理失败」而不是答案。
        # 多意图串行（§27）时这里是 ["knowledge_base","task"]，模型据此
        # 只输出知识内容、不越界声明「无法处理任务」（由任务分支负责）。
        # §42：生成时带上原图（模型要看细节），检索用的是提取文字
        inputs = {
            "input": user_input,
            "context": context_text,
            "history": history,
            "intents": format_intents_for_prompt(state.get("intents")),
            "image_note": IMAGE_PROMPT_NOTE if images else "",
        }

        buffer: list = []

        async def _consume_stream() -> None:
            if images:
                from langchain_core.messages import HumanMessage

                from agent.multimodal import build_user_content

                # 关键：内容块列表**不能**经过 ChatPromptTemplate 的字符串占位符
                # （`("human", "{input}")` 会把它 str() 成 Python repr 文本，模型
                # 收到的是夹着整段 Base64 的字符串，看不到 image_url 块）。
                # 因此先用模板格式化出消息列表，再把占位的那条用户消息替换掉。
                prompt_messages = (await chain.first.ainvoke(inputs)).to_messages()
                prompt_messages[-1] = HumanMessage(
                    content=build_user_content(user_input, images)
                )
                stream = chain.last.astream(prompt_messages)
            else:
                stream = chain.astream(inputs)
            async for chunk in stream:
                # §21.2：思考过程走独立事件（前端分区域渲染），不混进正文
                reasoning = extract_reasoning(chunk)
                if reasoning:
                    await put_thinking(queue, reasoning)
                    metrics.incr("agent.reasoning.deltas")
                content = extract_text(chunk)
                if content:
                    buffer.append(content)
                    await put_content(queue, content, branch="knowledge")

        from agent.observability import call_with_timeout, get_trace_id

        # 阶段 5 加固：这里的 except 必须**同时覆盖超时与连接异常**。
        # 此前只捕获 asyncio.TimeoutError，导致 LLM 连接失败（APIConnectionError /
        # httpx2.ConnectError，如网络中断、代理 TLS 握手失败、5xx 重试耗尽）会直接
        # 落到最外层 except，把 buffer 里已流式推送给用户的片段**全部丢弃**并返回
        # rag_answer=None——注释宣称的「保留已生成的部分回答」在连接失败路径上是失效的。
        # 现在两条路径统一按「保留已生成内容」处理。
        #
        # 关键约定：**有部分产出时不得写入 error 字段**。finalize_node 见到 error 会
        # 覆盖 final_response（→「处理失败：…」），把用户已完整收到的回答变成错误文案；
        # 且并行回滚路径下 finalize 会因 `not rag` 触发知识分支重执行、再打一次已失败的 LLM。
        # 因此 error 仅在「零产出」时写入，语义严格保持为「无可用结果」。
        stream_error: Optional[Exception] = None
        try:
            await call_with_timeout(
                _consume_stream(),
                settings.agent_llm_timeout_seconds,
                "knowledge_llm",
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"[Agent-知识库] LLM 流式生成超时"
                f"（>{settings.agent_llm_timeout_seconds}s），使用已生成的部分回答 "
                f"trace_id={get_trace_id()}"
            )
        except Exception as e:
            stream_error = e
            logger.warning(
                f"[Agent-知识库] LLM 流式生成中断（保留已生成的部分回答）: "
                f"{type(e).__name__}: {e} trace_id={get_trace_id()}"
            )
            metrics.incr("agent.knowledge.stream_error")
        full_response = "".join(buffer)

        # 6. 回答落库 + 写语义缓存（best-effort）
        #    仅在确有产出时落库/写缓存：避免把空串写进会话历史与语义缓存。
        if full_response:
            await ks.save_answer(
                conversation_id, user_input, full_response,
                sources=sources,
                attachment_ids=list(cfg.get("attachment_ids") or []),
            )
            # §18.2：写入同样受意图准入约束——被 DENY 的意图不产出缓存条目，
            # 避免往集合里塞入永远命不中的脏数据。
            if query_embedding and _cache_allowed(state):
                await ks.put_cache(
                    user_input,
                    query_embedding,
                    full_response,
                    docs,
                    username,
                    intent=_intents_key(state),
                    model=model,
                    ttl_class=state.get("cache_ttl_seconds"),
                    sources=sources,
                )
        elif stream_error is not None:
            # 零产出（如建连即失败）：无可用结果，如实上报，由 merge 转可读提示
            return {
                "rag_answer": None,
                "context_docs": docs,
                "context_text": context_text,
                "error": f"知识库生成失败：{type(stream_error).__name__}",
            }

        return {
            "rag_answer": full_response,
            "context_docs": docs,
            "context_text": context_text,
        }
    except Exception as e:
        logger.exception(f"[Agent-知识库] 节点执行失败: {e}")
        return {"rag_answer": None, "error": str(e)}
