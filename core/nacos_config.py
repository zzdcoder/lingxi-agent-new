"""
配置中心（Nacos）接入 —— 设计文档 §39

职责单一：取 YAML → 校验 → 覆盖白名单字段 → 注册监听。

四条不可偏离的约定（§39.2）：
1. Nacos 自身连接参数只能来自环境变量，永不下发、永不写进配置中心；
2. 只有**白名单**字段可被覆盖，且白名单由「读取时机」决定（读取点必须在函数体内）；
3. 覆盖动作只写 `settings` 实例属性，不改 `Settings` 类定义与默认值 ——
   关掉 Nacos 即回到改造前；
4. Nacos 不可用一律回落 `.env` + 默认值，**绝不阻断启动**。

为什么选 v1（HTTP 长轮询）而不是 v2（gRPC）：
v2 客户端与 event loop 绑定，只能在 lifespan 里初始化，而 lifespan 晚于所有
import 期读取 `settings` 的模块级单例；v1 是同步 API，可在 settings 实例化之后、
任何初始化之前插入一次 bootstrap。回调由 SDK 的独立线程执行，与 asyncio 解耦。
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from core.config import settings

logger = logging.getLogger(__name__)

# ============================================================
# 热更白名单：每个字段都已核验「所有读取点都在函数体内」（§39.4 R2）
# ============================================================
# 准入规则：① 非敏感 ② 全部读取点在运行时函数体中。读取点被判为「冻结」即
# **禁止**纳入本清单，否则改了也不生效，只会制造「看起来热更了」的假象。
#
# 九个治理域（共 60+ 字段），准入依据见各条注释。凡是「每次请求现取」的读取点
# （节点函数体、每次新建的 DbToolExecutor / ChatOpenAI、每次触发即读的熔断判定）
# 都是真正可热更；凡是被进程级单例/启动期初始化固化的一律排除。
#
# ⛔ 已排除（读取点冻结，改动需重启）——列入此表，避免后人误加：
#   缓存阈值与容量   cache_answer/similarity/retrieve_threshold、cache_ttl_seconds、
#                    cache_max_entries、cache_retrieve_ttl/max_entries/max_doc_chars/max_docs、
#                    cache_retrieve_enabled → rag/semantic_cache.py、rag/retrieval_cache.py
#                    的 init_*() 于 lifespan 注入实例属性
#   意图 LLM 参数    intent_llm_timeout_seconds / intent_llm_max_tokens /
#                    intent_llm_disable_thinking / intent_escalation_model →
#                    agent/intent_router.py::_build_intent_llm() 仅在 IntentRouter.__init__
#                    读取一次，而 IntentRouter 按 model 做进程级单例缓存（get_router）
#   意图启动项       intent_proto_warmup_enabled → app/main.py 启动期预热原型向量
#   无读取点         intent_slash_shortcut → 全仓无读取点（历史遗留，改动无意义）
#   探测调度         agent_probe_enabled / agent_probe_interval_seconds →
#                    app/main.py 启动期注册 APScheduler IntervalTrigger，运行期改不改调度
#   熔断落库参数     agent_circuit_failure_threshold / agent_circuit_window_seconds /
#                    agent_circuit_half_open_max_trials → 仅 agent/tools/registrar.py
#                    注册时写入 DB 行；运行期判定读的是 DB 行而非 settings
#   连接/密钥        db_* / redis_password / redis_sentinel_password / jwt_* / cos_* /
#                    api_key / feishu_* / langfuse_*_key / nacos_* → 敏感或导入期冻结
#   其它冻结项       document_summary_max_chars → api/routes/knowledge.py 模块级常量；
#                    agent_task_prompt_capability_clause → prompt/prompt_storage.py 导入期拼接；
#                    langfuse_* → app/main.py 导入期 init_langfuse；db_pool_* → 导入期进 engine
HOT_RELOADABLE_FIELDS: frozenset[str] = frozenset({
    # ---- 超时体系（各节点/路由/恢复服务函数体内按次读取）----
    "agent_llm_timeout_seconds",          # core/llm.py::get_chat_model 及各 node 每次调用
    "agent_tool_timeout_seconds",         # agent/tools/manager.py 包装每次工具调用
    "agent_task_timeout_seconds",         # agent/nodes/task_node.py 任务循环
    "agent_request_timeout_seconds",      # api/routes/agent.py 每次 chat 请求
    "agent_resume_timeout_seconds",       # approval / clarify service 每次恢复
    "agent_task_approval_timeout_seconds",# task_node 审批模式单次 invoke 墙钟上限

    # ---- SSE 背压（每请求建队列 / 每次投递时读取）----
    "agent_sse_queue_maxsize",
    "agent_sse_put_timeout_seconds",

    # ---- 思考过程与任务流式（task_node 每次执行读取）----
    "agent_reasoning_enabled",
    "agent_reasoning_max_chars",
    "agent_task_streaming_enabled",
    "agent_task_tool_events_enabled",

    # ---- 工具熔断（circuit_breaker.py 每次判定 / 后台 flush 循环读取）----
    "agent_circuit_enabled",
    "agent_circuit_min_calls",
    "agent_circuit_failure_ratio",
    "agent_circuit_cooldown_seconds",
    "agent_circuit_flush_interval_seconds",   # 后台 flush 循环每轮 sleep 时读取
    "agent_circuit_count_non_system_failure",
    "agent_circuit_clear_last_error_on_success",

    # ---- 熔断恢复探测（probe.py 每轮扫描运行时读取；调度参数不在本清单）----
    "agent_probe_timeout_seconds",
    "agent_probe_exclude_tools",

    # ---- 意图快速通道（graph_builder 入口节点 / intent_gate 判定函数读取）----
    "intent_gate_enabled",
    "intent_slash_enabled",
    "intent_trivial_keywords",
    "intent_list_patterns_enabled",
    "intent_embed_threshold",
    "intent_llm_cache_confidence",

    # ---- 检索侧父子分段 / gold chunk（hybrid_retriever 等每次检索读取）----
    "parent_child_enabled",
    "parent_expand_max_chars",
    "segment_store_enabled",
    "gold_chunk_boost_enabled",
    "gold_chunk_max_promote",

    # ---- 缓存治理（每请求判定函数读取；初始化注入的阈值/容量已排除）----
    "cache_entity_check_enabled",
    "cache_intent_policy_enabled",
    "cache_ttl_short_seconds",
    "cache_ttl_knowledge_seconds",
    "cache_embed_prefetch_enabled",

    # ---- 多意图串行化 × 上游上下文注入（graph_builder 路由 / task_node 读取）----
    "agent_multi_intent_serial",
    "agent_task_kb_context_inject",
    "agent_task_kb_context_max_chars",
    "agent_task_history_inject",
    "agent_task_history_recent_num",
    "agent_task_thread_isolate",
    "agent_push_final_response",

    # ---- 任务迭代预算与循环防护（task_node 每次 invoke 读取）----
    "agent_model_call_limit_enabled",
    "agent_model_call_thread_limit",
    "agent_model_call_run_limit",
    "agent_repeat_call_guard_enabled",
    "agent_repeat_call_max",

    # ---- 删除策略（DbToolExecutor 每次请求实例化后读取）----
    "agent_delete_mode",
    "agent_delete_flag_column",
    "agent_delete_flag_true_value",

    # ---- 数据库工具（DbToolExecutor 每请求实例化；任务节点每次判定）----
    "agent_db_allowed_tables",
    "agent_query_max_rows",
    "agent_insert_requires_approval",
    "agent_db_table_name_fuzzy",

    # ---- 文档摘要模型（api/routes/knowledge.py 每次请求读取；仅模型名，非密钥）----
    "document_summary_model",

    # ---- 分块参数（上传/入库时由切分函数读取，仅影响新文档）----
    "parent_chunk_size",
    "parent_chunk_overlap",
    "parent_full_max_chars",
    "child_chunk_size",
    "child_chunk_overlap",
    "file_default_separators",

    # ---- 多模态图片输入（上传、对话入口与各分支按请求读取）----
    "image_enabled",
    "image_allowed_types",
    "image_max_size_mb",
    "image_max_count",
    "image_normalize_max_side",
    "image_jpeg_quality",
    "image_fetch_timeout_seconds",
    "image_caption_enabled",
    "image_caption_model",
    "image_caption_max_chars",
    "image_caption_timeout_seconds",
    "image_task_sync_write_confirm",

    # ---- 限流与成本预算（core/rate_limit.py 每次请求按次读取；阈值调整即时生效，
    #      可作限流的秒级回滚手段。Redis 连接参数仍在 BOOTSTRAP_ONLY_FIELDS）----
    "rate_limit_enabled",
    "rate_limit_dry_run",
    "rate_limit_fail_open",
    "rate_limit_redis_timeout_ms",
    "rate_limit_api_chat_enabled",
    "rate_limit_api_chat_rate",
    "rate_limit_api_chat_burst",
    "rate_limit_api_chat_concurrent",
    "rate_limit_api_chat_global_rate",
    "rate_limit_api_chat_global_burst",
    "rate_limit_global_concurrent",
    "rate_limit_file_process_enabled",
    "rate_limit_file_process_rate",
    "rate_limit_file_process_burst",
    "rate_limit_auth_login_enabled",
    "rate_limit_auth_login_rate",
    "rate_limit_auth_login_burst",
    "rate_limit_default_tier",
    "rate_limit_daily_token_free",
    "rate_limit_daily_token_pro",
    "rate_limit_budget_mode",
    "rate_limit_downgrade_model",
})

# 仅启动期生效（bootstrap 覆盖一次；运行时热更**不**再改）：连接类字段读取点在
# 启动初始化，改了必须重启。目前只纳入 Redis —— 其初始化在 lifespan（晚于
# bootstrap）故下发生效；DB 引擎在 core.database 导入期即构建、URL 读的是
# os.getenv，Nacos 覆盖无法生效，故**不**纳入（避免「看似热更实则没变」的假象）。
#
# ⚠️ 密钥零落配置中心：redis_password / redis_sentinel_password **不在此处**，
# 只能来自环境变量。Nacos 只承载非密钥的连接拓扑参数（主机/端口/库号/超时）。
BOOTSTRAP_ONLY_FIELDS: frozenset[str] = frozenset({
    "redis_enabled",
    "redis_mode",
    "redis_host",
    "redis_port",
    "redis_database",
    "redis_commands_timeout_ms",
    "redis_command_timeout_ms",
    "redis_shutdown_timeout_ms",
    "redis_sentinel_master",
    "redis_sentinel_nodes",
    "redis_max_connections",
})

BOOTSTRAP_FIELDS: frozenset[str] = HOT_RELOADABLE_FIELDS | BOOTSTRAP_ONLY_FIELDS


class NacosOverrides(BaseModel):
    """
    白名单字段的类型校验模型 —— 必须与 `BOOTSTRAP_FIELDS` 一一对应。

    禁止裸 `setattr`：`Settings` 未开 `validate_assignment`，直接赋值会把字符串
    塞进 int 字段且永不报错。校验失败时**整体放弃本次覆盖、保留旧值**，
    绝不出现「一半生效一半没生效」的中间态。

    ⚠️ 声明范围铁律：
    - 少声明一个白名单字段 → 该键一旦下发就触发 `extra="forbid"`，**整份配置被放弃**；
    - 多声明一个非白名单字段（如 `redis_password`）→ 运行时会被 `allowed` 过滤掉，
      但声明本身即暗示「可下发」，与「密钥零落配置中心」冲突，故禁止。
    """

    model_config = ConfigDict(extra="forbid")

    # ---- 超时体系 ----
    agent_llm_timeout_seconds: Optional[int] = None
    agent_tool_timeout_seconds: Optional[int] = None
    agent_task_timeout_seconds: Optional[int] = None
    agent_request_timeout_seconds: Optional[int] = None
    agent_resume_timeout_seconds: Optional[int] = None
    agent_task_approval_timeout_seconds: Optional[int] = None

    # ---- SSE 背压 ----
    agent_sse_queue_maxsize: Optional[int] = None
    agent_sse_put_timeout_seconds: Optional[float] = None

    # ---- 思考过程与任务流式 ----
    agent_reasoning_enabled: Optional[bool] = None
    agent_reasoning_max_chars: Optional[int] = None
    agent_task_streaming_enabled: Optional[bool] = None
    agent_task_tool_events_enabled: Optional[bool] = None

    # ---- 工具熔断 ----
    agent_circuit_enabled: Optional[bool] = None
    agent_circuit_min_calls: Optional[int] = None
    agent_circuit_failure_ratio: Optional[float] = None
    agent_circuit_cooldown_seconds: Optional[int] = None
    agent_circuit_flush_interval_seconds: Optional[float] = None
    agent_circuit_count_non_system_failure: Optional[bool] = None
    agent_circuit_clear_last_error_on_success: Optional[bool] = None

    # ---- 熔断恢复探测（调度开关不在白名单，见文首冻结点注释）----
    agent_probe_timeout_seconds: Optional[float] = None
    agent_probe_exclude_tools: Optional[str] = None

    # ---- 意图快速通道 ----
    intent_gate_enabled: Optional[bool] = None
    intent_slash_enabled: Optional[bool] = None
    intent_trivial_keywords: Optional[str] = None
    intent_list_patterns_enabled: Optional[bool] = None
    intent_embed_threshold: Optional[float] = None
    intent_llm_cache_confidence: Optional[float] = None

    # ---- 检索侧父子分段 / gold chunk ----
    parent_child_enabled: Optional[bool] = None
    parent_expand_max_chars: Optional[int] = None
    segment_store_enabled: Optional[bool] = None
    gold_chunk_boost_enabled: Optional[bool] = None
    gold_chunk_max_promote: Optional[int] = None

    # ---- 缓存治理（初始化注入的阈值/容量已排除）----
    cache_entity_check_enabled: Optional[bool] = None
    cache_intent_policy_enabled: Optional[bool] = None
    cache_ttl_short_seconds: Optional[int] = None
    cache_ttl_knowledge_seconds: Optional[int] = None
    cache_embed_prefetch_enabled: Optional[bool] = None

    # ---- 多意图串行化 × 上游上下文注入 ----
    agent_multi_intent_serial: Optional[bool] = None
    agent_task_kb_context_inject: Optional[bool] = None
    agent_task_kb_context_max_chars: Optional[int] = None
    agent_task_history_inject: Optional[bool] = None
    agent_task_history_recent_num: Optional[int] = None
    agent_task_thread_isolate: Optional[bool] = None
    agent_push_final_response: Optional[bool] = None

    # ---- 任务迭代预算与循环防护 ----
    agent_model_call_limit_enabled: Optional[bool] = None
    agent_model_call_thread_limit: Optional[int] = None
    agent_model_call_run_limit: Optional[int] = None
    agent_repeat_call_guard_enabled: Optional[bool] = None
    agent_repeat_call_max: Optional[int] = None

    # ---- 删除策略 ----
    agent_delete_mode: Optional[str] = None
    agent_delete_flag_column: Optional[str] = None
    agent_delete_flag_true_value: Optional[int] = None

    # ---- 数据库工具 ----
    agent_db_allowed_tables: Optional[str] = None
    agent_query_max_rows: Optional[int] = None
    agent_insert_requires_approval: Optional[bool] = None
    agent_db_table_name_fuzzy: Optional[bool] = None

    # ---- 文档摘要模型（仅模型名，非密钥）----
    document_summary_model: Optional[str] = None

    # ---- 分块参数（仅影响新入库文档）----
    parent_chunk_size: Optional[int] = None
    parent_chunk_overlap: Optional[int] = None
    parent_full_max_chars: Optional[int] = None
    child_chunk_size: Optional[int] = None
    child_chunk_overlap: Optional[int] = None
    file_default_separators: Optional[str] = None

    # ---- 多模态图片输入 ----
    image_enabled: Optional[bool] = None
    image_allowed_types: Optional[str] = None
    image_max_size_mb: Optional[int] = None
    image_max_count: Optional[int] = None
    image_normalize_max_side: Optional[int] = None
    image_jpeg_quality: Optional[int] = None
    image_fetch_timeout_seconds: Optional[int] = None
    image_caption_enabled: Optional[bool] = None
    image_caption_model: Optional[str] = None
    image_caption_max_chars: Optional[int] = None
    image_caption_timeout_seconds: Optional[int] = None
    image_task_sync_write_confirm: Optional[bool] = None

    # ---- 限流与成本预算（阈值均为非敏感参数）----
    rate_limit_enabled: Optional[bool] = None
    rate_limit_dry_run: Optional[bool] = None
    rate_limit_fail_open: Optional[bool] = None
    rate_limit_redis_timeout_ms: Optional[int] = None
    rate_limit_api_chat_enabled: Optional[bool] = None
    rate_limit_api_chat_rate: Optional[float] = None
    rate_limit_api_chat_burst: Optional[int] = None
    rate_limit_api_chat_concurrent: Optional[int] = None
    rate_limit_api_chat_global_rate: Optional[float] = None
    rate_limit_api_chat_global_burst: Optional[int] = None
    rate_limit_global_concurrent: Optional[int] = None
    rate_limit_file_process_enabled: Optional[bool] = None
    rate_limit_file_process_rate: Optional[float] = None
    rate_limit_file_process_burst: Optional[int] = None
    rate_limit_auth_login_enabled: Optional[bool] = None
    rate_limit_auth_login_rate: Optional[float] = None
    rate_limit_auth_login_burst: Optional[int] = None
    rate_limit_default_tier: Optional[str] = None
    rate_limit_daily_token_free: Optional[int] = None
    rate_limit_daily_token_pro: Optional[int] = None
    rate_limit_budget_mode: Optional[str] = None
    rate_limit_downgrade_model: Optional[str] = None

    # ---- Redis 连接拓扑（仅 bootstrap 生效；⚠️ 口令永不下发，见 BOOTSTRAP_ONLY_FIELDS）----
    redis_enabled: Optional[bool] = None
    redis_mode: Optional[str] = None
    redis_host: Optional[str] = None
    redis_port: Optional[int] = None
    redis_database: Optional[int] = None
    redis_commands_timeout_ms: Optional[int] = None
    redis_command_timeout_ms: Optional[int] = None
    redis_shutdown_timeout_ms: Optional[int] = None
    redis_sentinel_master: Optional[str] = None
    redis_sentinel_nodes: Optional[str] = None
    redis_max_connections: Optional[int] = None


# 防漂移：白名单与校验模型必须一一对应。漏声明会让「整份配置被放弃」且只在
# 运行期才暴露，故导入时自检一次（只告警不断言，避免把配置漂移升级为启动故障）。
_UNDECLARED_OVERRIDES = BOOTSTRAP_FIELDS - frozenset(NacosOverrides.model_fields)
if _UNDECLARED_OVERRIDES:
    logger.warning(
        "[配置中心] NacosOverrides 未声明以下白名单字段（下发即整份放弃，请补齐模型）: %s",
        ", ".join(sorted(_UNDECLARED_OVERRIDES)),
    )


# ============================================================
# 进程内状态（只读快照给 /health?detailed）
# ============================================================
_client: Any = None
_apply_lock = threading.Lock()
_watcher_started = False
_connected = False
_source = "local"                       # local | nacos
_config_md5: Optional[str] = None
_applied_at: Optional[str] = None
_applied_keys: List[str] = []
_last_content: Optional[str] = None


def _md5(content: str) -> str:
    return hashlib.md5(content.encode("utf-8")).hexdigest()


def _build_client() -> Any:
    """构造 v1 客户端，并把快照/故障转移目录按 pid 隔离（8 进程同 cwd 不打架）。"""
    from nacos import NacosClient

    base_dir = os.path.join(settings.nacos_snapshot_dir, str(os.getpid()))
    client = NacosClient(
        server_addresses=settings.nacos_server_addresses,
        namespace=settings.nacos_namespace or None,
        username=settings.nacos_username or None,
        password=settings.nacos_password or None,
        logDir=os.path.join(base_dir, "logs"),
    )
    # v1 客户端默认写 ${cwd}/nacos-data/{snapshot,data}；8 个 worker 会并发写同一份，
    # 宕机时可能读到坏文件。这里改成每 pid 独立目录。
    client.snapshot_base = os.path.join(base_dir, "snapshot")
    client.failover_base = os.path.join(base_dir, "data")
    return client


def _apply_content(content: str, reason: str, allowed: frozenset[str]) -> bool:
    """
    解析 + 校验 + 覆盖白名单字段。

    :param allowed: 本次允许覆盖的字段集合。bootstrap 传 BOOTSTRAP_FIELDS（含仅启动期
        生效的连接字段），watcher/兜底传 HOT_RELOADABLE_FIELDS —— 运行时热更连接字段
        会导致连接池与新参数不一致，必须等到重启。
    :return: 是否成功应用（False 表示内容非法，旧值保持不变）
    """
    global _config_md5, _applied_at, _applied_keys, _last_content

    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        logger.warning("[配置中心] YAML 解析失败，保留旧值（原因=%s）: %s", reason, str(exc)[:160])
        return False

    if data is None:
        data = {}
    if not isinstance(data, dict):
        logger.warning("[配置中心] 配置根节点必须是映射（原因=%s，实际=%s）", reason, type(data).__name__)
        return False

    unknown = sorted(str(k) for k in data if k not in allowed)
    if unknown:
        # 只打键名，绝不打印值（§39.6 坑 3）。
        logger.warning("[配置中心] 忽略本次不允许覆盖的键（原因=%s）: %s", reason, ", ".join(unknown))

    payload = {
        k: v
        for k, v in data.items()
        if k in allowed and v is not None
    }

    try:
        overrides = NacosOverrides(**payload)
    except ValidationError as exc:
        logger.warning(
            "[配置中心] 配置校验失败，整体放弃本次覆盖并保留旧值（原因=%s）: %s",
            reason,
            "; ".join(f"{e['loc'][0]}:{e['type']}" for e in exc.errors() if e.get("loc")),
        )
        return False

    applied = overrides.model_dump(exclude_unset=True)
    for key, value in applied.items():
        setattr(settings, key, value)

    _last_content = content
    _config_md5 = _md5(content)
    _applied_at = datetime.now().isoformat(timespec="seconds")
    _applied_keys = sorted(applied.keys())
    logger.info(
        "[配置中心] 覆盖生效 pid=%s 原因=%s 键数=%s md5=%s",
        os.getpid(), reason, len(applied), _config_md5,
    )
    return True


def _on_config_change(payload: Any) -> None:
    """v1 watcher 回调（SDK 独立线程池执行，参数是 dict，含 content / raw_content）。"""
    if isinstance(payload, dict):
        content = payload.get("content") or payload.get("raw_content")
    else:  # 兼容个别版本直接回传字符串
        content = payload if isinstance(payload, str) else None

    if not content:
        logger.warning("[配置中心] 收到空配置推送，忽略")
        return

    with _apply_lock:
        _apply_content(content, reason="watcher", allowed=HOT_RELOADABLE_FIELDS)


def bootstrap() -> bool:
    """
    启动期同步拉取一次配置并覆盖（必须在 init_langfuse 等初始化之前调用）。

    :return: 是否应用了 Nacos 配置；开关关闭 / 不可达 / 配置不存在均返回 False。
    """
    global _client, _connected, _source

    if not settings.nacos_enabled:
        _source = "local"
        return False

    try:
        client = _build_client()
        content = client.get_config(
            settings.nacos_data_id,
            settings.nacos_group,
            timeout=settings.nacos_timeout_seconds,
        )
    except Exception as exc:  # 连接失败 / 认证失败 / 超时：一律回落 .env
        _connected = False
        _source = "local"
        logger.warning(
            "[配置中心] Nacos 不可用，回落 .env（%s）: %s",
            settings.nacos_server_addresses, str(exc)[:200],
        )
        return False

    _client = client
    _connected = True

    if not content:
        _source = "local"
        logger.info(
            "[配置中心] 未找到配置 %s/%s，沿用 .env（可正常启动）",
            settings.nacos_group, settings.nacos_data_id,
        )
        return False

    with _apply_lock:
        applied = _apply_content(content, reason="bootstrap", allowed=BOOTSTRAP_FIELDS)
    _source = "nacos" if applied else "local"
    if applied:
        logger.info(
            "[配置中心] bootstrap 完成 来源=nacos 键=%s",
            ",".join(_applied_keys) or "(空)",
        )
    return applied


def start_watcher() -> bool:
    """注册 v1 长轮询监听（回调在 SDK 独立线程执行）。已启动或未连接时直接返回。"""
    global _watcher_started

    if not settings.nacos_enabled or _client is None:
        return False
    if _watcher_started:
        return True

    try:
        _client.add_config_watcher(
            settings.nacos_data_id,
            settings.nacos_group,
            _on_config_change,
            # 已有内容时透传，避免 SDK 在注册时再同步拉一次、阻塞启动。
            content=_last_content,
        )
    except Exception as exc:
        logger.warning("[配置中心] 注册配置监听失败（回落兜底轮询）: %s", str(exc)[:200])
        return False

    _watcher_started = True
    logger.info("[配置中心] 配置监听已启动 pid=%s", os.getpid())
    return True


def recheck() -> bool:
    """
    兜底对账：v1 watcher 在服务端重启后不保证自愈，定期拉一次比对 md5。

    :return: 是否发生了覆盖
    """
    global _connected

    if not settings.nacos_enabled or _client is None:
        return False

    try:
        content = _client.get_config(
            settings.nacos_data_id,
            settings.nacos_group,
            timeout=settings.nacos_timeout_seconds,
        )
    except Exception as exc:
        _connected = False
        logger.warning("[配置中心] 兜底对账失败（沿用当前配置）: %s", str(exc)[:200])
        return False

    _connected = True
    if not content or _md5(content) == _config_md5:
        return False

    with _apply_lock:
        return _apply_content(content, reason="fallback", allowed=HOT_RELOADABLE_FIELDS)


def snapshot() -> Dict[str, Any]:
    """健康巡检只读快照（不触发任何网络请求、不返回任何配置值）。"""
    return {
        "enabled": settings.nacos_enabled,
        "connected": _connected,
        "source": _source,
        "group": settings.nacos_group,
        "data_id": settings.nacos_data_id,
        "applied_keys": list(_applied_keys),
        "config_md5": _config_md5,
        "applied_at": _applied_at,
        "watcher_started": _watcher_started,
    }


def shutdown() -> None:
    """注销监听并释放客户端引用（进程退出时调用；异常不阻塞退出）。"""
    global _client, _watcher_started, _connected

    client = _client
    if client is None:
        return

    if _watcher_started:
        try:
            client.remove_config_watcher(
                settings.nacos_data_id,
                settings.nacos_group,
                _on_config_change,
                remove_all=True,
            )
        except Exception as exc:
            logger.warning("[配置中心] 注销配置监听异常: %s", str(exc)[:200])

    _watcher_started = False
    _connected = False
    _client = None
