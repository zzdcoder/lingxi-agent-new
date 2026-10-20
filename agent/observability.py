"""
统一观测模块（设计文档 §15「观测与加固」，阶段 4）

企业级 Agent 服务要求**全链路可追踪、可度量、可诊断**。本模块提供四件能力：

1. **trace_id 贯穿**：基于 `contextvars` 在一次请求（含后台恢复任务）生命期内
   贯穿 API 层 → 图节点 → 工具 → 审计落库，并自动注入每条日志
   （`%(trace_id)s`），无需各模块手工传参；
2. **Langfuse 链路追踪**（§31，唯一追踪后端）：`init_langfuse` 统一建客户端，
   `request_span` 开根 span，`langfuse_handler` 供 LangChain/LangGraph 挂回调。
   相对已下线的 LangSmith 方案，核心收益是：
   ① 自托管（trace 含业务数据，不出域）；② 导出期脱敏；③ **审批中断与恢复轮可落在同一条
   trace**；④ 缓存命中与关键不变量可按 trace 归因；
3. **业务维度元数据**：`run_metadata` 产出业务键 + Langfuse 专用键
   （`langfuse_session_id` / `langfuse_user_id` / `langfuse_tags`），
   使链路可按会话、用户、意图检索；与观测平台实现无关；
4. **进程内指标（Metrics）**：轻量级计数器 / 耗时观测器，覆盖请求量、
   意图分布、节点耗时、工具调用、SSE 丢帧等关键信号，暴露给
   `GET /api/agent/metrics`（Prometheus 接入前的内建观测面）；
5. **节点/阶段追踪装饰器**：`node_trace` 包裹图节点，`stage` 包裹任意阶段，
   自动记录耗时、成功/失败与异常详情，保证「零日志盲区」。

设计约束：
- **零强依赖**（不强制 import langfuse），缺失时自动降级；
- **失败静默**：观测自身异常绝不允许影响主业务链路（best-effort）；
- **低成本**：目标是「可观测」，不是「APM 全家桶」——计数在内存聚合，
  由 /api/agent/metrics 按需拉取，不引入常驻推送线程。

⚠️ **两条不变量（改动本模块时必须守住）**：
- `langfuse_enabled=False` 时全链路**零 Langfuse 行为**（不建客户端、不发请求、不落云端）；
- 任何 Langfuse 调用失败都降级为「本次不追踪」，**绝不上抛**。
"""
import asyncio
import functools
import logging
import os
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, Optional

logger = logging.getLogger("agent.observability")

# =============================================================================
# 1. trace_id 贯穿
# =============================================================================

_TRACE_ID_KEY = "trace_id"
_no_trace = "-"

_trace_id_var: ContextVar[str] = ContextVar(_TRACE_ID_KEY, default=_no_trace)


def new_trace_id() -> str:
    """生成短 trace_id（16 位 hex，兼顾可读性与碰撞概率）。"""
    return uuid.uuid4().hex[:16]


def get_trace_id() -> str:
    """
    获取当前上下文的 trace_id。

    取值优先级（§31）：① 已绑定的值 → ② 当前 OTel/Langfuse trace_id → ③ 占位符 `-`。
    之所以加第 ② 步：LangChain 回调自动产生的 span 也会落在 OTel 上下文里，
    此时即便没人显式绑定，也能拿到**与 Langfuse 一致**的 trace_id。
    """
    tid = _trace_id_var.get()
    if tid and tid != _no_trace:
        return tid
    return current_otel_trace_id() or _no_trace


def bind_trace_id(trace_id: Optional[str] = None) -> str:
    """
    在当前上下文绑定 trace_id。

    FastAPI 每个请求自成 Task 上下文，绑定后由其派生的协程/后台任务
    （`asyncio.create_task` 会复制当前 contextvars）自动继承。

    §31 起取值优先级（`trace_id` 为空时）：
      ① 当前 OTel/Langfuse trace_id —— 保证「本地日志 ⇄ Langfuse ⇄ 审计记录」**同 ID**；
      ② 自造 16 位 hex —— Langfuse 未启用时的原有行为（**向后兼容，未启用时逐字节不变**）。

    入口侧推荐**显式**传入 `new_langfuse_trace_id()`：这样在**开 span 之前**就能拿到
    trace_id 并回写 `X-Trace-Id` 响应头（响应头在构造 StreamingResponse 时就已确定，
    早于 `run_graph` 执行）。

    ⚠️ 历史行为注意：旧实现在**无参数**时**无条件**生成新 ID，调用方
    （`api/routes/agent.py` 的追问回答/取消两处）依赖「绑定新 trace_id 以串联独立请求」。
    新实现在无 OTel 上下文时同样回落到生成新 ID，故该语义**未被破坏**。

    :param trace_id: 指定 ID；为空则按上述优先级推导
    :return: 实际绑定的 trace_id（便于回写响应头 / 落库）
    """
    tid = trace_id or current_otel_trace_id() or new_trace_id()
    _trace_id_var.set(tid)
    return tid


def current_otel_trace_id() -> Optional[str]:
    """
    读取当前 OTel 上下文里的 trace_id（32 位 hex）。

    无有效 span 上下文（全 0）或 OTel 不可用时返回 None —— 调用方据此回落自造 ID。
    绝不抛异常：观测能力缺失不得影响业务。
    """
    try:
        from opentelemetry import trace as _otel_trace

        ctx = _otel_trace.get_current_span().get_span_context()
        if not getattr(ctx, "is_valid", False):
            return None
        tid = format(ctx.trace_id, "032x")
        # INVALID_TRACE_ID 是 32 个 0，需显式排除（is_valid 已覆盖，双保险）
        return tid if tid.strip("0") else None
    except Exception:
        return None


class TraceIdFilter(logging.Filter):
    """日志过滤器：把当前上下文 trace_id 注入 LogRecord。

    用法：handler.addFilter(TraceIdFilter())，格式串中使用 %(trace_id)s。
    所有经过 logging 的记录都会自动带上链路标识，无需调用方感知。
    """

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        if not hasattr(record, _TRACE_ID_KEY):
            record.trace_id = get_trace_id()  # type: ignore[attr-defined]
        return True


def install_trace_logging(level: int = logging.INFO) -> bool:
    """
    为根 logger 的所有 handler 安装 trace_id 过滤器，并改造格式串。

    幂等：重复调用不会重复注入，也不会破坏已有自定义格式。

    :return: 是否成功安装
    """
    try:
        root = logging.getLogger()
        installed = getattr(root, "_trace_installed", False)
        if installed:
            return True

        for handler in root.handlers:
            if not any(isinstance(f, TraceIdFilter) for f in handler.filters):
                handler.addFilter(TraceIdFilter())
            fmt = handler.formatter
            if fmt is not None and "%(trace_id)s" not in (fmt._fmt or ""):
                base = fmt._fmt or "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
                handler.setFormatter(
                    logging.Formatter(base.replace("- %(name)s", "- [trace=%(trace_id)s] %(name)s"))
                )
        setattr(root, "_trace_installed", True)
        logger.info(f"[观测] trace_id 日志注入已启用 (level={logging.getLevelName(level)})")
        return True
    except Exception as e:  # 观测自身异常不得影响启动
        logging.getLogger(__name__).warning(f"[观测] trace_id 日志注入失败（忽略）: {e}")
        return False


# =============================================================================
# 2. 业务维度元数据（trace 属性构建，与观测平台无关）
# =============================================================================
#
# §31 起 LangSmith 已整体移除（本节只保留与观测平台无关的元数据构建）。
# 本段只保留**与平台无关**的元数据构建能力：产出业务键 + Langfuse 专用键，
# 供 `graph.ainvoke(config={"metadata": ...})` 使用。
# 注意：`langsmith` 包本身仍会被安装 —— 它是 langchain-core 的传递依赖，
# 无法通过 requirements 移除；但**没有 LANGSMITH_TRACING 环境变量时，
# langchain-core 不会挂任何 tracer，不会产生任何上报**。


def run_metadata(
    *,
    conversation_id: Optional[str] = None,
    user_id: Optional[str] = None,
    username: Optional[str] = None,
    intent: Optional[str] = None,
    task_execution_id: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    构造 run metadata，使链路可按业务维度检索（业务键 + Langfuse 专用键）。

    用于 `graph.ainvoke(config={"metadata": ..., "tags": ...})`；
    trace_id 一并写入，实现「trace 平台 ↔ 本地日志 ↔ 审计记录」三方对照。

    §31：在自有业务键之外追加 Langfuse 专用键（`langfuse_session_id` 等），
    Langfuse 的 LangChain CallbackHandler 会读取这些键作为 trace 属性。
    **两个平台并存设计** —— 双跑对账期不需要维护两条代码路径。

    ⚠️ **刻意不产出 `langfuse_trace_name`**：`task_node._build_subgraph_config`
    会把本 dict 整体复制进内层子图（见其 docstring「保留 metadata 与 tags 是有意的」），
    若带上 trace_name，内层子图会试图改写 trace 名称（§8.2）。
    trace 名统一由根 span 决定。
    """
    metadata: Dict[str, Any] = {"trace_id": get_trace_id()}
    for key, value in (
        ("conversation_id", conversation_id),
        ("user_id", user_id),
        ("username", username),
        ("intent", intent),
        ("task_execution_id", task_execution_id),
    ):
        if value:
            metadata[key] = value

    # ---- Langfuse 专用键（LangChain 回调按这些键名识别 trace 属性）----
    # session_id 用 conversation_id：Langfuse 的 session 正是「多轮会话」的一等公民，
    # 这也是**审批中断跨请求恢复**后仍能聚合到同一会话的依据。
    if conversation_id:
        metadata["langfuse_session_id"] = str(conversation_id)
    # 用 username 而非 user_id：控制台按人检索时可读性更好（user_id 是数据库主键）
    if username:
        metadata["langfuse_user_id"] = str(username)
    if intent:
        metadata["langfuse_tags"] = [f"intent:{intent}"]

    if extra:
        metadata.update(extra)
    return metadata


def run_tags(intent: Optional[str] = None, approval_mode: bool = False) -> list:
    """
    构造图执行的粗粒度标签（写入 `config["tags"]`）。

    说明：这是 LangChain `RunnableConfig` 的通用字段，**与观测平台无关**。
    当前无 tracer 挂载时为惰性字段；保留它是为了调用方与 config 形状稳定。
    真正用于 Langfuse 过滤的标签在 `run_metadata()` 的 `langfuse_tags` 里。
    """
    tags = ["lingxi-agent"]
    if intent:
        tags.append(f"intent:{intent}")
    tags.append("approval" if approval_mode else "no-approval")
    return tags


# =============================================================================
# 3. 进程内指标
# =============================================================================

class MetricsRegistry:
    """
    轻量进程内指标注册表（线程安全）。

    - `incr`：单调计数（请求数、错误数、丢帧数…）；
    - `observe`：数值观测（耗时毫秒、返回条数…），输出 count/sum/min/max/avg。

    说明：单进程内存聚合，多 worker 部署时各进程独立统计，需由拉取方合并；
    正式接入 Prometheus 时只需在 `snapshot()` 之上做格式适配，调用点零改动。
    """

    _MAX_KEYS = 512  # 防御：避免高基数标签（如会话ID）撑爆内存

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Dict[str, float] = {}
        self._observers: Dict[str, Dict[str, float]] = {}
        self._started_at = time.time()

    def incr(self, key: str, value: float = 1.0) -> None:
        """计数累加（key 超过上限时记录观测告警并丢弃，防内存膨胀）。"""
        try:
            with self._lock:
                if key not in self._counters and len(self._counters) >= self._MAX_KEYS:
                    logger.warning(f"[观测] 指标 key 数量达上限，丢弃 {key}")
                    return
                self._counters[key] = self._counters.get(key, 0.0) + value
        except Exception:
            pass  # 观测失败静默

    def observe(self, key: str, value: float) -> None:
        """数值观测：累计 count / sum / min / max / avg。"""
        try:
            with self._lock:
                if key not in self._observers and len(self._observers) >= self._MAX_KEYS:
                    logger.warning(f"[观测] 观测 key 数量达上限，丢弃 {key}")
                    return
                stat = self._observers.setdefault(
                    key, {"count": 0.0, "sum": 0.0, "min": value, "max": value}
                )
                stat["count"] += 1
                stat["sum"] += value
                stat["min"] = min(stat["min"], value)
                stat["max"] = max(stat["max"], value)
        except Exception:
            pass

    def timing(self, key: str, value_ms: float) -> None:
        """耗时观测（毫秒），语义等价于 observe。"""
        self.observe(key, value_ms)

    def snapshot(self) -> Dict[str, Any]:
        """导出全量快照（sorted，便于 diff / 展示）。"""
        with self._lock:
            observers = {
                k: {
                    "count": int(v["count"]),
                    "sum": round(v["sum"], 2),
                    "min": round(v["min"], 2),
                    "max": round(v["max"], 2),
                    "avg": round(v["sum"] / v["count"], 2) if v["count"] else 0.0,
                }
                for k, v in sorted(self._observers.items())
            }
            return {
                "uptime_seconds": int(time.time() - self._started_at),
                "counters": {k: v for k, v in sorted(self._counters.items())},
                "observers": observers,
            }

    def reset(self) -> None:
        """清空指标（测试用）。"""
        with self._lock:
            self._counters.clear()
            self._observers.clear()
            self._started_at = time.time()


metrics = MetricsRegistry()

# 指标 key 命名规范：域.对象.语义，避免高基数（禁止把会话ID/用户ID 拼进 key）
K_REQUEST_TOTAL = "agent.request.total"
K_REQUEST_FAILED = "agent.request.failed"
K_REQUEST_TIMEOUT = "agent.request.timeout"
K_REQUEST_LATENCY = "agent.request.latency_ms"
K_INTENT_PREFIX = "agent.intent."
K_NODE_LATENCY = "agent.node.{}.latency_ms"
K_NODE_TOTAL = "agent.node.{}.total"
K_NODE_ERROR = "agent.node.{}.errors"
K_INTERRUPT = "agent.interrupt.{}"
K_APPROVAL_PREFIX = "agent.approval.{}"
K_CLARIFY_PREFIX = "agent.clarify.{}"
K_TOOL_PREFIX = "agent.tool.{}"
K_SSE_DROPPED = "agent.sse.frame_dropped"
K_PROBE_PREFIX = "agent.probe.{}"
# §21 流式输出与思考过程
K_THINKING_DELTA = "agent.reasoning.deltas"          # 思考过程帧数
K_THINKING_SUPPRESSED = "agent.reasoning.suppressed"  # 被思考块过滤器拦下的内容（泄漏防护生效次数）
K_TASK_STREAM_CHUNK = "agent.task.stream_chunks"      # 任务分支流式帧数
K_TASK_STREAM_DEDUP = "agent.task.stream_dedup"       # 重入去重拦下的帧数
K_TASK_STREAM_FALLBACK = "agent.task.stream_fallback"  # astream 失败回落 ainvoke 的次数
K_TASK_TOOL_EVENT = "agent.task.tool_events"          # 工具进度事件数
# §22 恢复载荷与中断类型对齐
K_TASK_RESUME_PAYLOAD_MISMATCH = "agent.task.resume.payload_mismatch"  # 载荷/中断不匹配被拦截次数
K_TASK_CLARIFY_ANSWER_NO_WRITE = "agent.task.clarify_answer_no_write"  # 有追问答案但最终未发起写调用（退化告警）
# §23 图内部二次中断（恢复后被模型原地重发写操作拖出的 HITL 中断）载荷不匹配
K_TASK_RESUME_SECONDARY_INTERRUPT = "agent.task.resume.secondary_interrupt"
# §23 任务 Agent 历史注入
K_TASK_HISTORY_INJECTED = "agent.task.history_injected"
K_TASK_HISTORY_LOAD_FAILED = "agent.task.history_load_failed"
# §24 陈旧 running 记录（上一轮已终结但状态未同步）拒收
K_TASK_STALE_RUNNING_REJECTED = "agent.task.stale_running_rejected"
K_TASK_STALE_RUNNING_CLOSED = "agent.task.stale_running_closed"


# =============================================================================
# 4. 节点 / 阶段追踪
# =============================================================================

def node_trace(node_name: str) -> Callable:
    """
    图节点追踪装饰器：记录调用量、耗时、异常并上报指标。

    用法：
        @node_trace("knowledge")
        async def knowledge_node(state, config=None): ...

    约定：LangGraph 节点签名为 `(state, config)`，装饰器据此透传参数；
    异常向上抛出（不吞异常，避免改变图的既有容错语义），仅做观测与计时。
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            metrics.incr(K_NODE_TOTAL.format(node_name))
            try:
                result = await func(*args, **kwargs)
                cost = (time.perf_counter() - start) * 1000
                metrics.timing(K_NODE_LATENCY.format(node_name), cost)
                logger.debug(
                    f"[观测] 节点 {node_name} 完成 耗时={cost:.0f}ms trace_id={get_trace_id()}"
                )
                return result
            except Exception as e:
                cost = (time.perf_counter() - start) * 1000
                metrics.incr(K_NODE_ERROR.format(node_name))
                metrics.timing(K_NODE_LATENCY.format(node_name), cost)
                logger.warning(
                    f"[观测] 节点 {node_name} 异常: {type(e).__name__}: {e} "
                    f"耗时={cost:.0f}ms trace_id={get_trace_id()}"
                )
                raise

        return wrapper

    return decorator


@contextmanager
def stage(name: str, **fields: Any) -> Iterator[Callable[..., None]]:
    """
    阶段观测上下文：记录任意代码段的耗时与结果标签。

    用法：
        with stage("merge_llm", intent="task") as done:
            ...
            done(ok=True, tokens=120)   # 可选：附加结构化字段
    """

    def _dump(extra: Dict[str, Any]) -> str:
        return " ".join(f"{k}={v}" for k, v in extra.items())

    start = time.perf_counter()
    base = f"stage={name} trace_id={get_trace_id()}"
    logger.debug(f"[观测] {base} 开始 {_dump(fields)}")
    try:
        yield lambda **extra: logger.debug(f"[观测] {base} 标记 {_dump(extra)}")
    except Exception as e:
        cost = (time.perf_counter() - start) * 1000
        metrics.incr(f"agent.stage.{name}.errors")
        metrics.timing(f"agent.stage.{name}.latency_ms", cost)
        logger.warning(f"[观测] {base} 失败: {type(e).__name__}: {e} 耗时={cost:.0f}ms")
        raise
    else:
        cost = (time.perf_counter() - start) * 1000
        metrics.timing(f"agent.stage.{name}.latency_ms", cost)
        logger.debug(f"[观测] {base} 结束 耗时={cost:.0f}ms")


async def call_with_timeout(coro, timeout: Optional[float], label: str):
    """
    统一的 awaitable 超时包装（带观测，超时转译为可读错误由调用方处理）。

    :param coro: 可等待对象
    :param timeout: 超时秒数；None / <=0 表示不设限（如审批等待期）
    :param label: 观测标签（写入metrics的 key 片段）
    :return: 协程结果
    :raises asyncio.TimeoutError: 超时时抛出，交由调用方转友好错误
    """
    if not timeout or timeout <= 0:
        return await coro
    start = time.perf_counter()
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except asyncio.TimeoutError:
        metrics.incr(f"agent.timeout.{label}")
        logger.warning(
            f"[观测] {label} 超时(>{timeout}s) trace_id={get_trace_id()}"
        )
        raise
    finally:
        metrics.timing(f"agent.stage.{label}.latency_ms", (time.perf_counter() - start) * 1000)


# =============================================================================
# 5. Langfuse 链路追踪（§31）
# =============================================================================
#
# 设计要点（与已下线的 LangSmith 方案的关键差异，改动前务必理解）：
#
# ① **Langfuse 必须显式传 callbacks**（旧方案靠全局 tracer，已不可用）
#    旧方案在 LANGSMITH_TRACING=true 时由 langchain-core 自动挂 LangChainTracer，
#    全仓没有一处显式传 callbacks。Langfuse 没有这种全局开关，回调要经
#    `config={"callbacks": [handler]}` 下发。**反而更可控**：内层子图是否追踪、
#    恢复轮是否续接，都由我们决定，不再依赖隐式行为。
#
# ② **trace_id 单一事实源**
#    `new_trace_id()` 产的是 16 位自造 hex，与 Langfuse/OTel 的 32 位 trace_id
#    毫无关联 → 日志里搜到的 ID 在 Langfuse 查不到。故改为：入口先
#    `new_langfuse_trace_id()` 拿 ID → `bind_trace_id(tid)` → 开 span 时用
#    `trace_context={"trace_id": tid}`。实现「日志 ⇄ Langfuse ⇄ 审计记录」同 ID。
#
# ③ **恢复轮续接（本方案最高价值项）**
#    审批/追问恢复在**另一个 HTTP 请求**里跑图，默认会生成新 trace，
#    「中断 → 人类等待 → 恢复 → 写工具执行」在观测上是断的 ——
#    而这段恰恰是 `docs/interrupt_resume_design.md` 全部事故的发生地。
#    `request_span(trace_id=<首轮 ID>)` 即可把恢复轮并回原 trace。
#
# ④ **不用 `tracing_enabled` 之外的阻断式校验**
#    Langfuse 挂了必须降级为「无 trace」，绝不能让观测成为主链路的单点。

_lf_client: Any = None
_lf_handler: Any = None
_lf_active: bool = False
_lf_auth_ok: Optional[bool] = None
_lf_base_url: str = ""
_lf_environment: str = ""
_lf_sample_rate: float = 1.0
_lf_mask_enabled: bool = False
_lf_capture_io: bool = True
_lf_lock = threading.Lock()


def _import_langfuse() -> Optional[Any]:
    """惰性导入 langfuse 模块；未安装 / 导入异常返回 None（绝不抛）。"""
    try:
        import langfuse  # noqa: F401

        return langfuse
    except Exception as e:
        logger.debug(f"[观测] langfuse 不可用（降级为无 Langfuse 追踪）: {e}")
        return None


def langfuse_available() -> bool:
    """langfuse SDK 是否已安装且可导入。"""
    return _import_langfuse() is not None


def langfuse_enabled() -> bool:
    """Langfuse 追踪当前是否**实际生效**（已初始化且未降级）。"""
    return _lf_active


def langfuse_client() -> Optional[Any]:
    """取 Langfuse 客户端单例；未启用返回 None。"""
    return _lf_client


def _set_sdk_env(name: str, value: str) -> None:
    """写入 SDK 环境变量（SDK 在构造客户端时读取，故必须在构造前设置）。"""
    try:
        os.environ[name] = value
    except Exception:
        pass


def init_langfuse(
    enabled: bool,
    base_url: str,
    *,
    environment: str = "dev",
    release: str = "",
    public_key: str = "",
    secret_key: str = "",
    sample_rate: float = 1.0,
    capture_io: bool = True,
    mask_enabled: bool = True,
    mask_max_chars: int = 8000,
    flush_at: Optional[int] = None,
    flush_interval: Optional[float] = None,
    timeout: float = 5.0,
    media_upload: bool = False,
    auth_check: bool = True,
) -> bool:
    """
    初始化 Langfuse 客户端与 LangChain 回调处理器（幂等，失败降级）。

    **凭据一律从参数传入（由 `core/config.py` 读环境变量），本函数不打印任何密钥。**

    :param enabled: 总开关（`settings.langfuse_enabled`）。False 时显式关闭 SDK 追踪
    :param base_url: 服务地址。**为空即拒绝启用** —— SDK 默认值是云端
        `https://cloud.langfuse.com`，留空会静默把含业务数据的 trace 发往第三方
    :param environment: 环境维度（dev/staging/prod）
    :param release: 发布版本（建议 git short sha）
    :param sample_rate: 采样率 0.0~1.0（本仓默认全采，理由见 `core/config.py` 注释）
    :param capture_io: 是否上报输入输出正文；False 时由 mask 置空为占位符（应急开关）
    :param mask_enabled: 是否启用导出期脱敏（生产必须 True）
    :param timeout: SDK API 超时（秒）；不得放大，否则后台导出线程会堆积
    :param media_upload: 是否允许 SDK 上传媒体文件（本仓默认关闭，见 config 注释）
    :param auth_check: 是否在启动时做一次连通性校验（结果进 /health?detailed）
    :return: 是否真正生效
    """
    global _lf_client, _lf_handler, _lf_active, _lf_auth_ok
    global _lf_base_url, _lf_environment, _lf_sample_rate
    global _lf_mask_enabled, _lf_capture_io

    with _lf_lock:
        # ---- 关闭路径：显式告知 SDK「别追踪」 ----
        # 为什么必须设：SDK 在**无 key** 时会自建一个「已禁用」的客户端并打印鉴权错误；
        # 而**有 key 但 base_url 留空**时会静默指向云端。两者都需要在此处掐断。
        if not enabled:
            _set_sdk_env("LANGFUSE_TRACING_ENABLED", "false")
            _lf_active = False
            _lf_client = None
            _lf_handler = None
            _lf_auth_ok = None
            logger.info("[观测] Langfuse 追踪未启用（langfuse_enabled=False）")
            return False

        mod = _import_langfuse()
        if mod is None:
            _set_sdk_env("LANGFUSE_TRACING_ENABLED", "false")
            logger.warning("[观测] Langfuse 已开启但 SDK 未安装，追踪降级为关闭")
            return False

        if not (base_url or "").strip():
            _set_sdk_env("LANGFUSE_TRACING_ENABLED", "false")
            logger.warning(
                "[观测] Langfuse 已开启但 langfuse_base_url 为空 —— 拒绝启用。"
                "原因：SDK 默认地址是云端 https://cloud.langfuse.com，"
                "留空会把含业务数据的 trace 静默发往第三方。请显式配置服务地址。"
            )
            return False

        if not public_key or not secret_key:
            _set_sdk_env("LANGFUSE_TRACING_ENABLED", "false")
            logger.warning(
                "[观测] Langfuse 已开启但缺少 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY，追踪降级为关闭"
            )
            return False

        try:
            # 媒体上传默认关闭：本仓处理 PDF/图片，开启会把文件本体送去 Langfuse
            _set_sdk_env("LANGFUSE_MEDIA_UPLOAD_ENABLED", "true" if media_upload else "false")
            _set_sdk_env("LANGFUSE_TRACING_ENABLED", "true")

            kwargs: Dict[str, Any] = {
                "public_key": public_key,
                "secret_key": secret_key,
                "base_url": base_url,
                "environment": environment or "default",
                "sample_rate": float(sample_rate),
                "timeout": float(timeout),
            }
            if release:
                kwargs["release"] = release
            if flush_at:
                kwargs["flush_at"] = int(flush_at)
            if flush_interval:
                kwargs["flush_interval"] = float(flush_interval)

            # 导出期脱敏（§31.4）。构造失败不阻断启动，但**必须告警**：
            # 「以为脱敏了、其实没脱」是比「没脱敏」更危险的状态。
            if mask_enabled:
                try:
                    from agent.observability_mask import build_mask_otel_spans

                    kwargs["mask_otel_spans"] = build_mask_otel_spans(
                        capture_io=capture_io, max_chars=mask_max_chars
                    )
                except Exception as e:
                    logger.error(
                        f"[观测] ⚠️ 脱敏钩子构造失败，本次 Langfuse 追踪将**不做脱敏**，"
                        f"建议立即关闭 langfuse_enabled：{type(e).__name__}: {e}"
                    )
                    kwargs.pop("mask_otel_spans", None)

            client = mod.Langfuse(**kwargs)
            # ⚠️ `langfuse.langchain` 是**子模块**，不会作为属性自动挂到 `langfuse` 上
            # （`mod.langchain` 会抛 AttributeError: module 'langfuse' has no attribute
            # 'langchain'）。必须显式 import（实测踩过）。
            from langfuse.langchain import CallbackHandler

            handler = CallbackHandler()

            # 连通性校验：仅启动时做一次，结果缓存给 /health?detailed 读，不在请求路径上调用
            auth_ok: Optional[bool] = None
            if auth_check:
                try:
                    auth_ok = bool(client.auth_check())
                except Exception as e:
                    auth_ok = False
                    logger.warning(f"[观测] Langfuse 连通性校验失败（追踪仍会尝试上报）: {e}")

            _lf_client = client
            _lf_handler = handler
            _lf_active = True
            _lf_auth_ok = auth_ok
            _lf_base_url = base_url
            _lf_environment = environment or "default"
            _lf_sample_rate = float(sample_rate)
            _lf_mask_enabled = bool(mask_enabled)
            _lf_capture_io = bool(capture_io)

            logger.info(
                f"[观测] Langfuse 追踪已启用（env={_lf_environment} sample_rate={_lf_sample_rate} "
                f"mask={'on' if _lf_mask_enabled else 'OFF'} io_capture={'on' if capture_io else 'off'} "
                f"auth={'ok' if auth_ok else 'unknown/failed'}）"
            )
            return True
        except Exception as e:
            _set_sdk_env("LANGFUSE_TRACING_ENABLED", "false")
            _lf_active = False
            _lf_client = None
            _lf_handler = None
            logger.warning(f"[观测] Langfuse 初始化失败（降级为无 Langfuse 追踪）: {e}")
            return False


def new_langfuse_trace_id() -> Optional[str]:
    """
    生成一个 Langfuse 认可的 **32 位 hex** trace_id。

    未启用 / SDK 不可用时返回 None，调用方应回落 `new_trace_id()`（16 位自造串）。
    绝不抛异常。
    """
    if not _lf_active or _lf_client is None:
        return None
    try:
        tid = _lf_client.create_trace_id()
        return tid if isinstance(tid, str) and tid.strip("0") else None
    except Exception:
        return None


def langfuse_handler() -> Optional[Any]:
    """
    取 LangChain 回调处理器单例；未启用返回 None。

    用途：`config={"callbacks": [h] for h in [langfuse_handler()] if h}`。

    ⚠️ 关于**单例复用**：Langfuse 的 CallbackHandler 在 SDK v3+ 已改为基于 OTel 上下文
    （具体 trace 由当前 OTel 上下文决定，而非 handler 内部状态），故可跨请求复用。
    本仓是 SSE 长连接 + 并发的场景，**该假设已列入待实测项（迁移方案 §13-T3）**：
    若实测发现串 trace，应改为每请求新建 handler。改动点仅此一处。
    """
    return _lf_handler if _lf_active else None


def _apply_trace_attributes(
    stack: Any,
    *,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    tags: Optional[list] = None,
    metadata: Optional[Dict[str, Any]] = None,
    environment: Optional[str] = None,
) -> None:
    """
    把会话语义下发到 trace（经 `propagate_attributes`）。

    为什么用 propagate 而不是只挂根 span：Langfuse 的过滤与聚合越来越多地
    作用在**单个 observation** 上，属性必须存在于 trace 内每个 span 才可靠。

    ⚠️ 不用 `as_baggage=True`：OTel baggage 会**跨服务边界传播到第三方 API**，
    把会话/用户标识塞进去是数据外泄面。Langfuse 自身的传播机制足够。
    """
    if not _lf_active:
        return
    mod = _import_langfuse()
    if mod is None:
        return
    propagate = getattr(mod, "propagate_attributes", None)
    if propagate is None:
        return

    kwargs: Dict[str, Any] = {}
    if session_id:
        kwargs["session_id"] = str(session_id)
    if user_id:
        kwargs["user_id"] = str(user_id)
    if tags:
        kwargs["tags"] = [str(t) for t in tags]
    if environment:
        kwargs["environment"] = str(environment)
    if metadata:
        # 只保留标量：v5 的 metadata 值有 200 字符编码上限，且需要可序列化
        flat = {
            str(k): v
            for k, v in metadata.items()
            if isinstance(v, (str, int, float, bool)) and len(str(v)) <= 190
        }
        if flat:
            kwargs["metadata"] = flat
    if not kwargs:
        return
    stack.enter_context(propagate(**kwargs))


@contextmanager
def request_span(
    name: str,
    *,
    trace_id: Optional[str] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
    tags: Optional[list] = None,
    metadata: Optional[Dict[str, Any]] = None,
    environment: Optional[str] = None,
) -> Iterator[Optional[Any]]:
    """
    开一个 Langfuse 根 span。

    用途与边界：
    - **只包图执行段**，不包 SSE 生成器。审批等待上限 7200s，若把根 span 包住
      整条 SSE 连接会产生「两小时长的 span」，Langfuse 时间轴完全不可读（迁移方案 §8.3）。
      人类等待时长应作为 **metadata 数字**记录，而不是靠 span 时长表达。
    - `trace_id` 非空时用 `trace_context` 续接（审批/追问恢复轮复用首轮 trace）。
    - Langfuse 未启用时**退化为 no-op**（yield None），调用方无需写任何分支判断。

    :return: 上下文管理器，yield Langfuse span 对象或 None
    """
    if not _lf_active or _lf_client is None:
        yield None
        return

    from contextlib import ExitStack

    stack: Optional[Any] = None
    span: Optional[Any] = None
    try:
        stack = ExitStack()
        cm_kwargs: Dict[str, Any] = {"name": name, "as_type": "span"}
        if trace_id:
            # 源码级核对（langfuse 5.0.1）：TraceContext = {"trace_id": str,
            # "parent_span_id": NotRequired[str]}；本仓不需要指定父 span（顶层挂）
            cm_kwargs["trace_context"] = {"trace_id": str(trace_id)}
        span = stack.enter_context(_lf_client.start_as_current_observation(**cm_kwargs))
        try:
            _apply_trace_attributes(
                stack,
                session_id=session_id,
                user_id=user_id,
                tags=tags,
                metadata=metadata,
                environment=environment or (_lf_environment or None),
            )
        except Exception as e:
            logger.debug(f"[观测] trace 属性下发失败（忽略）: {e}")
    except Exception as e:
        logger.warning(f"[观测] Langfuse span 开启失败（本次不追踪，业务继续）: {e}")
        # ⚠️ 必须确保已进入的上下文被关闭，否则 OTel 上下文泄漏会影响后续请求
        if stack is not None:
            try:
                stack.close()
            except Exception:
                pass
        yield None
        return

    try:
        yield span
    finally:
        try:
            stack.close()
        except Exception as e:
            logger.debug(f"[观测] Langfuse span 关闭异常（忽略）: {e}")


def mark_current_span(
    *,
    metadata: Optional[Dict[str, Any]] = None,
    input: Optional[Any] = None,
    output: Optional[Any] = None,
    level: Optional[str] = None,
    status_message: Optional[str] = None,
) -> bool:
    """
    给**当前活跃 span** 补写输入/输出/元数据（如检索各层的明文、缓存命中标记）。

    为什么不用 `@observe` 的自动采集而要手工写：检索类函数返回的是
    `List[Document]`（含全文），自动采集无法做「篇数 × 字数 × 总预算」的限流，
    一条 query 就可能上报上千条正文。手工写可以精确控制payload 形状与体积。

    ⚠️ 方法名是 `update_current_span` 而**不是** `update_current_observation`
    —— 后者是 v3 时代的名字，v5 已不存在（源码级核对 5.0.1 客户端方法表）。

    :return: 是否写入成功（未启用 / 失败均返回 False，调用方无需处理异常）
    """
    if not _lf_active or _lf_client is None:
        return False
    try:
        kwargs: Dict[str, Any] = {}
        if metadata:
            kwargs["metadata"] = metadata
        if input is not None:
            kwargs["input"] = input
        if output is not None:
            kwargs["output"] = output
        if level:
            kwargs["level"] = level
        if status_message:
            kwargs["status_message"] = status_message
        if not kwargs:
            return False
        # ⚠️ 必须显式判活跃 trace：无 span 时 SDK 只打一条 Context error 就**静默丢弃**，
        # 不会抛异常。若此处直接返回 True，调用方会拿到「写成功」的假信号 ——
        # 这正是本仓多次踩过的「静默假成功」模式（参见 §20 F3.1）。
        if not _lf_client.get_current_trace_id():
            return False
        _lf_client.update_current_span(**kwargs)
        return True
    except Exception:
        return False


def mark_cache(layer: str, hit: bool, *, score: Optional[float] = None) -> bool:
    """
    标注缓存命中（三层缓存：向量预取 / 检索 / 答案）。

    为什么必须标注：三层缓存命中时 trace 会「凭空变短」，不标注会产生**错误归因**
    （例：「这次 RAG 好快」其实只是答案缓存命中，而非检索或模型变快了）。

    落在**当前最内层活跃 span** 上（本仓通常是根请求 span 或节点 span）。
    """
    meta: Dict[str, Any] = {
        "cache.layer": str(layer),
        "cache.result": "hit" if hit else "miss",
    }
    if score is not None:
        try:
            meta["cache.score"] = round(float(score), 4)
        except Exception:
            pass
    return mark_current_span(metadata=meta)


def score_current_trace(
    name: str, value: Any = 1, *, comment: Optional[str] = None, data_type: Optional[str] = None
) -> bool:
    """
    把**关键不变量**回写为当前 trace 的 score（L2 指标 → L1 trace 的桥）。

    价值：`/api/agent/metrics` 只能看总数，无法回答「是哪条请求踩了坑」。
    回写 score 后可直接在 Langfuse 按 score 筛出受害 trace，不用翻日志。
    本仓建议回写的量见迁移方案 §6.12（resume.payload_mismatch / clarify.answer_no_write /
    task.stale_running_rejected / stream.fallback_to_ainvoke / sse.frame_dropped 等）。

    :return: 是否写入成功（失败静默）
    """
    if not _lf_active or _lf_client is None:
        return False
    try:
        kwargs: Dict[str, Any] = {"name": str(name), "value": value}
        if comment:
            kwargs["comment"] = str(comment)
        if data_type:
            kwargs["data_type"] = data_type
        # ⚠️ 同 mark_current_span：无活跃 trace 时 SDK 静默丢弃且不抛异常。
        # 实测确认（2026-10-20，自托管 v4.63.0）：span 外调用会打印
        # "Context error: No active span in current context"，score **不会**落库，
        # 而方法本身返回 None 不报错 —— 若不判空，调用方会误以为写成功。
        if not _lf_client.get_current_trace_id():
            return False
        _lf_client.score_current_trace(**kwargs)
        return True
    except Exception:
        return False


def shutdown_langfuse(timeout: float = 5.0) -> bool:
    """
    冲刷并关闭 Langfuse 客户端（进程退出时调用）。

    ⚠️ 为什么必须 flush：SDK 走 OpenTelemetry **批量导出**，缓冲区里的 span
    在进程直接退出时会**整体丢失**。但也不能无限等，故在**守护线程**里执行并限时等待
    —— 超时即放弃（守护线程不阻塞进程退出），避免「观测拖死服务关闭」。

    :param timeout: 等待上限（秒）
    :return: 是否在限时内完成
    """
    global _lf_active, _lf_client, _lf_handler
    if not _lf_active or _lf_client is None:
        return False

    client = _lf_client
    done = threading.Event()

    def _do() -> None:
        try:
            client.flush()
            client.shutdown()
        except Exception as e:  # 观测自身异常不得影响退出流程
            logger.debug(f"[观测] Langfuse 关闭异常（忽略）: {e}")
        finally:
            done.set()

    try:
        worker = threading.Thread(target=_do, name="langfuse-shutdown", daemon=True)
        worker.start()
        finished = done.wait(timeout=max(0.1, float(timeout)))
        if not finished:
            logger.warning(f"[观测] Langfuse 关闭超时(>{timeout}s)，放弃等待（可能丢失最后一批 span）")
    except Exception as e:
        logger.debug(f"[观测] Langfuse 关闭流程异常（忽略）: {e}")
        finished = False

    _lf_active = False
    _lf_client = None
    _lf_handler = None
    if finished:
        logger.info("[观测] Langfuse 已冲刷并关闭")
    return finished


def traced(
    name: str,
    *,
    as_type: str = "span",
    tags: Optional[list] = None,
    capture_input: Optional[bool] = None,
    capture_output: Optional[bool] = None,
) -> Callable:
    """
    链路追踪装饰器（Langfuse `@observe`，带可选导入兜底）。

    ⚠️ **必须做可选导入兜底（这是本函数存在的核心理由）**：
    装饰器在**模块 import 期**执行。若直接写 `from langfuse import observe`，
    则**未安装 langfuse 的环境会在 import 阶段抛 ImportError**，导致
    `rag/hybrid_retriever.py` 整体不可用 —— 检索是主链路，
    绝不能因观测能力缺失而挂（迁移方案 §6.7 / 风险 R9）。
    故失败时退化为**原函数直通**，只是少一份追踪，不改变业务行为。

    :param name: span 名（与代码里的语义对齐，便于在控制台按名检索）
    :param as_type: Langfuse span 类型：retriever / span / chain / tool / agent …
    :param tags: 兼容参数，保留签名以免调用点改动；标签的实际来源是
        `run_metadata()` 里的 `langfuse_tags`（trace 级）
    :param capture_input: 是否自动采集入参（None = SDK 默认）
    :param capture_output: 是否自动采集返回值。**返回大对象时必须显式关掉**：
        检索链路一次返回 4~10 条 `Document`（含全文），自动采集会把整段正文
        序列化上报，既撑大存储也拖慢导出队列
    """

    def decorator(func: Callable) -> Callable:
        lf = _import_langfuse()
        if lf is None:
            return func
        observe = getattr(lf, "observe", None)
        if observe is None:
            return func
        try:
            kw: Dict[str, Any] = {"name": name, "as_type": as_type}
            if capture_input is not None:
                kw["capture_input"] = capture_input
            if capture_output is not None:
                kw["capture_output"] = capture_output
            return observe(**kw)(func)
        except Exception as e:
            logger.debug(f"[观测] Langfuse 装饰器不可用（退化为直通）: {e}")
            return func

    return decorator


def langfuse_health() -> Dict[str, Any]:
    """
    Langfuse 组件健康快照（供 `/health?detailed` 读取）。

    **不在此处发起网络请求**：`auth_check` 的结果在 `init_langfuse` 启动时已缓存，
    健康巡检必须轻量，不能自己成为故障源（与 `agent/health.py` 的既有约定一致）。
    **不返回任何密钥**。
    """
    return {
        "enabled": _lf_active,
        "base_url": _lf_base_url or None,
        "environment": _lf_environment or None,
        "sample_rate": _lf_sample_rate,
        "mask_enabled": _lf_mask_enabled,
        "capture_io": _lf_capture_io,
        # auth_ok: None 表示启动时未做校验（langfuse_auth_check_on_start=False）
        "auth_ok": _lf_auth_ok,
    }
