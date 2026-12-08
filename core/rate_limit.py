"""
分布式限流与成本预算 —— docs/rate_limiting_design.md

承担三层方案中的应用层部分，计数全部落 Redis + Lua 原子脚本：
  L1 限流   令牌桶（速率）+ ZSET 并发槽（SSE 并发流）
  L2 预算   按用户 / 日的 token 配额：请求开始预检，每次 LLM 调用返回后累加

不可偏离的约定（§1 / §10）：
1. 8 个 uvicorn worker 互不共享内存，进程内计数在生产会被放大 8 倍 —— 禁止本地计数；
2. 拒绝一律发生在 StreamingResponse 之前，流开始后不再拒绝；
3. L1 Redis 故障 fail-open（放行 + 打点）；L2 预算预检 fail-closed（成本不可超支）；
4. 所有键必须带 TTL，禁止永久键；观察模式（dry_run）下只打点、一律不拒绝。

阈值全部来自 `settings.rate_limit_*`，按次读取，可由 Nacos 热更。
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from fastapi import Depends, HTTPException, Request, status
from langchain_core.callbacks import AsyncCallbackHandler

from core.config import settings

logger = logging.getLogger(__name__)

__all__ = [
    "SCOPE_CHAT",
    "Slot",
    "UsageAccountingHandler",
    "acquire_chat_slots",
    "admit_chat",
    "budget_precheck",
    "bind_budget",
    "rate_limit",
    "record_estimated_tokens",
    "streamed_text_chars",
    "usage_handler",
]

SCOPE_CHAT = "api_chat"
SCOPE_FILE_PROCESS = "file_process"
SCOPE_AUTH_LOGIN = "auth_login"

# 键规范（§7.2）：rl:{类型}:v1:{作用域}:{维度}:{标识}
_TOKEN_BUCKET_PREFIX = "rl:tb:v1"
_CHAT_GLOBAL_BUCKET_KEY = f"{_TOKEN_BUCKET_PREFIX}:{SCOPE_CHAT}:global"
_CHAT_USER_SLOT_KEY = "rl:cc:v1:api_chat:user:{user_id}"
_GLOBAL_SLOT_KEY = "rl:cc:v1:global:global"
_BUDGET_KEY_PREFIX = "rl:bg:v1:token:user"

# 拒绝码：前端据此选择提示文案
CODE_RATE_LIMITED = "RATE_LIMITED"
CODE_CONCURRENCY_LIMITED = "CONCURRENCY_LIMITED"
CODE_GLOBAL_CONCURRENCY_LIMITED = "GLOBAL_CONCURRENCY_LIMITED"
CODE_BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
CODE_BUDGET_UNAVAILABLE = "BUDGET_UNAVAILABLE"

K_REDIS_ERROR = "ratelimit.redis_error"
K_REJECTED_PREFIX = "ratelimit.rejected"
K_DRY_RUN_PREFIX = "ratelimit.dry_run"
K_TOKENS = "llm.tokens"
K_TOKENS_ESTIMATED = "ratelimit.tokens_estimated"

_ERROR_LOG_INTERVAL_SECONDS = 60.0

# ============================================================
# Lua 脚本
# ============================================================
# 令牌桶（§7.3）。禁止「先 GET 判断、再 SET 扣减」：多 worker 并发下必然超发。
# KEYS[1] 桶 key；ARGV: rate(每秒补充) burst(容量) now_ms cost
# 返回 {allowed, retry_after_ms}
_TOKEN_BUCKET_LUA = """
local rate  = tonumber(ARGV[1])
local burst = tonumber(ARGV[2])
local now   = tonumber(ARGV[3])
local cost  = tonumber(ARGV[4])

local data   = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(data[1])
local ts     = tonumber(data[2])
if tokens == nil then
  tokens = burst
  ts = now
end

tokens = math.min(burst, tokens + math.max(0, now - ts) / 1000.0 * rate)

if tokens < cost then
  return {0, math.ceil((cost - tokens) / rate * 1000)}
end

redis.call('HMSET', KEYS[1], 'tokens', tokens - cost, 'ts', now)
redis.call('PEXPIRE', KEYS[1], math.ceil(burst / rate * 1000) + 1000)
return {1, 0}
"""

# 并发槽（§7.4）。用 ZSET 而不是 INCR/DECR：进程被 kill -9 时 DECR 永远不会执行，
# 用户会被永久锁死；ZSET 的 score 是过期时间，下一次 acquire 会自动清理陈旧成员。
# KEYS[1] 并发 key；ARGV: now_ms ttl_ms limit member
# 返回 1 占用成功 / 0 已满
_SLOT_ACQUIRE_LUA = """
local now   = tonumber(ARGV[1])
local ttl   = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])

redis.call('ZREMRANGEBYSCORE', KEYS[1], 0, now)
if redis.call('ZCARD', KEYS[1]) >= limit then
  return 0
end

redis.call('ZADD', KEYS[1], now + ttl, ARGV[4])
redis.call('PEXPIRE', KEYS[1], ttl + 1000)
return 1
"""

# 预算计数（§8.2）。增量传 0 时只读不写；键首次出现（或过期重建）时补上过期时间。
# KEYS[1] 日预算 key；ARGV: increment expire_at_ms
# 返回 累计用量
_BUDGET_ADD_LUA = """
local used = redis.call('INCRBY', KEYS[1], ARGV[1])
if used == tonumber(ARGV[1]) then
  redis.call('PEXPIREAT', KEYS[1], ARGV[2])
end
return used
"""

_LUA_SOURCES = (_TOKEN_BUCKET_LUA, _SLOT_ACQUIRE_LUA, _BUDGET_ADD_LUA)

# [(客户端, [三个 Script 对象])]：进程内只有一个共享客户端，客户端被重建时整体失效
_script_cache: list[tuple[Any, list[Any]]] = []


# ============================================================
# Redis 访问（统一超时、统一降级）
# ============================================================
def _client() -> Optional[Any]:
    """取进程内共享的 Redis 客户端（core/redis_client.py）；未就绪返回 None。"""
    try:
        from core.redis_client import get_redis

        return get_redis()
    except Exception:  # 依赖缺失 / 初始化失败：限流组件不得拖垮请求
        return None


def _script(index: int) -> Optional[Any]:
    """按需注册并缓存 Lua 脚本（Script 对象自带 NOSCRIPT 回退，无需预热）。"""
    client = _client()
    if client is None:
        return None
    if not _script_cache or _script_cache[0][0] is not client:
        _script_cache[:] = [(client, [client.register_script(src) for src in _LUA_SOURCES])]
    return _script_cache[0][1][index]


async def _call(index: int, keys: list[str], args: list[Any]) -> Optional[Any]:
    """
    执行限流脚本。

    :return: 脚本返回值；Redis 不可用 / 超时 / 异常时返回 None，由调用方按各自的
        fail 策略处理（L1 fail-open，L2 预检 fail-closed）
    """
    script = _script(index)
    if script is None:
        _note_redis_error("client_unavailable")
        return None
    timeout = max(settings.rate_limit_redis_timeout_ms, 1) / 1000.0
    try:
        return await asyncio.wait_for(script(keys=keys, args=args), timeout=timeout)
    except Exception as exc:  # 含 asyncio.TimeoutError
        _note_redis_error(type(exc).__name__)
        return None


_last_error_log_at = 0.0


def _note_redis_error(reason: str) -> None:
    """Redis 故障每次都打点，但日志限频，避免故障期刷屏。"""
    global _last_error_log_at
    metrics_incr(K_REDIS_ERROR)
    now = time.monotonic()
    if now - _last_error_log_at >= _ERROR_LOG_INTERVAL_SECONDS:
        _last_error_log_at = now
        logger.warning("[限流] Redis 不可用（%s），按 fail 策略处理", reason)


def metrics_incr(key: str, value: float = 1.0) -> None:
    """指标打点；观测模块自身异常不得影响请求。"""
    try:
        from agent.observability import metrics

        metrics.incr(key, value)
    except Exception:
        pass


def _trace_id() -> str:
    try:
        from agent.observability import get_trace_id

        return get_trace_id()
    except Exception:
        return "-"


# ============================================================
# 拒绝（统一 429 契约，§9.1）
# ============================================================
def _reject(http_status: int, code: str, scope: str, retry_after: int, log_fields: str) -> None:
    """
    记录一次拒绝。观察模式下只打点后返回；否则抛出 HTTPException。

    :param log_fields: 进日志的可归因信息（谁、哪个键、阈值），绝不包含口令或完整 token
    """
    metrics_incr(f"{K_REJECTED_PREFIX}.{scope}.{code}")
    if settings.rate_limit_dry_run:
        metrics_incr(f"{K_DRY_RUN_PREFIX}.{scope}.{code}")
        logger.info("[限流] 观察模式本应拒绝 code=%s %s trace_id=%s", code, log_fields, _trace_id())
        return
    logger.warning("[限流] 拒绝请求 code=%s %s trace_id=%s", code, log_fields, _trace_id())
    raise HTTPException(
        status_code=http_status,
        detail={"code": code, "scope": scope, "retry_after": retry_after},
        headers={"Retry-After": str(retry_after)},
    )


# ============================================================
# L1：令牌桶
# ============================================================
def _active(scope: str) -> bool:
    return bool(settings.rate_limit_enabled) and bool(
        getattr(settings, f"rate_limit_{scope}_enabled", True)
    )


async def _take_token(key: str, rate: float, burst: int) -> tuple[bool, int]:
    """从令牌桶取一个令牌；返回 (是否放行, 建议重试秒数)。"""
    result = await _call(
        0, [key], [rate, burst, int(time.time() * 1000), 1]
    )
    if result is None:
        return bool(settings.rate_limit_fail_open), 1
    allowed, retry_ms = result
    return bool(int(allowed)), max(1, math.ceil(int(retry_ms) / 1000))


async def enforce(scope: str, dim: str, ident: str) -> None:
    """对一次调用做令牌桶判定。对话接口额外受接口级全局限速约束。"""
    if not _active(scope):
        return

    checks = [
        (
            f"{_TOKEN_BUCKET_PREFIX}:{scope}:{dim}:{ident}",
            float(getattr(settings, f"rate_limit_{scope}_rate")),
            int(getattr(settings, f"rate_limit_{scope}_burst")),
            f"{dim}={ident}",
        )
    ]
    if scope == SCOPE_CHAT:
        checks.append(
            (
                _CHAT_GLOBAL_BUCKET_KEY,
                float(settings.rate_limit_api_chat_global_rate),
                int(settings.rate_limit_api_chat_global_burst),
                "dim=global",
            )
        )

    for key, rate, burst, who in checks:
        if rate <= 0:  # 非法阈值不参与判定，避免脚本内除零
            continue
        allowed, retry_after = await _take_token(key, rate, burst)
        if not allowed:
            _reject(
                status.HTTP_429_TOO_MANY_REQUESTS,
                CODE_RATE_LIMITED,
                scope,
                retry_after,
                f"scope={scope} {who} key={key} limit={rate:g}/s burst={burst} retry_after={retry_after}s",
            )


def client_ip(request: Request) -> str:
    """
    取客户端 IP。

    多级代理下取 X-Forwarded-For 的**最后一个**条目：它由离应用最近的一跳（Nginx）
    追加，客户端无法伪造；取第一个条目则可以通过伪造请求头轮换 IP 绕过限流。
    未还原真实 IP 时所有用户会共用一个桶（提示：需按 §6.1 配置 real_ip）。
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[-1].strip() or (request.client.host if request.client else "")


def rate_limit(scope: str, dim: str = "user") -> Callable:
    """
    FastAPI 依赖工厂：认证之后执行令牌桶判定，超限抛 429。

    用户维度必须排在认证之后（未认证请求不消耗任何人的配额）；FastAPI 对
    `get_current_user` 按请求缓存，端点重复声明不会多查一次库。
    """
    if dim == "ip":

        async def _by_ip(request: Request) -> None:
            await enforce(scope, dim, client_ip(request))

        return _by_ip

    from utils.auth import get_current_user  # 延迟导入，避免 core 层在导入期依赖认证模块

    async def _by_user(current_user=Depends(get_current_user)) -> None:
        await enforce(scope, dim, str(current_user.id))

    return _by_user


# ============================================================
# L1：并发槽（SSE 专用）
# ============================================================
@dataclass(frozen=True)
class Slot:
    """一次对话请求占用的全部并发槽；流真正结束时必须调用 release()。"""

    members: tuple[tuple[str, str], ...] = ()

    async def release(self) -> None:
        for key, member in self.members:
            await _release_member(key, member)


async def _release_member(key: str, member: str) -> None:
    client = _client()
    if client is None:
        return
    release = asyncio.create_task(client.zrem(key, member))
    try:
        # shield：客户端断流时所在任务会被 cancel，不保护则 ZREM 发不出去，
        # 该槽位只能等 TTL 过期才回收。
        await asyncio.shield(release)
    except asyncio.CancelledError:
        with contextlib.suppress(Exception):
            await release
        raise
    except Exception as exc:
        _note_redis_error(type(exc).__name__)


async def _acquire_one(key: str, limit: int, ttl_ms: int) -> Optional[str]:
    """
    占用一个并发槽。

    :return: 槽位标识；已满返回 None；Redis 不可用时按 fail_open 策略放行（返回空串）
    """
    if limit <= 0:
        return ""
    member = uuid.uuid4().hex
    now_ms = int(time.time() * 1000)
    result = await _call(1, [key], [now_ms, ttl_ms, limit, member])
    if result is None:
        return "" if settings.rate_limit_fail_open else None
    return member if int(result) == 1 else None


async def acquire_chat_slots(user_id: str) -> Slot:
    """
    按「用户级 → 全站级」顺序占用对话并发槽，任一层已满即拒绝（观察模式下放行）。

    槽位的 TTL 必须大于单次对话可能持续的最长时间（含人工审批等待），否则长请求
    会被自己的 TTL 提前清出，并发数失真。
    """
    if not _active(SCOPE_CHAT):
        return Slot()
    longest_seconds = max(
        settings.agent_request_timeout_seconds,
        settings.agent_resume_timeout_seconds,
        settings.approval_wait_timeout,
    )
    ttl_ms = int(longest_seconds * 1000) + 60_000

    held: list[tuple[str, str]] = []
    try:
        for key, limit, code in (
            (_CHAT_USER_SLOT_KEY.format(user_id=user_id),
             int(settings.rate_limit_api_chat_concurrent), CODE_CONCURRENCY_LIMITED),
            (_GLOBAL_SLOT_KEY, int(settings.rate_limit_global_concurrent),
             CODE_GLOBAL_CONCURRENCY_LIMITED),
        ):
            member = await _acquire_one(key, limit, ttl_ms)
            if member is None:
                _reject(
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    code,
                    SCOPE_CHAT,
                    5,
                    f"scope={SCOPE_CHAT} user_id={user_id} key={key} limit={limit}",
                )
                continue  # 仅观察模式会走到这里
            if member:
                held.append((key, member))
    except BaseException:
        await Slot(tuple(held)).release()
        raise
    return Slot(tuple(held))


async def admit_chat(user_id: str) -> tuple[Slot, Optional[str]]:
    """
    对话接口准入：并发槽 → 成本预算（令牌桶已由 rate_limit 依赖先行判定）。

    任一步被拒绝都会回滚已占用的槽位，保证被拒请求不留并发痕迹。

    :return: (并发槽, 降级模型名或 None)；调用方必须在流结束时 slot.release()
    """
    slot = await acquire_chat_slots(user_id)
    try:
        return slot, await budget_precheck(user_id)
    except BaseException:
        await slot.release()
        raise


# ============================================================
# L2：成本预算（日 token 配额）
# ============================================================
# 配额按北京时间自然日重置，不依赖服务器时区
_BUDGET_TZ = timezone(timedelta(hours=8))
_CHARS_PER_TOKEN = 0.6

_budget_user: ContextVar[Optional[str]] = ContextVar("rate_limit_budget_user", default=None)


def bind_budget(user_id: str) -> None:
    """
    把当前执行上下文绑定到用户预算，之后该上下文内结束的 LLM 调用都记到其名下。

    后台任务（如图执行、流式生成器）在创建时才会拷贝上下文，因此应在其**内部**
    调用本函数，而不是依赖端点函数里的绑定向外传播。
    """
    _budget_user.set(str(user_id))


def _daily_budget_key(user_id: str) -> str:
    day = datetime.now(_BUDGET_TZ).strftime("%Y%m%d")
    return f"{_BUDGET_KEY_PREFIX}:{user_id}:{day}"


def _budget_expiry_ms() -> int:
    """次日 00:05 过期（比自然日多留 5 分钟缓冲）。"""
    now = datetime.now(_BUDGET_TZ)
    expire_at = (now + timedelta(days=1)).replace(hour=0, minute=5, second=0, microsecond=0)
    return int(expire_at.timestamp() * 1000)


def _seconds_to_reset() -> int:
    now = datetime.now(_BUDGET_TZ)
    return math.ceil(((now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0) - now).total_seconds())


def _quota() -> int:
    tier = settings.rate_limit_default_tier
    return settings.rate_limit_daily_token_pro if tier == "pro" else settings.rate_limit_daily_token_free


async def budget_precheck(user_id: str) -> Optional[str]:
    """
    请求开始时的预算预检（fail-closed：读不到用量即拒绝，宁可拒绝也不超支）。

    同时把本次请求绑定到该用户的预算，后续 LLM 调用的 token 用量记到其名下。

    :return: 超额且策略为 downgrade 时返回降级模型名；其余情况返回 None
    """
    if not settings.rate_limit_enabled:
        return None

    bind_budget(user_id)
    key = _daily_budget_key(user_id)
    used = await _call(2, [key], [0, _budget_expiry_ms()])
    if used is None:
        _reject(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            CODE_BUDGET_UNAVAILABLE,
            SCOPE_CHAT,
            30,
            f"user_id={user_id} 原因=预算用量读取失败",
        )
        return None

    quota = _quota()
    if int(used) < quota:
        return None

    mode = settings.rate_limit_budget_mode
    if mode == "downgrade":
        metrics_incr(f"ratelimit.budget.{SCOPE_CHAT}.downgrade")
        logger.warning("[限流] 用户日预算已用尽，降级到轻量模型 user_id=%s", user_id)
        return settings.rate_limit_downgrade_model
    if mode != "reject":  # warn（及无法识别的取值）：只告警不拦截
        metrics_incr(f"ratelimit.budget.{SCOPE_CHAT}.exceeded")
        logger.warning("[限流] 用户日预算已用尽（模式=%s，放行）user_id=%s 已用=%s 配额=%s", mode, user_id, used, quota)
        return None
    _reject(
        status.HTTP_429_TOO_MANY_REQUESTS,
        CODE_BUDGET_EXCEEDED,
        SCOPE_CHAT,
        _seconds_to_reset(),
        f"user_id={user_id} 已用={int(used)} 配额={quota} 模式={mode}",
    )
    return None


async def add_tokens(tokens: int, *, estimated: bool = False) -> None:
    """把 token 用量记入当前请求所属用户的日预算。记账失败不阻断业务，只打点。"""
    if tokens <= 0 or not settings.rate_limit_enabled:
        return
    user_id = _budget_user.get()
    if user_id is None:
        return
    metrics_incr(K_TOKENS, tokens)
    if estimated:
        metrics_incr(K_TOKENS_ESTIMATED)
    await _call(2, [_daily_budget_key(user_id)], [int(tokens), _budget_expiry_ms()])


def streamed_text_chars(frame: bytes) -> int:
    """
    统计一帧 SSE 中的正文字符数（约定格式 `data: {"content": "..."}`）。

    供没有挂用量回调的流式接口估算 token；无法解析的帧按 0 计，不中断输出。
    """
    try:
        payload = json.loads(frame.decode("utf-8").removeprefix("data: ").strip())
        content = payload.get("content")
        return len(content) if isinstance(content, str) else 0
    except (AttributeError, UnicodeDecodeError, ValueError):
        return 0


async def record_estimated_tokens(text_chars: int) -> None:
    """未挂用量回调的调用路径兜底：按「字符数 × 0.6」估算记账。"""
    await add_tokens(int(text_chars * _CHARS_PER_TOKEN), estimated=True)


def _total_tokens(usage: Any) -> int:
    return int((usage or {}).get("total_tokens") or 0)


def _generations(response: Any) -> list[Any]:
    """展开 on_llm_end 收到的结果，取出其中的生成项（兼容 generations 嵌套分组的结构）。"""
    flat: list[Any] = []
    for group in getattr(response, "generations", None) or []:
        flat.extend(group if isinstance(group, (list, tuple)) else [group])
    return flat


class UsageAccountingHandler(AsyncCallbackHandler):
    """
    挂到模型实例上的回调：每次 LLM 调用结束，把 token 用量记入发起用户的日预算。

    流式调用结束时 on_llm_end 收到的生成结果是空的（正文与用量都不在其中），
    因此用量必须在 on_llm_new_token 中逐块收集，按 run_id 隔离并发中的多路调用：
      1. 网关返回用量块（get_chat_model 默认下发 stream_usage）→ 记精确值；
      2. 未返回 → 按输出字数估算，并打点标记以便评估偏差（不含输入与思考过程，偏少）。
    """

    # 只关心 LLM 的 token 事件与结束事件，其余事件在回调管理器里被直接跳过
    ignore_chain = True
    ignore_agent = True
    ignore_tool = True
    ignore_retriever = True

    # 进行中调用的缓存上限：流被中途取消时结束事件可能不触发，防止无限增长
    _MAX_TRACKED_RUNS = 10_000

    def __init__(self) -> None:
        super().__init__()
        self._runs: dict[Any, dict[str, Any]] = {}

    async def on_llm_new_token(
        self, token: str, *, chunk: Any = None, run_id: Any = None, **kwargs: Any
    ) -> None:
        if chunk is None or run_id is None:
            return
        if len(self._runs) >= self._MAX_TRACKED_RUNS:
            del self._runs[next(iter(self._runs))]
        run = self._runs.setdefault(run_id, {"chars": 0, "usage": None})
        run["chars"] += len(chunk.text or "")
        usage = getattr(chunk.message, "usage_metadata", None)
        if usage:
            run["usage"] = usage

    async def on_llm_end(self, response: Any, *, run_id: Any = None, **kwargs: Any) -> None:
        run = self._runs.pop(run_id, None)
        tokens = _total_tokens(run["usage"]) if run else 0
        estimated = False
        if not tokens:
            # 非流式调用：用量或正文直接挂在生成结果上
            generations = _generations(response)
            tokens = sum(
                _total_tokens(getattr(getattr(generation, "message", None), "usage_metadata", None))
                for generation in generations
            )
            chars = (run["chars"] if run else 0) or sum(
                len(getattr(generation, "text", "") or "") for generation in generations
            )
            if not tokens and chars:
                estimated = True
                tokens = int(chars * _CHARS_PER_TOKEN)
        await add_tokens(tokens, estimated=estimated)

    async def on_llm_error(self, error: BaseException, *, run_id: Any = None, **kwargs: Any) -> None:
        self._runs.pop(run_id, None)


usage_handler = UsageAccountingHandler()
