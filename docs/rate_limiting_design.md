# 灵犀 Agent 企业级限流设计方案

| 项 | 内容 |
|---|---|
| 版本 | v1.1 |
| 日期 | 2026-12-04 |
| 状态 | 待评审 |
| 适用拓扑 | 负载均衡 → Nginx 反向代理 → 2 台物理机 × 每台 4 个 uvicorn worker（共 8 进程） |
| 集群管理 | Nacos（仅作配置中心，见 §7.7；完整方案见 `docs/nacos_config_management_design.md`） |
| 前置依赖 | 新增 Redis 主从 + 3 Sentinel（见 §8）；新增 Nacos 2.5.5 单机（见 §7.7） |

---

## 1. 结论摘要

1. **限流必须分三层**：Nginx 边缘（IP 粗筛）→ 应用层 Redis（用户/接口/全局精确限流 + SSE 并发槽）→ 成本预算（日 token 配额）。
2. **不能用进程内计数**。8 个 uvicorn worker 是 8 个独立进程，内存计数器会被放大 8 倍。
3. **Nacos 不做计数器**，只下发阈值配置。计数全部落 Redis（Lua 原子脚本），请求路径**只读进程内策略缓存**，绝不每次请求访问配置中心。
4. **SSE 的核心指标是并发流数，不是 QPS**。一个连接占住 180 秒，必须用并发槽。
5. **限流点必须在 `StreamingResponse` 之前**。流已开始再拒绝，前端只会看到半截断开。
6. **Redis 故障 fail-open**（放行 + 告警），**成本预算 fail-closed**（宁可拒绝也不超支）。

---

## 2. 现状与约束

### 2.1 技术栈事实（源码核对）

| 项 | 现状 | 位置 |
|---|---|---|
| Web 框架 | FastAPI 0.115.12 + uvicorn 0.34.2 | `requirements.txt:47-49` |
| 进程模型 | 2 主机 × 4 worker，独立进程、共享端口 | 部署侧 |
| 现有中间件 | 仅 `CORSMiddleware` | `app/main.py:287-293` |
| 现有路由 | 10 个 router，前缀 `/api` | `app/main.py:318-328` |
| 认证 | JWT（OAuth2PasswordBearer） | `utils/auth.py:65-88` |
| 主对话接口 | `POST /api/agent/chat`，SSE 流式 | `api/routes/agent.py:157` |
| SSE 返回 | `StreamingResponse` + `X-Accel-Buffering: no` | `api/routes/agent.py:309-319` |
| 请求超时 | 180s（普通）/ 300s（恢复轮） | `core/config.py:168-169` |
| Redis | **不存在** | `requirements.txt` |
| 单请求 LLM 预算 | `ModelCallLimitMiddleware` | `core/config.py:119-122` |

### 2.2 三个硬约束

**约束一：8 进程互不共享内存。**
```
10 QPS 配置 → 每个 worker 各自放行 10 QPS → 实际 80 QPS
```
任何 `dict` / `cachetools` / 本地令牌桶方案在生产都不可用。

**约束二：SSE 长连接会占满事件循环。**
`/api/agent/chat` 单次最长 180 秒，4 个 worker 意味着单机理论并发上限只有几百。QPS 限流挡不住"一个用户开 20 个标签页"。

**约束三：成本按 token 计，不按请求数计。**
一次任务型对话可能触发 20 次 LLM 调用（`agent_model_call_thread_limit=20`）。限 QPS 不等于控成本。

### 2.3 与现有 `ModelCallLimitMiddleware` 的边界

| 能力 | ModelCallLimitMiddleware | 本方案 |
|---|---|---|
| 作用域 | 单个任务内部 | 跨请求、跨用户 |
| 目的 | 防死循环 | 防滥用、保资源、控成本 |
| 计数位置 | 进程内（内层图） | Redis 集中式 |
| 超限行为 | 抛错终止任务 | 429 拒绝请求 / 降级 |

两者互补，**不可互相替代**。

---

## 3. 设计目标与非目标

### 3.1 目标

- G1：单用户无法通过并发或高频请求挤占他人资源。
- G2：8 个 worker 的限流是**全局限流**，不随 worker 数放大。
- G3：LLM 成本可按用户 / 日维度封顶。
- G4：限流阈值可在不重启的情况下热更新。
- G5：限流组件故障时业务仍可用（降级明确）。
- G6：所有拒绝可观测、可归因（谁、哪个接口、什么原因）。

### 3.2 非目标

- 不做 WAF / CC 攻击防护（由边缘设备或云防护承担）。
- 不做按 token 的实时计费（只做配额与统计）。
- 不做跨地域多活限流（当前 2 台同机房）。

---

## 4. 总体架构

```
                        ┌──────────────────────────┐
                        │  负载均衡（LVS / F5）      │
                        └────────────┬─────────────┘
                                     │ X-Forwarded-For
                        ┌────────────▼─────────────┐
                        │  Nginx（L0 边缘限流）      │
                        │  limit_req + limit_conn   │
                        └────────────┬─────────────┘
                                     │
              ┌──────────────────────┼──────────────────────┐
              │                      │                      │
      ┌───────▼───────┐      ┌───────▼───────┐              │
      │ 主机 A         │      │ 主机 B         │              │
      │ 4 × uvicorn    │      │ 4 × uvicorn    │              │
      │ L1 应用层限流   │      │ L1 应用层限流   │              │
      └───────┬───────┘      └───────┬───────┘              │
              │                      │                      │
              └──────────┬───────────┘                      │
                         │                                  │
                ┌────────▼────────┐              ┌──────────▼─────────┐
                │ Redis 主从       │              │ Nacos              │
                │ + 3 Sentinel    │              │ 阈值配置下发        │
                │ L1 计数 / L2 预算│              │ （监听，非计数）   │
                └─────────────────┘              └────────────────────┘
```

请求路径上的判定顺序：

```
请求 → Nginx(IP 速率/连接) → JWT 认证 → 用户级令牌桶 → 并发槽 → 成本预算 → 执行业务
                                          │              │          │
                                          └─ 429 JSON ───┴──────────┘
```

---

## 5. 限流维度与基线参数

### 5.1 接口分级

| 级别 | 接口 | 特征 | 限流强度 |
|---|---|---|---|
| A 类（重） | `/api/agent/chat`、`/api/conversations/chat`、`/api/rag` | 触发 LLM，长连接 | 最严 |
| B 类（中） | `/api/file/process`、`/api/knowledge/*`、`/api/attachments/*` | 向量化、写库，CPU/IO 密集 | 中 |
| C 类（轻） | `/api/metadata/*`、`/api/cache/*`、`/api/tools/*` | 查询为主 | 宽松 |
| D 类（豁免） | `/health`、`/docs`、`/openapi.json` | 探针与文档 | 不限流 |
| E 类（特殊） | `/api/approval/*`、审批/追问恢复轮 | 在途流程 | 单独配额或豁免 |
| F 类（防爆破） | `/api/auth/login`、`/api/auth/register` | 凭证接口 | 更严 + IP 双维度 |

> E 类是必须单独处理的：用户正卡在人工审批里，若被限流会导致流程死锁（见 §9.2）。

### 5.2 基线参数（8 worker，需按压测修正）

| 层 | 维度 | 键 / 手段 | 基线值 | 说明 |
|---|---|---|---|---|
| L0 | 单 IP 请求速率 | `limit_req zone=ip_req` | 30 r/m，burst 10 | 防脚本轮询 |
| L0 | 单 IP 并发连接 | `limit_conn ip_conn` | 20 | SSE 长连接防囤积 |
| L0 | A 类接口单 IP 速率 | `limit_req zone=chat_req` | 10 r/m，burst 5 | 独立 zone |
| L1 | 用户 A 类速率 | `rl:tb:v1:api_chat:user:{uid}` | 10 r/min，burst 5 | 令牌桶 |
| L1 | 用户 A 类并发流 | `rl:cc:v1:api_chat:user:{uid}` | **2** | ZSET 并发槽 |
| L1 | 接口全局速率 | `rl:tb:v1:api_chat:global` | 100 QPS，burst 50 | 保护 LLM 网关 |
| L1 | 全站并发流 | `rl:cc:v1:global:global` | 200 | 按 LLM 网关承载 |
| L1 | 登录 IP 速率 | `rl:tb:v1:auth_login:ip:{ip}` | 5 r/min，burst 2 | 防爆破 |
| L2 | 用户日 token | `rl:bg:v1:token:user:{uid}:{yyyymmdd}` | 免费 100k / 专业 1M | 次日零点重置 |
| L2 | 用户日任务数 | `rl:bg:v1:task:user:{uid}:{yyyymmdd}` | 免费 20 / 专业 200 | 按 task 意图计 |

**参数取值依据**：
- 单用户 2 路并发：覆盖"主对话 + 一个后台任务"的正常场景，又阻止批量开窗。
- 全局 200 并发：假设 LLM 网关可承载 300 路，留 1/3 余量。
- 日 token 100k：约等于 50~100 轮普通问答。

### 5.3 用户分档

建议在 `users` 表新增 `rate_limit_tier`（`free` / `pro` / `internal`），默认 `free`。限流策略按档位查表，避免硬编码。若暂不加字段，用配置里的默认档位。

---

## 6. L0：Nginx 边缘限流

### 6.1 关键前提：还原真实客户端 IP

架构中有独立负载均衡，Nginx 的 `$binary_remote_addr` 默认是 **LB 的地址**。不还原会导致**所有用户共用一个限流桶**，一分钟后全员被限。

```nginx
# 按实际 LB 网段填写
set_real_ip_from 10.0.0.0/8;
set_real_ip_from 172.16.0.0/12;
real_ip_header   X-Forwarded-For;
real_ip_recursive on;
```

若 LB 只传 `X-Real-IP`，则改为 `real_ip_header X-Real-IP;`。上线前用 `curl -H 'X-Forwarded-For: 1.2.3.4'` 验证 `$remote_addr` 是否被改写。

### 6.2 完整配置片段

```nginx
# ---- 限流区定义（http 块）----
limit_req_zone  $binary_remote_addr zone=ip_req:10m    rate=30r/m;
limit_req_zone  $binary_remote_addr zone=chat_req:10m  rate=10r/m;
limit_req_zone  $binary_remote_addr zone=login_req:10m rate=5r/m;
limit_conn_zone $binary_remote_addr zone=ip_conn:10m;

limit_req_status  429;
limit_conn_status 429;

upstream lingxi_backend {
    # 两台物理机，各一个端口；uvicorn 的 4 个 worker 共享端口，不要写成 8 个
    server 10.0.0.11:8000 max_fails=3 fail_timeout=10s;
    server 10.0.0.12:8000 max_fails=3 fail_timeout=10s;
    keepalive 64;
}

server {
    listen 80;
    server_name _;

    # 通用限流
    limit_req  zone=ip_req burst=10 nodelay;
    limit_conn ip_conn 20;

    # D 类：探针与文档豁免
    location = /health {
        limit_req  off;
        limit_conn off;
        proxy_pass http://lingxi_backend;
    }

    # F 类：登录防爆破
    location = /api/auth/login {
        limit_req zone=login_req burst=2 nodelay;
        proxy_pass http://lingxi_backend;
    }

    # A 类：SSE 主对话
    location = /api/agent/chat {
        limit_req  zone=chat_req burst=5 nodelay;
        limit_conn ip_conn 20;

        proxy_pass http://lingxi_backend;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;

        # SSE 必需
        proxy_buffering off;
        proxy_cache off;
        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
    }

    location /api/ {
        proxy_pass http://lingxi_backend;
        proxy_http_version 1.1;
        proxy_set_header Connection "";
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_read_timeout 120s;
    }
}
```

### 6.3 注意事项

- `nodelay` 表示 burst 内的请求立即放行，不排队；不想要突发就去掉它（会引入延迟）。
- `limit_conn` 统计的是**当前活跃连接**，对 SSE 才是有效防线；`limit_req` 只在请求建立时计一次。
- 429 响应体由 Nginx 生成，建议自定义 `error_page 429` 返回统一 JSON，便于前端识别。
- 多台 Nginx（如果 LB 后不止一台）时，Nginx 的计数是**各自独立**的，实际配额 = 单机配额 × Nginx 数量。要么接受，要么把 IP 限流下沉到 LB。

---

## 7. L1：应用层分布式限流

### 7.1 为什么必须是 Redis

| 方案 | 8 worker 下是否准确 | 结论 |
|---|---|---|
| 进程内 dict / cachetools | 否，放大 8 倍 | 不可用 |
| MySQL 计数表 | 勉强，行锁竞争严重 | 仅作降级 |
| Nacos（配置中心）节点计数 | 写放大、监听风暴；配置中心不是计数器 | 禁止 |
| **Redis + Lua** | 是，原子、单跳 | 采用 |

### 7.2 键规范

```
rl:tb:v1:{scope}:{dim}:{id}          令牌桶（Hash：tokens / ts）
rl:cc:v1:{scope}:{dim}:{id}          并发槽（ZSET：member=request_id, score=过期时间）
rl:bg:v1:{kind}:{dim}:{id}:{yyyymmdd} 预算计数器（String，INCRBY）
```

- `v1` 为键版本，策略重构时 bump 可让旧键自然过期。
- `scope` 取接口名，`dim` 取 `user` / `ip` / `global`。
- 所有键必须带 TTL，禁止永久键。

### 7.3 令牌桶 Lua（原子限速）

```lua
-- KEYS[1] 桶 key
-- ARGV[1] rate（每秒补充速率） ARGV[2] burst（容量）
-- ARGV[3] now_ms               ARGV[4] cost（本次消耗，默认 1）
-- 返回 {allowed, retry_after_ms}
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

local delta = math.max(0, now - ts) / 1000.0
tokens = math.min(burst, tokens + delta * rate)

if tokens < cost then
  local need_ms = math.ceil((cost - tokens) / rate * 1000)
  return {0, need_ms}
end

redis.call('HMSET', KEYS[1], 'tokens', tokens, 'ts', now)
redis.call('PEXPIRE', KEYS[1], math.ceil(burst / rate * 1000) + 1000)
return {1, 0}
```

> 禁止"先 GET 判断、再 SET 扣减"的两步写法。8 个 worker 并发下必然会超发。

### 7.4 并发槽 Lua（SSE 专用）

```lua
-- KEYS[1] 并发 key
-- ARGV[1] now_ms ARGV[2] ttl_ms ARGV[3] limit ARGV[4] member(request_id)
-- 返回 1 成功 / 0 已满
local now    = tonumber(ARGV[1])
local ttl    = tonumber(ARGV[2])
local limit  = tonumber(ARGV[3])

-- 清理已过期成员：进程被 kill 时不会永久占槽
redis.call('ZREMRANGEBYSCORE', KEYS[1], 0, now)

if redis.call('ZCARD', KEYS[1]) >= limit then
  return 0
end

redis.call('ZADD', KEYS[1], now + ttl, ARGV[4])
redis.call('PEXPIRE', KEYS[1], ttl + 1000)
return 1
```

释放时 `ZREM key member`。

**为什么不用 `INCR` / `DECR`**：进程被 `kill -9` 时 `DECR` 永远不会执行，用户会被永久锁死在"并发已满"。ZSET 的 score 是过期时间，崩溃后由下一次 acquire 自动清理，是自愈的。

### 7.5 代码结构

新增 `core/rate_limit.py`：

```python
"""分布式限流（令牌桶 + 并发槽）。"""
from __future__ import annotations

import asyncio
import math
import time
import uuid
from dataclasses import dataclass
from typing import Optional

import redis.asyncio as aioredis
from fastapi import Depends, HTTPException, status

from core.config import settings
from core.observability_ext import metrics  # 按项目实际 metrics 导入调整
from utils.auth import get_current_user

# _TOKEN_BUCKET_LUA / _SLOT_ACQUIRE_LUA 见 §7.3 / §7.4


class _RedisHolder:
    def __init__(self) -> None:
        self.client: Optional[aioredis.Redis] = None
        self._token = None
        self._slot = None

    async def init(self) -> None:
        if not settings.rate_limit_enabled:
            return
        self.client = aioredis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            socket_timeout=settings.rate_limit_redis_timeout,
            socket_connect_timeout=settings.rate_limit_redis_timeout,
            health_check_interval=30,
        )
        self._token = self.client.register_script(_TOKEN_BUCKET_LUA)
        self._slot = self.client.register_script(_SLOT_ACQUIRE_LUA)

    async def close(self) -> None:
        if self.client is not None:
            await self.client.aclose()


holder = _RedisHolder()


@dataclass
class Slot:
    key: str
    member: str

    async def release(self) -> None:
        if holder.client is None or not self.member:
            return
        try:
            await holder.client.zrem(self.key, self.member)
        except Exception:
            pass


async def try_acquire(key: str, rate: float, burst: int, cost: int = 1):
    """返回 (allowed, retry_after_ms)。Redis 异常一律 fail-open。"""
    if holder.client is None:
        return True, 0
    try:
        allowed, need_ms = await holder._token(
            keys=[key], args=[rate, burst, int(time.time() * 1000), cost]
        )
        return bool(allowed), int(need_ms)
    except Exception:
        metrics.incr("ratelimit.redis_error")
        return True, 0


async def acquire_slot(key: str, limit: int, ttl_ms: int) -> Optional[Slot]:
    if holder.client is None:
        return Slot(key, "")
    member = uuid.uuid4().hex
    try:
        ok = await holder._slot(
            keys=[key], args=[int(time.time() * 1000), ttl_ms, limit, member]
        )
        return Slot(key, member) if ok else None
    except Exception:
        metrics.incr("ratelimit.redis_error")
        return Slot(key, "")


def rate_limit(scope: str, dim: str = "user"):
    """FastAPI 依赖工厂：认证后执行，超限抛 429。"""

    async def _dep(current_user=Depends(get_current_user)) -> None:
        policy = await get_policy(scope)          # 见 §7.7，本地缓存 30s
        if policy is None or not policy.enabled:
            return
        ident = current_user.id if dim == "user" else "global"
        key = f"rl:tb:v1:{scope}:{dim}:{ident}"
        allowed, need_ms = await try_acquire(key, policy.rate, policy.burst)
        if not allowed:
            retry = max(1, math.ceil(need_ms / 1000))
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={
                    "code": "RATE_LIMITED",
                    "scope": scope,
                    "retry_after": retry,
                },
                headers={"Retry-After": str(retry)},
            )

    return _dep
```

> `Depends(get_current_user)` 会被 FastAPI 按请求缓存，端点自己也声明该依赖时不会重复查库。

### 7.6 SSE 并发槽的生命周期（最容易写错的地方）

**不能**把并发槽做成 `Depends` 并在依赖里 `finally` 释放：依赖的 teardown 在函数返回 `StreamingResponse` 的**那一刻**就执行了，此时流还没开始消费。

正确做法是手工获取、在生成器的 `finally` 释放：

```python
# api/routes/agent.py
@router.post("/chat")
async def agent_chat(
    chat_request: AgentChatRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _rl=Depends(rate_limit("api_chat")),          # 速率限流
):
    slot = await acquire_slot(
        f"rl:cc:v1:api_chat:user:{current_user.id}",
        limit=policy.max_concurrent,
        ttl_ms=settings.agent_resume_timeout_seconds * 1000 + 60_000,
    )
    if slot is None:
        raise HTTPException(
            status_code=429,
            detail={"code": "CONCURRENCY_LIMITED", "retry_after": 5},
            headers={"Retry-After": "5"},
        )

    async def event_generator():
        try:
            ...  # 原有队列消费逻辑，保持不变
        finally:
            # 客户端断开时 task 会被 cancel，必须 shield 保证 release 完成
            release_task = asyncio.create_task(slot.release())
            try:
                await asyncio.shield(release_task)
            except asyncio.CancelledError:
                pass

    return StreamingResponse(event_generator(), ...)
```

**为什么需要 `shield`**：客户端断开时，`agent.py:301-307` 会 `task.cancel()`，`finally` 里的 `await` 会再次抛出 `CancelledError`，导致 `ZREM` 没发出去。`shield` 让内部的释放任务继续跑完。

`ttl_ms` 必须大于最长单次请求时长（恢复轮 300s），否则长任务会被自己的 TTL 提前清掉，并发数失真。

### 7.7 阈值热更新（Nacos 的正确用法）

**Nacos 只存配置，不存计数。**

配置位置（与全站配置统一，详见 `docs/nacos_config_management_design.md` §5.1）：
namespace `dev`/`test`/`prod` → group `LINGXI_AGENT` → dataId `lingxi-agent-ratelimit.yaml`：

```yaml
policies:
  api_chat:
    enabled: true
    rate: 0.1667
    burst: 5
    max_concurrent: 2
```

应用侧：

1. 启动时由 `core/nacos_config.py::bootstrap()` 拉取全量策略，写入进程内缓存（8 worker 各拉一次）。
2. `start_watcher()` 对该 dataId 注册监听，变更时刷新缓存（v1 客户端回调在独立线程执行，回调内只做解析 + 校验 + 赋值）。
3. 请求路径**只读本地缓存**，绝不每次请求访问 Nacos。
4. 本地缓存设 `rate_limit_policy_cache_ttl`（默认 30s）兜底 TTL，监听丢失也能最终一致。
5. Nacos 不可用时使用本地默认值（`core/config.py` 内置），**保证可启动**；运行期 Nacos 不可达则保持当前策略不变。

> `rate` 单位统一为 **每秒补充数**。10 r/min 写作 `0.1667`。文档与配置里凡出现 `r/m` 都只是展示单位，落库必须是每秒。

> **策略内容必须整体校验后再生效**：YAML 解析失败 / 类型非法 / 出现未定义键时，整体放弃本次刷新、保留旧策略并告警，不允许出现「部分策略更新」的中间态（与 `docs/nacos_config_management_design.md` §8.2 同一原则）。

### 7.8 接入点清单

| 文件 | 改动 |
|---|---|
| `core/rate_limit.py` | 新增，见 §7.5 |
| `core/config.py` | 新增 `rate_limit_*` / `redis_*` 配置项 |
| `core/nacos_config.py` | 策略由配置中心统一加载（`docs/nacos_config_management_design.md` §8.1），本模块只消费其缓存 |
| `app/main.py` lifespan | 启动时 `await holder.init()`，关闭时 `await holder.close()` |
| `api/routes/agent.py:157` | 增加 `_rl=Depends(rate_limit("api_chat"))` + 并发槽 |
| `api/routes/conversation.py` | `/conversations/chat` 同样处理 |
| `api/routes/auth.py` | 登录加 IP 维度限流 |
| `api/routes/file_process.py` | B 类配额 |
| Nginx | 见 §6.2 |

> `get_current_user` 会查一次库。若限流依赖排在认证之前会导致未认证请求也能计数，必须放在认证之后。

---

## 8. L2：成本预算（token 配额）

### 8.1 为什么要单独一层

限请求数挡不住"一次任务烧 20 次 LLM"。成本必须按 token 封顶。

### 8.2 设计

- 计数键：`rl:bg:v1:token:user:{uid}:{yyyymmdd}`，`INCRBY` 累加，TTL 到次日 00:05（留 5 分钟缓冲）。
- 数据来源：LLM 响应的 `usage.total_tokens`。流式场景在最后一个 chunk 或 `response_metadata` 里取；取不到时按 `字符数 × 0.6` 估算并打点标记 `estimated=true`。
- 预算检查时机：**请求开始时预检**（已用 ≥ 配额 → 拒绝），**请求结束时累加**。
- 超限策略（可配）：
  - `reject`：直接 429，提示"今日额度已用完"。
  - `downgrade`：强制切换小模型（如 `qwen-turbo`），并打点。
  - `warn`：只告警不拦截（灰度期用）。

### 8.3 与语义缓存的关系

命中语义缓存不消耗 token，**不应计入预算**。累加点必须放在真实 LLM 调用返回之后，不能放在接口入口。

---

## 9. 错误契约与豁免

### 9.1 429 响应格式

```json
{
  "detail": {
    "code": "RATE_LIMITED",
    "scope": "api_chat",
    "retry_after": 6
  }
}
```

响应头：`Retry-After: 6`。

### 9.2 豁免与特殊配额

| 路径 | 处理 | 理由 |
|---|---|---|
| `/health`、`/docs`、`/openapi.json` | 完全豁免 | 探针、文档 |
| `/api/approval/*` | 豁免或单独高配额 | 审批在途，限流会导致流程死锁 |
| 恢复轮 `/api/agent/chat`（带 resume） | 单独配额 | 用户已等待，不应再被拒 |
| `/uploads/*` | 走 Nginx 静态，不进应用限流 | 静态资源 |

**恢复轮识别**：请求体含 `approval_resume` / `clarify_resume`，或走独立 resume 接口时，改用 `rl:tb:v1:api_resume:user:{uid}`（配额可设为普通轮的 3 倍）。

### 9.3 前端改造要求

前端当前是 `fetch` + `ReadableStream` 直接读流。必须补 429 分支：

```ts
const resp = await fetch("/api/agent/chat", { ... });
if (resp.status === 429) {
  const body = await resp.json();
  const retry = body?.detail?.retry_after ?? 5;
  // 展示"请求过于频繁，请 N 秒后重试"
  return;
}
// 原有流读取逻辑
```

若不加此分支，429 的 JSON 会被当成 SSE 帧解析，前端表现为"无响应"或解析报错。

---

## 10. 降级与容灾

| 故障 | 行为 | 依据 |
|---|---|---|
| Redis 连接失败 / 超时 | **fail-open**：放行 + `ratelimit.redis_error` 打点 + 告警 | 限流不是安全边界，L0 仍在 |
| Redis 主从切换 | Sentinel 自动切换，客户端重连；切换窗口内 fail-open | 可用性优先 |
| Nacos 不可用 | 启动期用本地默认策略；运行期保持当前策略不变 | 配置缺失不应阻断启动 |
| 限流脚本异常 | 捕获后放行，记录 trace_id | 同上 |
| L2 预算读取失败 | **fail-closed**（拒绝并提示） | 成本不可超支 |

**为什么 L1 fail-open、L2 fail-closed**：L1 是资源保护，故障时"少保护"优于"全站不可用"；L2 是钱，超支不可逆。

建议加一个熔断开关 `rate_limit_fail_open`，默认 true，紧急时可切 false 强制拒绝。

---

## 11. Redis 部署拓扑（2 台物理机）

```
主机 A（10.0.0.11）                      主机 B（10.0.0.12）
┌────────────────────────────┐          ┌────────────────────────────┐
│ redis-master    :6379      │──异步复制─▶│ redis-slave     :6379      │
│ sentinel-1      :26379     │          │ sentinel-3      :26379     │
│ sentinel-2      :26380     │          │                            │
│ 4 × uvicorn     :8000      │          │ 4 × uvicorn     :8000      │
└────────────────────────────┘          └────────────────────────────┘
```

- 3 个 Sentinel 分布为 A:2、B:1，满足 quorum=2 且容忍单机故障。
- 应用通过 Sentinel 发现主节点，连接串用 `redis+sentinel://` 或 `Sentinel` 客户端封装。
- Redis 不持久化限流数据（`appendonly no`、`save ""`），重启即清零——限流计数丢失可接受。

关键配置：

```conf
# redis.conf
maxmemory 512mb
maxmemory-policy allkeys-lru
appendonly no
save ""
tcp-keepalive 60
timeout 0
```

> **不要用 `noeviction`**：内存打满后写入失败会退化成 fail-open，等于限流失效。用 `allkeys-lru` 并给足内存（限流键极小，10 万用户约几十 MB）。

按实际压测结果调整 `maxmemory`，并在监控里对 `used_memory / maxmemory > 0.7` 告警。

---

## 12. 可观测性

### 12.1 指标

沿用 `agent/observability.py::metrics`，新增前缀 `ratelimit.*`：

| 指标 | 类型 | 标签 | 用途 |
|---|---|---|---|
| `ratelimit.rejected` | counter | scope / reason / dim | 拒绝量分析 |
| `ratelimit.inflight` | gauge | scope | 当前并发流数 |
| `ratelimit.redis_error` | counter | - | Redis 健康度 |
| `ratelimit.redis_latency` | histogram | - | 脚本耗时 |
| `llm.tokens` | counter | tier / model | 成本归因 |
| `ratelimit.policy_reload` | counter | source(zk/local) | 热更新是否生效 |

### 12.2 日志

拒绝日志必须包含：`trace_id`、`user_id`、`scope`、`key`、`limit`、`current`、`retry_after`。

> 遵循项目既有约定：日志里禁止打印完整 token / 密码；用户标识用 `username`，不要用手机号。

### 12.3 告警阈值

| 条件 | 级别 | 动作 |
|---|---|---|
| `ratelimit.rejected` 5 分钟内 > 总请求 5% | P2 | 排查是否阈值过紧或遭刷 |
| `ratelimit.redis_error` > 0 持续 1 分钟 | P1 | Redis 故障，检查 Sentinel |
| `ratelimit.inflight` 持续 > 全局上限 80% | P2 | 扩容或降级 |
| Redis `used_memory` > 70% maxmemory | P2 | 扩容 |

---

## 13. 压测与容量验证

### 13.1 必测场景

| # | 场景 | 工具 | 通过标准 |
|---|---|---|---|
| 1 | 单用户并发 20 路 SSE | k6 / locust | 放行 2 路，其余 429 |
| 2 | 单用户 60 r/min | k6 | 放行约 10，其余 429 |
| 3 | 1000 IP × 10 r/s | k6 | 总放行 ≈ 配置值，不随 8 worker 放大 |
| 4 | Redis 主节点宕机 | 手动 kill | 业务可用，`ratelimit.redis_error` 上升 |
| 5 | 审批中触发限流 | 手工 | 恢复请求不被拒，流程可完成 |
| 6 | 客户端中途断流 | 手工 | 并发槽 60s 内回落 |
| 7 | Nacos 改阈值 | 手工 | 30s 内生效，无需重启；8 worker 的 `/health?detailed` 中 `config_md5` 一致 |

### 13.2 验证"集中式生效"的方法

分别用 **1 worker** 和 **8 worker** 跑同一压测脚本，放行总数应基本一致（误差 < 5%）。若 8 worker 明显更高，说明限流退化成了进程内计数。

### 13.3 容量公式

```
单机可承载 SSE 并发 ≈ min(
    worker 数 × 每 worker 事件循环可承载连接数,
    LLM 网关并发上限 / 主机数
)
```

按当前 4 worker / 主机，建议先按 **单机 50 路 SSE** 设定，压测后修正。

---

## 14. 灰度与回滚

### 14.1 灰度步骤

1. **观察模式**（1 周）：`rate_limit_enabled=true` 但 `rate_limit_dry_run=true`，只打点不拒绝。收集真实分布，校准阈值。
2. **Nginx 上线**（1 天）：先只开 `limit_conn`（防囤积），再开 `limit_req`。
3. **单接口灰度**：仅 `/api/agent/chat` 开启拒绝，观察 429 率与投诉。
4. **全量**：其余接口按 A→B→C 顺序开启。
5. **L2 预算**：先 `warn`，两周后切 `reject`。

### 14.2 回滚

| 层级 | 回滚方式 | 生效时间 |
|---|---|---|
| L0 | Nginx `limit_req off` + reload | 秒级 |
| L1 | Nacos 策略置 `enabled=false`（或回滚到历史版本） | 30s |
| L1 全局 | `rate_limit_enabled=false` + 重启 | 分钟级 |
| L2 | 超限策略切 `warn` | 30s |

所有开关必须有默认值且默认可关闭，保证"关掉即回到改造前行为"。

---

## 15. 配置项清单（`core/config.py` 新增）

```python
# ---- 限流（§RL）----
rate_limit_enabled: bool = False          # 总开关，默认关闭=零行为变化
rate_limit_dry_run: bool = True           # 只打点不拒绝（灰度期）
rate_limit_fail_open: bool = True         # Redis 故障时放行

redis_url: str = "redis://10.0.0.11:6379/0"
redis_sentinel_nodes: str = "10.0.0.11:26379,10.0.0.11:26380,10.0.0.12:26379"
redis_master_name: str = "lingxi-master"
rate_limit_redis_timeout: float = 0.05    # 单次脚本超时（秒），必须远小于接口超时

rate_limit_default_tier: str = "free"
rate_limit_policy_cache_ttl: int = 30     # 本地策略缓存兜底 TTL（秒）
rate_limit_nacos_data_id: str = "lingxi-agent-ratelimit.yaml"  # Nacos 策略配置（§7.7）

# 默认策略（Nacos 不可用时兜底）
rate_limit_api_chat_rate: float = 0.1667  # 10 r/min
rate_limit_api_chat_burst: int = 5
rate_limit_api_chat_concurrent: int = 2
rate_limit_global_concurrent: int = 200

rate_limit_daily_token_free: int = 100_000
rate_limit_daily_token_pro: int = 1_000_000
rate_limit_budget_mode: str = "warn"      # warn | reject | downgrade
```

> `rate_limit_enabled` 默认 `False` 是刻意的：与项目既有风格一致（如 `parent_child_enabled`），保证合并后行为不变，由配置逐台打开。

---

## 16. 验收清单

- [ ] 8 worker 下放行总量与 1 worker 一致（±5%）
- [ ] 单用户并发超限返回 429 JSON，`Retry-After` 正确
- [ ] 流已开始后不再出现 429（拒绝全部发生在流建立前）
- [ ] 客户端断流后并发槽 60s 内回落
- [ ] 进程 `kill -9` 后并发槽自动过期，用户不被永久锁死
- [ ] Redis 宕机业务可用，指标有 `ratelimit.redis_error`
- [ ] Nacos 改阈值 30s 内生效，8 worker 全部生效（`config_md5` 一致）
- [ ] 审批/追问恢复链路不被限流
- [ ] `/health` 探针不被限流
- [ ] 前端 429 分支已适配，提示可读
- [ ] 观察模式运行一周，429 率 < 1%

---

## 17. 附录：待确认事项

1. **LB 类型**：LVS / F5 / 云 LB？决定 `real_ip` 配置与 XFF 是否可信。
2. **LLM 网关承载上限**：决定全局并发与 QPS 基线。
3. **是否多租户**：若未来引入 `org_id`，键维度需预留 `org`。
4. **用户档位来源**：新增 `rate_limit_tier` 字段，还是配置默认档。
5. **Nginx 台数**：若 LB 后多台 Nginx，IP 限流配额需按台数折算。

---

## 18. 变更记录

| 日期 | 版本 | 变更 |
|---|---|---|
| 2026-12-01 | v1.0 | 初稿：三层架构、Redis 方案、SSE 并发槽、ZK 配置下发 |
| 2026-12-04 | v1.1 | 配置中心由 ZooKeeper 改为 Nacos（§7.7 及全文 ZK 表述同步替换）；策略 dataId 独立为 `lingxi-agent-ratelimit.yaml` |
