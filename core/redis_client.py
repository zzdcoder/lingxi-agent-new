"""
Redis（Sentinel 模式）异步客户端 —— 设计文档 §39 配套

本期接入范围：**连接 + 健康检查**。不迁移验证码、不提前接入限流；
业务侧通过 `get_redis()` 取用同一个客户端，后续再逐步迁移。

要点：
1. 走 `redis.asyncio.sentinel.Sentinel`，从 master 名拿到主节点连接，与项目
   asyncio 事件循环完全兼容；
2. 连接参数全部来自 `settings`（口令只能来自环境变量）；
3. 任何失败都**降级为未连接状态**，绝不阻断应用启动；
4. 进程内单例，避免每请求建池。
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Optional

from redis.asyncio import Redis
from redis.asyncio.sentinel import Sentinel

from core.config import settings

logger = logging.getLogger(__name__)

_client: Optional[Redis] = None
_sentinel: Optional[Sentinel] = None
_connected = False
_lock: Optional[asyncio.Lock] = None


def _get_lock() -> asyncio.Lock:
    """惰性创建锁：避免模块导入期绑定事件循环。"""
    global _lock
    if _lock is None:
        _lock = asyncio.Lock()
    return _lock


def _connect_timeout_seconds() -> float:
    return max(settings.redis_commands_timeout_ms, 1) / 1000.0


def _command_timeout_seconds() -> float:
    return max(settings.redis_command_timeout_ms, 1) / 1000.0


def _target_desc(mode: str) -> str:
    """日志/快照用的人类可读目标描述（绝不包含口令）。"""
    if mode == "sentinel":
        nodes = ",".join(f"{h}:{p}" for h, p in settings.redis_sentinel_node_list)
        return f"master={settings.redis_sentinel_master} nodes={nodes}"
    return f"{settings.redis_host}:{settings.redis_port}"


def _build_sentinel_client() -> tuple[Redis, Sentinel]:
    """构造 Sentinel 主节点客户端；节点为空时抛 ValueError。"""
    nodes = settings.redis_sentinel_node_list
    if not nodes:
        raise ValueError("未配置有效的 Sentinel 节点")

    sentinel_kwargs: Dict[str, Any] = {
        "socket_connect_timeout": _connect_timeout_seconds(),
        "socket_timeout": _connect_timeout_seconds(),
    }
    if settings.redis_sentinel_password:
        sentinel_kwargs["password"] = settings.redis_sentinel_password

    sentinel = Sentinel(
        nodes,
        sentinel_kwargs=sentinel_kwargs,
        password=settings.redis_password or None,
        db=settings.redis_database,
        socket_connect_timeout=_connect_timeout_seconds(),
        socket_timeout=_command_timeout_seconds(),
        max_connections=settings.redis_max_connections,
    )
    return sentinel.master_for(settings.redis_sentinel_master), sentinel


def _build_standalone_client() -> Redis:
    """构造单机客户端（host/port 直连）。"""
    return Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        password=settings.redis_password or None,
        db=settings.redis_database,
        socket_connect_timeout=_connect_timeout_seconds(),
        socket_timeout=_command_timeout_seconds(),
        max_connections=settings.redis_max_connections,
    )


async def init_redis() -> bool:
    """
    建立 Redis 连接并 PING 校验（standalone / sentinel 二选一）。

    :return: 是否连接成功；未启用 / 失败均返回 False（降级运行）。
    """
    global _client, _sentinel, _connected

    if not settings.redis_enabled:
        return False

    async with _get_lock():
        if _client is not None:
            return _connected

        mode = (settings.redis_mode or "standalone").strip().lower()
        try:
            if mode == "sentinel":
                client, sentinel = _build_sentinel_client()
            else:
                client, sentinel = _build_standalone_client(), None
            await asyncio.wait_for(client.ping(), timeout=_connect_timeout_seconds())
        except Exception as exc:
            _client = None
            _sentinel = None
            _connected = False
            logger.warning(
                "[Redis] 连接失败（降级为未连接，不影响启动）mode=%s target=%s: %s",
                mode, _target_desc(mode), str(exc)[:200],
            )
            return False

        _sentinel = sentinel
        _client = client
        _connected = True
        logger.info(
            "[Redis] 连接初始化完成 mode=%s target=%s db=%s",
            mode, _target_desc(mode), settings.redis_database,
        )
        return True


def get_redis() -> Optional[Redis]:
    """取用进程内 Redis 客户端（未初始化或已降级时返回 None，调用方需判空）。"""
    return _client


async def ping_redis() -> bool:
    """健康巡检：PING 主节点；未初始化时先尝试建连。"""
    global _connected

    if not settings.redis_enabled:
        return False
    if _client is None:
        return await init_redis()

    try:
        await asyncio.wait_for(_client.ping(), timeout=_connect_timeout_seconds())
        _connected = True
        return True
    except Exception as exc:
        _connected = False
        logger.warning("[Redis] PING 失败: %s", str(exc)[:200])
        return False


async def close_redis() -> None:
    """关闭连接池（进程退出时调用；异常不阻塞退出）。"""
    global _client, _sentinel, _connected

    client = _client
    _client = None
    _sentinel = None
    _connected = False
    if client is None:
        return

    try:
        await asyncio.wait_for(
            client.aclose(),
            timeout=max(settings.redis_shutdown_timeout_ms, 1) / 1000.0,
        )
    except Exception as exc:
        logger.warning("[Redis] 关闭连接异常: %s", str(exc)[:200])


def snapshot() -> Dict[str, Any]:
    """健康巡检只读快照（不发起网络请求、不返回任何口令）。"""
    mode = (settings.redis_mode or "standalone").strip().lower()
    return {
        "enabled": settings.redis_enabled,
        "connected": _connected,
        "mode": mode,
        "host": settings.redis_host,
        "port": settings.redis_port,
        "master": settings.redis_sentinel_master,
        "database": settings.redis_database,
        "nodes": settings.redis_sentinel_nodes,
    }
