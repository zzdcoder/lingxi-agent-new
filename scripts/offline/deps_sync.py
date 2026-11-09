#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
依赖增量同步 / 校验（面向「内网私有源 + 多环境」场景）

解决的问题：requirements 变了，怎么让开发机 / 测试 / 生产都以最小代价对齐到同一份依赖，
并且**不联网、不重复安装、并发安全、可回滚**。

两种用法（强烈建议用第一种）
---------------------------
1) 部署期安装（推荐）
   在部署脚本 / CI / Dockerfile 里执行：
       python scripts/offline/deps_sync.py
   逻辑：lock 文件 hash 变了才装；装完记录「lock hash + pip freeze 快照」；
        下次没变就是空转（<1s）。

2) 启动期只校验（推荐）
   在 run.py 启动前 / 服务启动钩子里执行：
       python scripts/offline/deps_sync.py --check
   逻辑：比对 lock hash 与已装快照，不一致 → 打印差异并 **exit 2**，
        让启动直接失败（fail-fast），而不是带着错误依赖跑起来。
   ⚠️ 不做「启动时自动安装」：多 worker 会并发装同一个 venv、装到一半服务已在接流量、
      装失败无法回滚、packaging 会污染运行时。详见 docs/internal_pypi_guide.md §5。

参数
----
--lock         依赖文件（默认 requirements.lock.txt，找不到则 requirements.txt）
--index-url    内网源，默认读环境变量 DEPS_INDEX_URL / PIP_INDEX_URL
--trusted-host http 源需要，默认读 DEPS_TRUSTED_HOST
--venv         目标虚拟环境（默认：当前解释器所在的 venv）
--check        只校验不安装
--dry-run      只报告「会安装什么」，不动环境
--force        无视 hash 强制重装
--state        状态文件路径（默认 <项目根>/.deps/state.json）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATE = ROOT / ".deps" / "state.json"
LOCK_CANDIDATES = ["requirements.lock.txt", "requirements.txt"]

EXIT_OK = 0
EXIT_OUT_OF_SYNC = 2   # 与 --check 约定：不同步（不是错误，是要人去处理）
EXIT_ERROR = 1


def log(msg: str) -> None:
    print(f"[deps] {msg}", flush=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def file_lock(path: Path, timeout: float = 900.0):
    """
    跨进程互斥。多 worker / 并发部署脚本同时进来时，只有一个真正执行安装。

    为什么必须要有：两个进程同时 pip install 到同一个 venv，会互相删除/覆盖
    正在被另一个进程使用的 .dist-info 和二进制文件，症状是「随机 import 失败」，
    而且重跑一次就好了 —— 属于最难查的那类问题。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a+b")
    if f.tell() == 0:
        f.write(b"0")
        f.flush()
    deadline = time.time() + timeout
    locked = False
    try:
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.time() > deadline:
                    raise SystemExit(
                        f"等待依赖锁超时（{timeout:.0f}s）：{path}\n"
                        "可能有另一个安装进程卡住了，检查后删除锁文件重试。")
                log("另一个进程正在同步依赖，等待中…")
                time.sleep(2)
        yield
    finally:
        if locked:
            try:
                if os.name == "nt":
                    import msvcrt
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        f.close()


def venv_python(venv: Path | None) -> Path:
    if venv is None:
        return Path(sys.executable)
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def pip_freeze(py: Path) -> str:
    p = subprocess.run([str(py), "-m", "pip", "freeze", "--disable-pip-version-check"],
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                       encoding="utf-8", errors="replace")
    return p.stdout or ""


def load_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_lock(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise SystemExit(f"依赖文件不存在：{p}")
        return p
    for name in LOCK_CANDIDATES:
        for base in (ROOT / "scripts" / "offline", ROOT):
            if (base / name).exists():
                return base / name
    raise SystemExit("找不到 requirements.lock.txt / requirements.txt")


def diff_summary(old: str, new: str) -> list[str]:
    """给人类看的差异：只列增删，不列格式变化。"""
    def norm(text: str) -> set[str]:
        out = set()
        for line in text.splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                out.add(s.split(";")[0].strip().lower())
        return out
    a, b = norm(old), norm(new)
    added, removed = sorted(b - a), sorted(a - b)
    lines = []
    if added:
        lines.append("  + " + "、".join(added[:25]) + ("…" if len(added) > 25 else ""))
    if removed:
        lines.append("  - " + "、".join(removed[:25]) + ("…" if len(removed) > 25 else ""))
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description="依赖增量同步（内网私有源）")
    ap.add_argument("--lock")
    ap.add_argument("--index-url", default=os.getenv("DEPS_INDEX_URL") or os.getenv("PIP_INDEX_URL"))
    ap.add_argument("--trusted-host", default=os.getenv("DEPS_TRUSTED_HOST", ""))
    ap.add_argument("--venv")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--state", default=str(DEFAULT_STATE))
    ap.add_argument("--require-hashes", action="store_true",
                    help="生产建议开启（lock 需带 --hash）")
    args = ap.parse_args()

    lock = resolve_lock(args.lock)
    py = venv_python(Path(args.venv) if args.venv else None)
    state_path = Path(args.state)
    lock_hash = sha256_file(lock)
    lock_text = lock.read_text(encoding="utf-8", errors="replace")

    state = load_state(state_path)
    installed_freeze = pip_freeze(py)
    freeze_hash = sha256_text(installed_freeze)

    lock_changed = state.get("lock_sha256") != lock_hash
    env_drifted = bool(state.get("freeze_sha256")) and state["freeze_sha256"] != freeze_hash

    log(f"解释器：{py}")
    log(f"依赖文件：{lock.name}  sha256={lock_hash[:12]}…")
    log(f"状态文件：{state_path}")

    if not lock_changed and not env_drifted and not args.force:
        log("✓ 依赖无需变更（lock 未变化，环境快照一致）")
        return EXIT_OK

    # 环境漂移：有人在 venv 里手动装/删了包 → 明确报出来，别静默重装掩盖问题
    if env_drifted and not lock_changed:
        log("⚠️ lock 未变，但当前环境与上次安装后的快照不一致（有人手动改过 venv？）")
        for line in diff_summary(state.get("freeze_snapshot", ""), installed_freeze):
            log(line)

    if lock_changed:
        log("依赖文件已变化：" + ("（首次同步）" if not state else ""))
        if state.get("lock_snapshot"):
            for line in diff_summary(state["lock_snapshot"], lock_text):
                log(line)

    if args.check:
        log("✗ 结论：不同步。请执行 python scripts/offline/deps_sync.py 完成安装后重启。")
        return EXIT_OUT_OF_SYNC

    if not args.index_url:
        log("⚠️ 未指定 --index-url / DEPS_INDEX_URL：将使用 pip 默认源（内网会失败）")

    cmd = [str(py), "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
           "--retries", "2", "--timeout", "20", "-r", str(lock)]
    if args.index_url:
        cmd += ["--index-url", args.index_url]
    if args.trusted_host:
        cmd += ["--trusted-host", args.trusted_host]
    if args.require_hashes:
        cmd.append("--require-hashes")
    if args.dry_run:
        cmd.append("--dry-run")
        log("dry-run：只报告将安装的内容")

    with file_lock(state_path.with_suffix(".lock")):
        # 拿到锁后要重新判一次：可能前一个进程已经把依赖装完了
        state = load_state(state_path)
        if not args.force and state.get("lock_sha256") == lock_hash and not args.dry_run:
            log("✓ 其他进程已完成同步，跳过")
            return EXIT_OK

        log("$ " + " ".join(cmd))
        started = time.time()
        rc = subprocess.call(cmd)
        elapsed = time.time() - started

        if rc != 0:
            log(f"✗ pip 安装失败（{rc}），环境可能处于半安装状态。")
            log("  建议：修好网络/源后重跑本脚本；必要时 pip install -r 全量重装一遍。")
            return EXIT_ERROR

        if args.dry_run:
            log("dry-run 结束，未修改环境")
            return EXIT_OK

        snapshot = pip_freeze(py)
        save_state(state_path, {
            "lock_file": str(lock),
            "lock_sha256": lock_hash,
            "lock_snapshot": lock_text,
            "freeze_sha256": sha256_text(snapshot),
            "freeze_snapshot": snapshot,
            "installed_at": datetime.now().isoformat(timespec="seconds"),
            "duration_seconds": round(elapsed, 1),
            "python": sys.version.split()[0],
            "index_url": args.index_url or "",
        })
        log(f"✓ 同步完成，耗时 {elapsed:.1f}s")

    # 安装后一致性自检：版本冲突在这里暴露，比运行时崩好
    p = subprocess.run([str(py), "-m", "pip", "check"], capture_output=True, text=True)
    if p.returncode != 0:
        log("⚠️ pip check 报冲突：")
        log((p.stdout or p.stderr).strip())
    else:
        log("✓ pip check 通过")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
