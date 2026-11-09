#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
离线依赖包构建器（在【联网】机器上执行，产物整体拷进内网）

作用：把「pip 包 + 本地模型 + 容器镜像 + 锁文件」打包成一个自包含目录，
内网机器上零外网即可完成安装。

用法
----
# 1) 最省事：中转机与内网机器「同 OS / 同架构 / 同 Python 小版本」→ 不传平台参数
python scripts/offline/build_bundle.py --out dist/offline-bundle

# 2) 跨平台（比如你在 Windows 开发、内网上线在 Linux x86_64 + Python 3.11）
#    纯 Python 包通用，但 torch / greenlet / cryptography 等二进制包必须和目标机一致，
#    所以必须显式声明目标平台，且只能走「只下 wheel」模式：
python scripts/offline/build_bundle.py --out dist/offline-bundle \
    --platform manylinux2014_x86_64 --python-version 3.11 --abi cp311

# 3) 不要模型 / 不要镜像
python scripts/offline/build_bundle.py --skip-model --skip-docker

参数说明
--------
--lock        锁文件（默认 scripts/offline/requirements.lock.txt，由 pip freeze 生成）
--platform    目标平台，如 win_amd64 / manylinux2014_x86_64 / macosx_11_0_arm64
--python-version 目标 Python 版本，如 3.11 / 3.13
--abi         目标 ABI，如 cp311（不传时由 pip 自行推断）
--skip-model  跳过 bge-reranker-base 模型下载/拷贝
--skip-docker 跳过 docker save

⚠️ 关键约束：requirements.txt 里有 8 个包没锁版本（pypdf / sentence-transformers /
   numpy / pydantic-settings / python-docx / modelscope / apscheduler / langfuse 区间），
   直接拿它下 wheel 会导致「联网机解一套、内网机解另一套」。本脚本只认 lock 文件。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCK = ROOT / "scripts" / "offline" / "requirements.lock.txt"
INSTALLER = ROOT / "scripts" / "offline" / "install_bundle.py"

# torch==2.6.0+cpu 这种 local-version 只存在于 PyTorch 官方 CPU 源，PyPI 上没有
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

# 本项目 Langfuse 自托管所需的镜像（见 deploy/langfuse/docker-compose.yml）
LANGFUSE_IMAGES = [
    "docker.langfuse.com/langfuse/langfuse:4",
    "docker.langfuse.com/langfuse/langfuse-worker:4",
    "postgres:16",
    "clickhouse/clickhouse-server:24.3",
    "redis:7",
    "minio/minio",
]


def log(msg: str) -> None:
    print(f"[build] {msg}", flush=True)


def run(cmd: list[str], allow_fail: bool = False) -> int:
    log("$ " + " ".join(cmd))
    rc = subprocess.call(cmd)
    if rc != 0 and not allow_fail:
        raise SystemExit(f"命令失败（{rc}）：{' '.join(cmd)}")
    return rc


def run_capture(cmd: list[str]) -> tuple[int, str]:
    """跑命令并把输出攒下来（pip 的失败原因只在输出里，不能继承 stdio）。"""
    log("$ " + " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       encoding="utf-8", errors="replace")
    if p.stdout:
        print(p.stdout, flush=True)
    return p.returncode, p.stdout or ""


# 环境类失败的特征串——命中就说明是「网络/代理不通」，跟包本身无关，
# 这种情况如果继续退回 sdist 模式只会再报一次一样的错，纯属误导。
NETWORK_HINTS = (
    "ProxyError", "Cannot connect to proxy", "Tunnel connection failed",
    "ConnectionError", "Connection refused", "ConnectionResetError",
    "ReadTimeoutError", "Temporary failure in name resolution",
    "Failed to establish a new connection", "SSL: CERTIFICATE_VERIFY_FAILED",
    "NewConnectionError", "Max retries exceeded",
)


def looks_like_network_error(text: str) -> bool:
    return any(h in text for h in NETWORK_HINTS)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_wheels(lock: Path, dest: Path, args) -> dict:
    """下载 wheel 到 dest；严格模式失败时回退允许 sdist（仅限本机平台）。"""
    dest.mkdir(parents=True, exist_ok=True)
    base = [
        sys.executable, "-m", "pip", "download",
        "-r", str(lock),
        "-d", str(dest),
        "--extra-index-url", PYTORCH_CPU_INDEX,
    ]

    strict = base + ["--only-binary=:all:"]
    if args.platform:
        strict += ["--platform", args.platform, "--python-version", args.python_version]
        if args.abi:
            strict += ["--abi", args.abi, "--implementation", "cp"]

    log("第一轮：只下载 wheel（严格模式）")
    rc, out = run_capture(strict)
    if rc == 0:
        return {"mode": "wheel-only", "fallback": []}

    # 网络/代理不通时，退回 sdist 只会再报一次同样的错，直接给出可行动的信息
    if looks_like_network_error(out):
        raise SystemExit(
            "下载失败：网络不可达（代理 502 / 防火墙拦截 / DNS 失败）。\n"
            "这不是包的问题，先解决出网：\n"
            "  1) 若在公司代理后：export HTTPS_PROXY=http://proxy:port（pip 会读环境变量）\n"
            "     或 pip 加 --proxy http://proxy:port --trusted-host pypi.org\n"
            "  2) 内网机器本身就是这个症状 —— 那它不该跑本脚本，本脚本只在【联网机】执行\n"
            "  3) 用国内镜像加速：--index-url https://pypi.tuna.tsinghua.edu.cn/simple\n"
            f"pip 输出尾部：\n{out[-800:]}"
        )

    if args.platform:
        raise SystemExit(
            "跨平台模式下存在只能源码安装的包，无法在此机产出可用离线包。\n"
            "请在【与内网同平台同 Python 版本】的联网机上重跑本脚本（不带 --platform）。\n"
            f"pip 输出尾部：\n{out[-800:]}"
        )

    log("严格模式失败 → 回退：允许 sdist（源码包需在目标机编译，必须有编译器/头文件）")
    loose = base + ["--no-binary", ":none:"]
    rc2, out2 = run_capture(loose)
    if rc2 != 0:
        raise SystemExit(f"允许 sdist 后仍然失败，原因见上方 pip 输出：\n{out2[-800:]}")
    sdist = sorted(p.name for p in dest.iterdir() if p.suffix in {".tar.gz", ".zip"})
    if sdist:
        log(f"⚠️ 有 {len(sdist)} 个源码包，内网机器需要编译工具链：")
        for s in sdist:
            log(f"   - {s}")
    return {"mode": "allow-sdist", "fallback": sdist}


def download_model(dest: Path) -> dict:
    """bge-reranker-base 被 .gitignore 排除，必须单独随包带进去。"""
    model_dst = dest / "models" / "bge-reranker-base"
    model_dst.parent.mkdir(parents=True, exist_ok=True)

    local_src = ROOT / "bge-reranker-base"
    if model_dst.exists() and (model_dst / "config.json").exists():
        log("模型已存在，跳过")
    elif local_src.exists() and (local_src / "config.json").exists():
        log(f"从本仓已有目录拷贝模型：{local_src} → {model_dst}")
        shutil.copytree(local_src, model_dst, dirs_exist_ok=True)
    else:
        log("本地无模型，从 ModelScope 下载 BAAI/bge-reranker-base（约 1.1GB）")
        run([sys.executable, "-m", "modelscope", "download",
             "--model", "BAAI/bge-reranker-base",
             "--local_dir", str(model_dst)])

    files = {}
    total = 0
    for p in sorted(model_dst.rglob("*")):
        if p.is_file() and "._____temp" not in str(p):
            size = p.stat().st_size
            total += size
            files[p.relative_to(dest).as_posix()] = sha256_of(p)
    log(f"模型文件 {len(files)} 个，合计 {total / 1024 ** 3:.2f} GB")
    return {"files": files, "total_bytes": total}


def save_images(dest: Path, tag: str) -> dict:
    """docker save 所有镜像为单个 tar（内网 docker load 一次搞定）。"""
    if shutil.which("docker") is None:
        log("未找到 docker，跳过镜像导出")
        return {"skipped": "docker not found"}

    images_tar = dest / f"images-{tag}.tar"
    log("docker pull 镜像（缺失的会拉取，已有的复用本地缓存）")
    for img in LANGFUSE_IMAGES:
        run(["docker", "pull", img], allow_fail=True)

    log(f"docker save → {images_tar}（体积较大，耐心等）")
    rc = run(["docker", "save", "-o", str(images_tar), *LANGFUSE_IMAGES], allow_fail=True)
    if rc != 0:
        log("⚠️ docker save 失败：请先手动 pull 缺失镜像，或 --skip-docker 后单独处理")
        return {"error": "docker save failed"}
    return {"archive": images_tar.name, "sha256": sha256_of(images_tar),
            "images": LANGFUSE_IMAGES}


def write_manifest(dest: Path, meta: dict) -> None:
    entries = {}
    for p in sorted(dest.rglob("*")):
        if p.is_file() and p.name not in {"manifest.json", "MANIFEST.sha256"}:
            entries[p.relative_to(dest).as_posix()] = {
                "sha256": sha256_of(p),
                "size": p.stat().st_size,
            }
    meta["created_at"] = datetime.now().isoformat(timespec="seconds")
    meta["files"] = entries
    meta["total_bytes"] = sum(v["size"] for v in entries.values())

    (dest / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"{v['sha256']}  {k}" for k, v in entries.items()]
    (dest / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"清单已生成：{len(entries)} 个文件，{meta['total_bytes'] / 1024 ** 3:.2f} GB")


def main() -> None:
    ap = argparse.ArgumentParser(description="构建内网离线依赖包")
    ap.add_argument("--out", default="dist/offline-bundle")
    ap.add_argument("--lock", default=str(DEFAULT_LOCK))
    ap.add_argument("--platform")
    ap.add_argument("--python-version")
    ap.add_argument("--abi")
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--skip-docker", action="store_true")
    args = ap.parse_args()

    lock = Path(args.lock)
    if not lock.exists():
        raise SystemExit(f"锁文件不存在：{lock}\n先执行：pip freeze > {lock}")
    if args.platform and not args.python_version:
        raise SystemExit("跨平台下载必须同时给 --python-version")

    dest = (ROOT / args.out).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    log(f"输出目录：{dest}")

    meta: dict = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": args.platform or sys.platform,
        "lock": lock.name,
        "lock_sha256": sha256_of(lock),
    }

    meta["wheels"] = download_wheels(lock, dest / "wheelhouse", args)
    meta["model"] = {"skipped": True} if args.skip_model else download_model(dest)
    tag = (args.platform or "native").replace("/", "_")
    meta["images"] = {"skipped": True} if args.skip_docker else save_images(dest, tag)

    # 安装脚本随包走，内网侧直接 python install_bundle.py
    if INSTALLER.exists():
        shutil.copy2(INSTALLER, dest / "install_bundle.py")
    shutil.copy2(lock, dest / lock.name)

    write_manifest(dest, meta)
    log("完成。把整个目录拷到内网机器，然后执行：")
    log(f"    python {args.out}/install_bundle.py")


if __name__ == "__main__":
    main()
