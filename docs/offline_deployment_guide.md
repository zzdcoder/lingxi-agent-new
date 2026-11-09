# 内网离线部署：依赖怎么下载

> 对应项目：灵犀 Agent（Python 3.13 / FastAPI / LangGraph / Qdrant 本地模式 / MySQL / 自托管 Langfuse）
> 结论先行：**pip 包只是四类依赖里最好办的那一类**。真正会让上线卡住的是「本地模型文件拿不到」和「DashScope / 腾讯云 COS 内网根本连不上」。
>
> 📌 本文解决的是**一次性搬运**（首次上线 / 少量机器）。如果要建**长期使用的内网私有源 + 多环境增量同步**，
> 看 [`internal_pypi_guide.md`](./internal_pypi_guide.md)。两者不冲突：私有源上线初期就先用本文的离线包把包灌进去。

---

## 0. 先把「依赖」拆成四类，各走各的通道

| 类别 | 具体内容 | 联网机怎么取 | 内网怎么用 |
|---|---|---|---|
| ① pip 包 | `requirements.txt` 约 176 个传递依赖（含 torch 2.6.0+cpu ≈ 200MB） | `pip download` 下 wheel | `pip install --no-index` |
| ② 本地模型文件 | `bge-reranker-base/`（1.1GB，**已被 .gitignore 排除**） | `modelscope download` | 直接放项目根目录 |
| ③ 容器镜像 | Langfuse 全家桶（web/worker/postgres/clickhouse/redis/minio）+ MySQL | `docker pull` + `docker save` | `docker load -i images.tar` |
| ④ 外部 SaaS | DashScope（LLM + text-embedding-v4）、腾讯云 COS | **下不来，必须换实现** | 换内网网关 / 本地存储 |

第 ④ 类是**架构问题不是打包问题**，见 §4，务必先决策，否则包搬进去也跑不起来。

---

## 1. pip 包：wheelhouse 直传（推荐先这么干）

### 1.0 先锁版本（必做，否则两台机器解出两套依赖）

`requirements.txt` 里有 8 个包没钉死版本（`pypdf` / `sentence-transformers` / `numpy` /
`pydantic-settings` / `python-docx` / `modelscope` / `apscheduler>=3.10,<4` / `langfuse>=5,<6`）。
联网机和内网机各自解析，结果几乎不可能一样（尤其 numpy 2.x 与 torch 的 ABI）。

已从当前 `.venv` 导出 176 个精确版本：

```bash
.venv/Scripts/python.exe -m pip freeze > scripts/offline/requirements.lock.txt
```

**以后每次升级依赖，都重新生成这个文件，并把它提交入库。**

### 1.1 一条命令产出离线包

```bash
# 情况 A：中转机与内网机同 OS + 同架构 + 同 Python 小版本（最省心）
python scripts/offline/build_bundle.py --out dist/offline-bundle

# 情况 B：你在 Windows 开发，内网是 Linux x86_64 + Python 3.11
python scripts/offline/build_bundle.py --out dist/offline-bundle \
    --platform manylinux2014_x86_64 --python-version 3.11 --abi cp311
```

产物结构：

```
dist/offline-bundle/
├── wheelhouse/               # 全部 wheel（torch / greenlet / cryptography 都是二进制包）
├── requirements.lock.txt     # 锁文件
├── models/bge-reranker-base/ # 1.1GB 模型
├── images-native.tar         # 可选，docker save 产物
├── install_bundle.py         # 内网侧安装器
├── manifest.json             # 元信息（python 版本、平台、每文件 sha256）
└── MANIFEST.sha256
```

### 1.2 内网侧安装

```bash
# 校验 + 建 venv + 离线安装 + import 冒烟 + 模型校验，一条命令
python install_bundle.py --venv D:/lingxi-agent/.venv --load-images
```

安装器会额外做三件 `pip install` 不会做的事：

- `pip check` —— 本项目最容易踩的是 opentelemetry 家族版本错配（langfuse 5.x 要 1.45.x，
  chromadb 的 otlp-grpc 又钉死同版本兄弟包），错配时运行不崩但序列化迟早炸。
- 关键包 import 冒烟 —— `langgraph.checkpoint.mysql` 缺失不报错，只是
  `init_checkpointer()` 返回 None，**静默退化成「无审批模式」**，写操作直接不审批。
- 模型目录校验 —— 缺权重则 rerank 在首次调用时抛错、检索降级。

---

## 2. pip 下载的六个坑（都是会导致「装上了但跑不起来」的那种）

1. **平台/ABI 不匹配**：`torch`、`greenlet`、`cryptography`、`numpy`、`pydantic-core` 都是二进制包。
   在 Windows 上 `pip download` 得到的是 `win_amd64` wheel，拷到 Linux 直接报
   `not a supported wheel on this platform`。跨平台**必须**传 `--platform/--python-version/--abi`。
2. **Python 版本**：内网 Python 3.11 → wheel 标签必须 `cp311`；3.13 → `cp313`。
   `cp313` 的生态还没补齐，部分包仍只有 sdist（要在内网编译，得装 gcc / python3-devel）。
3. **torch 的 `+cpu` 后缀**：`torch==2.6.0+cpu` 只存在于 `download.pytorch.org/whl/cpu`，
   PyPI 上没有。脚本已自动加 `--extra-index-url`。别下 GPU 版（2GB+，且内网无 CUDA 驱动时白装）。
4. **`pip cache` 不是离线源**：`~/.cache/pip` 里的 http 缓存不能直接 `--find-links`，
   必须是 `pip download` 产出的 wheel 文件。
5. **`.venv` 不能直接拷贝**：虚拟环境里写死了绝对路径和解释器位置，跨机器必失效。
   要么按本文重装，要么用 `python -m venv --copies` + 同路径部署（不推荐）。
6. **`pip` 自身版本**：内网机器的 `pip` 若过旧，装不了 `manylinux_2_28` 之类新标签的 wheel。
   把 `pip` / `setuptools` / `wheel` 的 wheel 也放进 wheelhouse（脚本默认会带上，因为它们是依赖）。
7. **在代理后面跑会报一个很误导的错**：`ProxyError('Cannot connect to proxy', 502 Bad Gateway)`，
   接着 `No matching distribution found`。看起来像「包不存在」，其实是出网不通。脚本已识别这类输出并直接
   给出处置建议（设 `HTTPS_PROXY` / `--proxy` / 换国内镜像 / 确认你在联网机上跑）。

---

## 3. 模型文件与镜像

### 3.1 bge-reranker-base（必带，否则检索没有重排）

```bash
# 联网机
python -m modelscope download --model BAAI/bge-reranker-base --local_dir bge-reranker-base
```

⚠️ `bge-reranker-base/` 在 `.gitignore` 里，`git clone` 到内网**不会有这个目录**。
项目里同时存在 `model.safetensors` 和 `pytorch_model.bin`（各 1.1GB），**只保留 safetensors 可省一半体积**，
`CrossEncoder` 会优先读 safetensors。

配置项 `reranker_model`（`core/config.py:54`）默认 `./bge-reranker-base`，相对路径 → 必须从项目根目录启动。

### 3.2 Langfuse 镜像

```bash
docker save -o images.tar \
  docker.langfuse.com/langfuse/langfuse:4 \
  docker.langfuse.com/langfuse/langfuse-worker:4 \
  postgres:16 clickhouse/clickhouse-server:24.3 redis:7 minio/minio
# 内网
docker load -i images.tar
```

注意 `deploy/langfuse/docker-compose.yml` 里 `LANGFUSE_IMAGE_REGISTRY` 的注释：
`docker.langfuse.com` 会跳转到 Docker Hub，国内常被污染。离线场景直接 `docker save/load` 最稳。
另外 **Langfuse SDK v5 要求服务端 ≥ v4.59.0**，别为了「镜像小」降级到 v3。

> 如果内网短期不接观测，直接把 `LANGFUSE_ENABLED=false`，这一整类依赖可以先不搬。
> 注意：`langfuse_base_url` 为空时项目会**拒绝启用**（防止数据静默发往云端），这是有意为之。

---

## 4. 真正的阻塞点：外网 SaaS（必须改代码/改配置）

这两处不看 pip，看网络：

| 位置 | 现状 | 内网处置 |
|---|---|---|
| `core/config.py:214` `llm_base_url` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | 改成内网 LLM 网关（OpenAI 兼容协议即可，vLLM / Xinference / One-API 都行）。配 `llm_model` 对应的本地模型名 |
| `embeddings/embedding_deal.py:84` | **硬编码** `https://dashscope.aliyuncs.com/compatible-mode/v1` | ⚠️ 没有配置项，必须改代码抽成 `settings.embedding_base_url`。稠密 + 稀疏双输出是 `text-embedding-v4` 的特性，换模型要确认网关支持 sparse 输出，否则 `rag/hybrid_retriever.py` 的稀疏召回会失效（降级为纯稠密，不报错） |
| `COS_*`（`.env.dev:17-22`） | 腾讯云对象存储 | 内网不可达。上传/下载接口会超时。改本地磁盘或内网 MinIO（镜像已含 minio，可复用） |
| 飞书审批 `FEISHU_*` | 未配置时审批自动降级为「拒绝并提示审批未配置」 | 内网要么打通飞书，要么改用 HITL 图内审批（`AGENT_INSERT_REQUIRES_APPROVAL=true`） |

**这条要先跟业务确认**：内网到底有没有 LLM 网关？没有的话，整个 Agent 能力无法上线，pip 装得再全也没用。

### 顺手提醒的安全问题

`.env.dev` 目前在磁盘上且含真实密钥（COS SecretId/Key、OPENAI_API_KEY、Langfuse 密钥）。
虽然 `.gitignore` 已排除，但**打包离线包时不要把 `.env.dev` 一起拷**，改用手写的 `.env.example`。

---

## 5. 内网验收清单

```bash
# 1. 依赖一致性
.venv/bin/python -m pip check          # 必须 "No broken requirements found."

# 2. 关键包可用
.venv/bin/python -c "import langgraph.checkpoint.mysql, sentence_transformers, qdrant_client, langfuse"

# 3. 冒烟（全部离线、断言不变量）
for f in scripts/smoke_*.py; do .venv/bin/python "$f" || echo "FAIL $f"; done

# 4. 启动 + 三条真实链路
.venv/bin/python run.py
#    a) 纯聊天（验证 LLM 网关）
#    b) 知识库问答（验证 embedding + Qdrant + reranker，看日志有没有 rerank 降级告警）
#    c) 写操作（验证 MySQL 检查点 + 审批中断/恢复，这是最容易在内网环境翻车的链路）
```

启动日志里要重点看两行：

- `init_checkpointer()` 是否成功 —— 失败会静默进入无审批模式；
- Langfuse `auth=unknown/failed` —— trace 会一直空白，但不影响业务。

---

## 6. 什么时候该升级成内网私有源

wheelhouse 直传适合「一次性上线 / 少量机器」。出现下面任一情况，改成内网私有源（`devpi` 或 Nexus）：

- 内网机器 ≥ 5 台，或每次发版都要同步依赖；
- 需要 `pip install` 装新包（离线包没法「临时装一个」）；
- 多团队共用同一个内网 Python 环境。

做法：联网机 `pip download` → 上传到 Nexus 的 pypi proxy 仓库 → 内网 `pip.conf` 写
`index-url = http://nexus.internal/repository/pypi/simple` + `trusted-host`。之后
`requirements.txt` 和 `pip install` 的用法完全不用改。

---

## 附：本次新增文件

| 文件 | 用途 |
|---|---|
| `scripts/offline/requirements.lock.txt` | 176 个依赖的精确版本锁（从当前 .venv 导出） |
| `scripts/offline/build_bundle.py` | 联网机执行，产出完整离线包 |
| `scripts/offline/install_bundle.py` | 内网机执行，校验 + 安装 + 冒烟 |
| `docs/offline_deployment_guide.md` | 本文档 |
| `docs/internal_pypi_guide.md` | 私有源 + 多环境增量同步（长期方案） |
| `scripts/offline/deps_sync.py` | 依赖增量同步 / 启动期校验（lock hash 判据 + 文件锁） |
| `scripts/offline/upload_to_repo.py` | 批量上传 wheel 到私有源（twine 封装） |
| `deploy/pip/pip.conf.example` `pip.ini.example` | 各环境 pip 源配置模板 |
