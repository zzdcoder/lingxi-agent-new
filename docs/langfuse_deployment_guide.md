# Langfuse 手动部署手册（自托管 Docker Compose）

> 配套文件：`deploy/langfuse/docker-compose.yml`、`deploy/langfuse/.env.example`  
> 观测技术栈的设计要点见 `agent/observability.py` 的 §31 段注释
> （LangSmith 已于 §31 下线，追踪后端统一为 Langfuse）  
> 适用：单机开发 / 验收 / 低流量生产。**不适用**高可用场景（见 §7）。

## 本机实测状态（2026-10-20）

在你这台机器上已核实的部分与**必须先解决的阻塞**：

| 检查项                                      | 结果                                                         | 处置                     |
| ---------------------------------------- | ---------------------------------------------------------- | ---------------------- |
| compose 语法 + 6 服务解析                      | ✅ 通过                                                       | 无需处理                   |
| 端口映射变量替换                                 | ✅ 生效（容器 5432 → 宿主 5433）                                    | 无需处理                   |
| **Docker 守护进程**                          | ❌ **未运行**（`failed to connect to dockerDesktopLinuxEngine`） | **先启动 Docker Desktop** |
| **5432 端口**                              | ⚠️ 被本机原生 `postgres`（PID 9988）占用                            | **已改为 5433**，无需停你的服务   |
| 其他端口（3000/3030/6379/8123/9000/9090/9091） | ✅ 空闲                                                       | 无需处理                   |
| 磁盘可用空间                                   | ✅ 128 GB                                                   | 无需处理                   |

---

## §1 前置条件

### §1.1 必须

- **Docker Desktop 已启动**（不是装了就行，守护进程要跑起来）。  
  Windows 上确认方式：托盘图标为「Running」，或执行 `docker info` 不报错。  
  ⚠️ 首次拉取六个镜像约 **3~5 GB**，建议先确认网络通畅。
- **WSL2 后端内存 ≥ 8 GB**。ClickHouse 单容器约需 1 GB，加上 Postgres/Redis/MinIO/Node 两个服务，  
  4 GB 会频繁 OOM。检查：`docker info | grep -i memory`。  
  Windows 默认给 WSL 的内存是物理内存的 50%，若机器 16 G 以上通常够用；不够时在  
  `C:\Users\<你>\.wslconfig` 里设 `[wsl2] memory=8GB` 后 `wsl --shutdown` 重启。
- **四个随机密钥**（不要沿用模板里的占位符）。生成方式见 §2.2。

### §1.2 推荐

- 关闭 Docker Desktop 的「自动暂停」/ 休眠回收，否则长时间空闲后容器会被冻结。
- 给 Docker 所在盘留 ≥ 20 GB（ClickHouse 约 1~2 GB / 百万 trace）。

### §1.3 不需要

- 不需要预装 PostgreSQL / ClickHouse / Redis / MinIO —— 全部由 compose 自带容器提供。
- 不需要单独配 OTLP 端点。本项目走 SDK 上报，导出路径由 SDK 内部决定  
  （默认 `/api/public/otel/v1/traces`）。

---

## §2 部署（五步）

### §2.1 进入目录并准备环境文件

```bash
cd D:/lingxi-agent/deploy/langfuse
cp .env.example .env
```

> `.env` 已被仓库根 `.gitignore` 的 `.env` 规则忽略，不会误提交。

### §2.2 生成四个随机密钥并填入 `.env`

**用项目自带的 Python 生成**（Windows 上比 `openssl` 可靠，且格式肯定是 32 字节 hex）：

```bash
cd D:/lingxi-agent
.venv/Scripts/python.exe -c "import secrets;[print(secrets.token_hex(32)) for _ in range(4)]"
```

会输出 4 行 64 位 hex，分别填入：

| `.env` 变量                                                                          | 填什么         | 说明                        |
| ---------------------------------------------------------------------------------- | ----------- | ------------------------- |
| `SALT`                                                                             | 第 1 行       | **设定后不可更改**               |
| `ENCRYPTION_KEY`                                                                   | 第 2 行       | **设定后不可更改**（改了已加密的凭据无法解密） |
| `NEXTAUTH_SECRET`                                                                  | 第 3 行       | 会话签名                      |
| `POSTGRES_PASSWORD` / `CLICKHOUSE_PASSWORD` / `REDIS_AUTH` / `MINIO_ROOT_PASSWORD` | 第 4 行及自拟强口令 | 中间件口令，可复用同一强口令，也可各自不同     |

⚠️ **`SALT` 与 `ENCRYPTION_KEY` 不要"为了安全"定期轮换** —— 二者参与 Langfuse 内部加密，  
改动会导致已保存的 API Key / LLM 连接凭据无法解密。这是唯一两处"一次写死、永不更改"的值。

#### ⚠️ `ENCRYPTION_KEY` 有强格式校验（实测踩过）

它是唯一一个被 Langfuse 用 Zod 严格校验的变量：**必须恰好 64 个字符，且全部为十六进制**
（即 `secrets.token_hex(32)` / `openssl rand -hex 32` 的输出）。

写成别的形式（长口令、base64、带连字符的随机串）会让 `langfuse-worker` **无限重启**：

```
ZodError: [{ "code": "too_big", "maximum": 64, "path": ["ENCRYPTION_KEY"],
  "message": "ENCRYPTION_KEY must be 256 bits, 64 string characters in hex format" }]
```

**为什么容易漏**：`SALT` 与 `NEXTAUTH_SECRET` **没有**格式要求，填任意长串都能过。
于是很容易三个都填成同一种"看起来很长很安全"的串，结果只有 `ENCRYPTION_KEY` 挂掉；
更迷惑的是此时 `langfuse-web` 仍是 `Up`，只有 worker 在 `Restarting` —— 容易误判成没问题。

自查（输出必须正好 64）：

```bash
grep '^ENCRYPTION_KEY=' .env | cut -d= -f2 | tr -d '\n' | wc -c
```

> 实测记录（2026-10-20）：三个变量当时都被填成了 84 字符，
> `SALT`/`NEXTAUTH_SECRET` 通过、`ENCRYPTION_KEY` 被拒，worker 崩溃循环。

### §2.3 确认端口不冲突

```bash
cd D:/lingxi-agent/deploy/langfuse
docker compose config | grep -E "published|target"
```

**本机已确认 5432 被原生 PostgreSQL 占用**，故 `.env.example` 里 `POSTGRES_HOST_PORT=5433`。  
若你换到一台 5432 空闲的机器，改回 5432 也可以。

其余端口若冲突，改 `.env` 或 compose 里对应映射的**左侧**（宿主侧），容器侧不要动。

### §2.4 启动

```bash
docker compose up -d
```

首次启动会做三件事，**耗时 2~5 分钟属正常**，不要以为卡死：

1. 拉取 6 个镜像（web / worker / postgres / clickhouse / redis / minio）；
2. Postgres 初始化 + Langfuse 表结构迁移；
3. ClickHouse 建表与迁移（最慢的一步）。

### §2.5 等待就绪

```bash
docker compose ps
```

**⚠️ 判据要看对**：官方 compose 只给四个中间件（postgres / redis / clickhouse / minio）
定义了 healthcheck，`langfuse-web` 与 `langfuse-worker` **没有** healthcheck，
所以它们只会显示 `Up`、**永远不会**出现 `healthy`。不要因为看不到 `healthy` 就以为失败。

正确的就绪判据是 **HTTP 探测**：

```bash
curl -s http://localhost:3000/api/public/health
```

期望：`{"status":"OK","version":"4.x.x"}`

> 已实测（2026-10-20）：本机返回 `{"status":"OK","version":"4.63.0"}`。
> 版本号 ≥ 4.59.0 才支持 Python SDK v5。

若 `docker compose ps` 里 `langfuse-worker` 显示 `Restarting`，是**真故障**（web 正常但 worker 崩），
按 §5 排查。若 5 分钟仍未就绪，同样按 §5 排查。

---

## §3 验证（四层，逐层确认）

### §3.1 容器层：六个都在跑且健康

```bash
docker compose ps
```

| 服务 | 期望状态 | 说明 |
|---|---|---|
| postgres / redis / clickhouse / minio | `Up (healthy)` | 有 healthcheck；clickhouse 依赖 `wget` 探测 8123，起得最慢 |
| langfuse-web | `Up` | **没有 healthcheck**，显示 `Up` 即正常；就绪判据看 §3.2 |
| langfuse-worker | `Up` | **没有 healthcheck**；若显示 `Restarting` 则是真故障，按 §5 查 |

> 实测对照（2026-10-20 本机）：`clickhouse/postgres/redis/minio` 均为 `Up (healthy)`，
> `langfuse-web`/`langfuse-worker` 均为 `Up`。

### §3.2 服务层：HTTP 可达（**这个才是就绪判据**）

```bash
curl -s http://localhost:3000/api/public/health
```

期望：`{"status":"OK","version":"4.x.x"}`

> 实测（2026-10-20）：`{"status":"OK","version":"4.63.0"}`。
> **版本号 ≥ 4.59.0** 才能配 Python SDK v5，低于此值需留在 SDK v4。

### §3.3 UI 层：能登录、能拿到密钥

浏览器打开 `http://localhost:3000`。

**若按模板配了 headless 初始化**（`.env` 里 `LANGFUSE_INIT_*` 一组），组织/项目/密钥已自动创建：

- 登录邮箱：`LANGFUSE_INIT_USER_EMAIL`（默认 `admin@lingxi.local`）
- 登录口令：`LANGFUSE_INIT_USER_PASSWORD`
- 项目密钥：即 `LANGFUSE_INIT_PROJECT_PUBLIC_KEY` / `_SECRET_KEY`（`pk-lf-lingxi-local` / `sk-lf-lingxi-local`）

**若没配**，则需手工 Sign up → 创建 Organization → 创建 Project → Settings → API Keys 复制 pk/sk。  
（Langfuse **没有内置默认账号**，首次必须自己注册。）

### §3.4 应用层：本项目能连上

在 `.env.dev` 追加（**pk/sk 不要提交仓库**）：

```ini
LANGFUSE_ENABLED=true
LANGFUSE_BASE_URL=http://localhost:3000
LANGFUSE_PUBLIC_KEY=pk-lf-lingxi-local
LANGFUSE_SECRET_KEY=sk-lf-lingxi-local
LANGFUSE_ENVIRONMENT=dev
```

> 字段映射：`.env` 里的 `LANGFUSE_ENABLED` 会命中 `core/config.py` 的 `langfuse_enabled`  
> （pydantic-settings 默认大小写不敏感，已实测确认）。

重启应用，确认两处信号：

1. 启动日志出现  
   `[观测] Langfuse 追踪已启用（env=dev sample_rate=1.0 mask=on io_capture=on auth=ok）`
2. `GET /health?detailed=true` 返回里  
   `components.langfuse.status == "ok"`

发一轮对话，回 Langfuse UI → Traces，应能看到 trace，且：

- `Session` = 会话 ID（对应 `conversation_id`）
- `User` = 用户名
- `Tags` 含 `intent:*`、`agent_chat` 等

### §3.5 端到端实测记录（2026-10-20，本机真实数据）

部署完成后用**生产配置**（`core/config.py` 读出、`auth_check=True`）做了一次真实投递，
以下为实际查回的结果，可作为「部署成功」的对照基准：

| 验证点 | 实测结果 |
|---|---|
| 服务版本 | `{"status":"OK","version":"4.63.0"}`（≥ 4.59，支持 SDK v5） |
| headless 初始化 | 项目 `lingxi-agent` / 组织 `lingxi` 已自动创建，pk/sk 鉴权通过 |
| SDK 鉴权 | `init_langfuse(...) -> True` |
| span 落库 | `deploy_verification`，`type=SPAN` |
| **导出期脱敏** | 输入 `13812345678 / zhang.san@corp.com / password="secret123"` → 查回 `[PHONE] / [EMAIL] / password="[REDACTED]"` |
| **缓存打点** | metadata 含 `cache.layer=answer, cache.result=hit, cache.score=0.98` |
| **score 回写** | `probe.inside_span` value=1，`environment=dev` 正确 |
| 退出冲刷 | `shutdown_langfuse() -> True`（无丢数据告警） |

> 这张表的价值：它证明「脱敏」「缓存标注」「score 回写」三项**在真实服务上真的生效**，
> 而不只是单元测试通过。重新部署后建议照样跑一遍核对。

### §3.6 冒烟脚本（离线，不依赖实例）

部署前后都该跑，确认代码侧不变量未被破坏：

```bash
cd D:/lingxi-agent
.venv/Scripts/python.exe scripts/smoke_langfuse_integration.py
```

---

## §4 与本项目的对接要点

### §4.1 `LANGFUSE_BASE_URL` 填什么

取决于**应用进程跑在哪**：

| 应用运行位置               | 应填                                 |
| -------------------- | ---------------------------------- |
| 宿主机（当前 `uvicorn` 直跑） | `http://localhost:3000`            |
| 另一个 Docker 容器内       | `http://host.docker.internal:3000` |
| 同一 compose 网络内       | `http://langfuse-web:3000`         |
| 远程服务器                | `http://<服务器IP>:3000`（需放通 3000）    |

填错的典型症状：应用启动日志 `auth=unknown/failed`，trace 页始终空白。

### §4.2 为什么必须显式配 `base_url`

`langfuse_enabled=true` 但 `langfuse_base_url` 为空时，代码会**拒绝启用**并告警。  
这不是 bug 而是刻意设计：SDK 的默认地址是云端 `https://cloud.langfuse.com`，  
留空会让含业务数据的 trace **静默发往第三方**。本项目的 trace 里有数据库 SQL 与返回行、  
审批载荷、知识库正文，这条防线不能省。

### §4.3 脱敏默认开启

`langfuse_mask_enabled` 默认 `True`，在**导出期**对 span 属性做脱敏  
（手机号 / 身份证 / 银行卡 / 邮箱 / 密钥字段 / 认证头 + 超长正文截断）。

若 `/health?detailed` 显示 `components.langfuse.status == "degraded"` 且原因是  
「脱敏已关闭」，说明有人把 `LANGFUSE_MASK_ENABLED` 设成了 false —— 请复核是否真的有意为之。

### §4.4 检索链路明文上报与配额（调参必读）

混合检索的四个阶段（关键词 / 语义 / RRF / 重排）会上报**明文入参与出参**，
由三个配置控制配额：

| 配置 | 默认 | 含义 |
|---|---|---|
| `LANGFUSE_RETRIEVAL_CAPTURE` | `true` | 总开关；关掉后各层只留条数与耗时 |
| `LANGFUSE_RETRIEVAL_CAPTURE_DOCS` | `6` | 每层最多附带几篇正文（按该层排名取前 N） |
| `LANGFUSE_RETRIEVAL_CAPTURE_CHARS` | `240` | 单篇正文最多多少字 |
| `LANGFUSE_RETRIEVAL_CAPTURE_BUDGET` | `7000` | 单个属性的总上限 |
| `LANGFUSE_MASK_MAX_CHARS` | `8000` | mask 对单个属性的硬截断上限 |

#### ⚠️ 两条硬约束（破坏任一条 → Langfuse 里显示成坏 JSON）

**① `BUDGET` 必须**小于** `MASK_MAX_CHARS`。**
预算用完后会逐条丢弃文档；但若预算超过 mask 上限，mask 会直接**按字符硬切**，
把 JSON 切成 `Invalid \uXXXX escape` —— 在 UI 上表现为打不开的坏数据，
而不是「少了几条」。实测踩过：预算按 3500 设、mask 4000，仍被腰斩。

**② 预算按「转义后」长度计，不是可见字数。**
OTel 属性最终以 `\uXXXX` 形式上报，**一个中文字符占 6 个字符**，膨胀 4~6 倍。
所以 3500 的预算实际只装得下约 580 个汉字 —— 这就是为什么默认给到 7000。

> 换算参考：`7000 / 6 ≈ 1100 汉字`，即约 4~5 篇 240 字的正文预览。
> 想让预览更长就同步上调两个值（例如 `BUDGET=12000` + `MASK_MAX_CHARS=14000`），
> **但必须保持 ①**。上调代价是 ClickHouse 存储与导出带宽。

回归验证：`python scripts/smoke_retrieval_observability.py`
（离线部分断言配额；在线部分会真实投递后查回核对五层明文）。

---

## §5 故障排查

按「症状 → 大概率原因 → 处置」组织，均为这套 compose 的真实失败模式。

| 症状                                                              | 原因                                           | 处置                                                                                               |
| --------------------------------------------------------------- | -------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| `langfuse-web` 一直 `Up` 但不 `healthy`，日志刷 `ECONNREFUSED postgres` | Postgres 没起来（多为密码不一致或端口冲突）                   | `docker compose logs postgres`；确认 `.env` 的 `POSTGRES_PASSWORD` 与 `DATABASE_URL` 里的一致             |
| `postgres` 容器反复重启，日志含 `address already in use`                  | 宿主 5432 被占（**本机正是此情况**）                      | `.env` 设 `POSTGRES_HOST_PORT=5433` 后 `docker compose up -d`                                      |
| `langfuse-web` 报 ClickHouse 相关错误                                | ClickHouse 尚未健康就启动了依赖                        | 等 1~2 分钟；仍失败则 `docker compose restart langfuse-web`                                              |
| 页面能打开但图表全空 / 报 500                                              | ClickHouse 迁移未完成                             | `docker compose logs clickhouse \| tail -50`；必要时 `docker compose down` 后重新 `up -d`（**不要加 `-v`**） |
| `minio` 容器起不来，日志 `mc: not found`                                | 镜像变体不含 `mc`                                  | 换回官方 `minio/minio` 镜像，或去掉该容器对 `mc` 的 healthcheck                                                 |
| Killed / OOM                                                    | WSL2 内存不足                                    | 调高 `~/.wslconfig` 的 `memory`，`wsl --shutdown` 后重启 Docker                                         |
| 应用日志 `auth=unknown/failed`                                      | `LANGFUSE_BASE_URL` 填错 / 端口没放通 / pk-sk 不匹配   | 宿主机上 `curl <base_url>/api/public/health` 先验证；再核对 pk/sk 是否属于同一项目                                  |
| trace 页空白但应用无报错                                                 | 采样率为 0；或 `LANGFUSE_TRACING_ENABLED=false` 残留 | 确认 `LANGFUSE_SAMPLE_RATE` 未设为 0；确认应用进程环境变量里没有关闭标记                                                |
| 端口 3000 被占                                                      | 本机已有前端 dev server 等                          | 改 compose 里 `3000:3000` 左侧端口，并同步改 `NEXTAUTH_URL`                                                 |
| 改了端口后登录回调失败                                                     | `NEXTAUTH_URL` 与实际访问地址不一致                    | `NEXTAUTH_URL` 必须等于浏览器地址栏里的地址                                                                    |

**查看所有容器日志**：`docker compose logs --tail=100`（去掉服务名看全部）。

### §5.1 配置类故障：worker 崩溃循环（实测遇到）

**现象**：`docker compose ps` 里 `langfuse-web` 是 `Up`，但 `langfuse-worker` 显示
`Restarting (1)`，反复重启。Web 看起来正常，极易误判成「部署成功」。

**根因**：`langfuse-worker` 会在启动时用 Zod 校验环境变量并**直接退出**，
而 web 对同一个变量的校验时机不同，于是表现为「只有一个容器挂」。

**本机实测（2026-10-20）**：三个密钥都被填成了 84 字符的串 ——
`SALT` 与 `NEXTAUTH_SECRET` 无格式要求所以能过，只有 `ENCRYPTION_KEY` 被拒：

```
ZodError: [{ "code": "too_big", "maximum": 64, "path": ["ENCRYPTION_KEY"],
  "message": "ENCRYPTION_KEY must be 256 bits, 64 string characters in hex format,
              generate via: openssl rand -hex 32" }]
```

**处置**：用 `secrets.token_hex(32)` 重新生成，见 §2.2 的自查命令；改完 `docker compose up -d` 即可
（容器会因 env 变化被重建）。

**通用判据**：只要看到 `Restarting`，先 `docker compose logs --tail=50 <服务名>` 看最后 20 行 ——
Langfuse 的启动期错误基本都是环境变量校验失败，报错信息里会直接写出变量名与要求。

### §5.2 查询类故障：v4 旧接口不可用（**不是故障**）

**现象**：用 REST 查 trace 返回

```
{"message":"This endpoint is not available on deployments running in Langfuse v4 events_only mode."}
```

**原因**：Langfuse v4 默认以 `events_only` 模式运行，`/api/public/traces` 等旧接口已下线。
这正是 Python SDK v5 要求服务端 ≥ v4.59.0 的原因之一。

**替代**：

| 目的 | 接口 |
|---|---|
| 查 trace 下的 observation（含 io / metadata） | `GET /api/public/v2/observations?traceId=<id>` 或 SDK `api.observations.get_many(trace_id=..., fields="core,basic,io,metadata")` |
| 查评分 | `GET /api/public/v3/scores?traceId=<id>` |
| 看 trace 树 / 瀑布图 | 直接用 UI（`http://localhost:3000`），这是最省事的方式 |

> 注意 `observations.get_many()` 的 `fields` 默认**不含** `io`/`metadata`，
> 只查默认字段会看到 `output: null`，容易误判成「数据没上报」。要显式指定 `fields`。

### §5.3 网络类故障：`docker.langfuse.com` 不可达（国内常见，实测遇到）

**典型现象**（2026-10-20 本机实录）：

```
! Image docker.langfuse.com/langfuse/langfuse:4          Interrupted
✘ Image docker.langfuse.com/langfuse/langfuse-worker:4   Error failed to resolve reference
Error response from daemon: failed to resolve reference
  "docker.langfuse.com/langfuse/langfuse-worker:4":
  failed to do request: Head "https://registry-1.docker.io/v2/langfuse/langfuse-worker/manifests/4":
  dialing registry-1.docker.io:443 container via direct connection because
  Docker Desktop has no HTTPS proxy: dial tcp 103.252.115.49:443: connectex: 连接超时
```

**同时**：`redis` / `clickhouse` / `postgres` / `minio`（都在 `docker.io` 或 `cgr.dev`）**拉取正常**。

**根因（从错误信息可直接读出三条）**：

1. `docker.langfuse.com` 会把请求**跳转**到 Docker Hub 的 `registry-1.docker.io`；
2. 跳转后解析到 `103.252.115.49` 并连接超时（典型 DNS 污染）；
3. Docker 的 `registry-mirrors` 加速器**只对 `docker.io` 域名生效**，跳转后的地址不享受加速；  
   而 Docker Desktop 又没配代理，于是走直连 → 超时。

**这就是「其他镜像能拉、唯独 langfuse 两个拉不动」的原因。**

#### 处置 A：改用 Docker Hub 入口（推荐，无需代理）

`.env` 中已有（模板里也带）：

```ini
LANGFUSE_IMAGE_REGISTRY=docker.io
LANGFUSE_IMAGE_TAG=4
```

改成 `docker.io` 后，请求走的是你**已经配好加速器**的域名，镜像内容与官方一致，只是换了入口。  
验证解析结果：

```bash
docker compose config | grep "image:"
# 应看到 docker.io/langfuse/langfuse:4 与 docker.io/langfuse/langfuse-worker:4
```

然后 `docker compose up -d`。

#### 处置 B：给 Docker Desktop 配代理（若你有代理工具）

`Settings → Resources → Proxies → Manual`，填入代理地址后 `Apply & restart`。

| 代理工具           | 常见地址                     |
| -------------- | ------------------------ |
| Clash / Mihomo | `http://127.0.0.1:7890`  |
| v2rayN（HTTP）   | `http://127.0.0.1:10809` |

> Docker Desktop 跑在 WSL2 虚拟机里，若 `127.0.0.1` 不通，改填 `http://host.docker.internal:<端口>`。  
> 配好后**不需要**改 `LANGFUSE_IMAGE_REGISTRY`，可删掉该行回落官方域名。

#### 处置 C：换成可用的国内镜像前缀（兜底）

```ini
LANGFUSE_IMAGE_REGISTRY=docker.m.daocloud.io
```

或 `docker.1ms.run` 等。⚠️ 这类公共镜像站**可用性变动频繁**，失效时换一个即可。  
判断方式：`docker pull <前缀>/langfuse/langfuse:4` 报 `manifest unknown` = 站点没有该镜像；  
报连接超时 = 站点本身不通。

#### 处置 D：加 `registry-mirrors`（只解决 `docker.io` 的镜像，不解决官方域名）

`Settings → Docker Engine`，在 JSON 中加：

```json
{
  "registry-mirrors": ["https://docker.m.daocloud.io", "https://docker.1ms.run"]
}
```

> 该配置**只对 `docker.io` 生效**，所以仍需配合「处置 A」把镜像名改成 `docker.io`。

---

## §6 日常运维

### §6.1 启停

```bash
docker compose stop      # 停止，保留容器与数据
docker compose start     # 再次启动
docker compose down      # 停止并删除容器（**数据卷保留**）
```

⚠️ **`docker compose down -v` 会连同数据卷一起删除 —— 所有 trace、项目、密钥全部丢失，不可恢复。**  
除非确定要重建，否则永远不要加 `-v`。

### §6.2 升级

```bash
docker compose pull
docker compose up -d
```

升级会自动跑数据库迁移。**升级前先备份**（§6.3）。  
⚠️ 本项目要求服务端 ≥ **v4.59.0**（Python SDK v5 的下限），不要降级到 v3 镜像。

### §6.3 备份

需要备份两类数据，缺一不可：

**① 元数据（Postgres）—— 组织/项目/密钥/配置/评分**

```bash
docker compose exec -T postgres pg_dump -U postgres postgres > backup_pg_$(date +%Y%m%d).sql
```

**② 追踪数据（ClickHouse + MinIO 卷）—— 量大，建议卷级快照**

```bash
docker compose stop langfuse-web langfuse-worker clickhouse minio
docker run --rm -v lingxi_langfuse_clickhouse_data:/data -v $(pwd):/backup alpine \
  tar czf /backup/ch_$(date +%Y%m%d).tgz -C /data .
docker compose start
```

> 数据卷的实际名字前缀取决于 compose 项目名（默认取目录名 `langfuse`），  
> 用 `docker volume ls | grep clickhouse` 确认真实名称。

### §6.4 迁移到另一台机器

1. 停服务 → 按 §6.3 备份；
2. 新机器 clone 仓库、复制 `.env`（**`SALT` 与 `ENCRYPTION_KEY` 必须原样带过去**，  
   否则已加密数据无法解密）；
3. `docker compose up -d` 让容器与卷就位；
4. 停服务后把备份灌回去，再 `start`。

---

## §7 资源与容量


| 项                   | 数值                                                   | 说明                              |
| ------------------- | ---------------------------------------------------- | ------------------------------- |
| 最低内存                | 8 GB（WSL2 分配）                                        | 4 GB 会 OOM                      |
| 官方推荐                | 4 核 / 16 GB / 100 GB 磁盘                              | Langfuse 官方 docker compose 文档口径 |
| ClickHouse 增长       | 约 1~2 GB / 百万 trace                                  | 与 prompt/completion 长度强相关       |
| 单条 observation 字段上限 | 2 MiB（`LANGFUSE_OBSERVATION_FIELD_SIZE_LIMIT_BYTES`） | 客户端已截断，这是服务端兜底                  |

**容量不够时先降采样，再考虑扩容**：`lanfuse_sample_rate`（`.env.dev` 里是 `LANGFUSE_SAMPLE_RATE`）。  
但注意本项目的价值集中在**低频异常路径**（审批中断、恢复错位、熔断、同参空转），  
按 0.1~0.2 采样会优先把它们采走 —— 建议先扩容，确实扛不住再降。

### §7.1 高可用

docker compose **无 HA、无水平扩展、无自动备份**（官方明确说明）。  
需要 HA 必须改走 Helm / Kubernetes，本手册不覆盖。

---

## §8 安全清单（上线前逐项过）

- [ ] `.env` 中四个密钥全部替换为随机值，未沿用模板占位符
- [ ] `.env` 未提交到仓库（根 `.gitignore` 已含 `.env`）
- [ ] 仅 `3000`（Web UI）与 `9090`（MinIO）对外；其余服务在本机已绑定 `127.0.0.1`
- [ ] 远程部署时已用防火墙/安全组限制入站端口，且 `NEXTAUTH_URL` 为真实域名
- [ ] 应用侧 `LANGFUSE_MASK_ENABLED` 保持 `true`
- [ ] 应用侧 `LANGFUSE_MEDIA_UPLOAD` 保持 `false`（本项目处理 PDF/图片，开启会把文件本体上报）
- [ ] 已确认 `LANGFUSE_SAMPLE_RATE` 取值符合容量规划
- [ ] 已配置备份计划（§6.3），并做过一次恢复演练

---

## §9 最短路径速查

```bash
# 1. 启动 Docker Desktop（Windows），确认 docker info 不报错
cd D:/lingxi-agent/deploy/langfuse
cp .env.example .env

# 2. 生成密钥，填进 .env
cd D:/lingxi-agent && .venv/Scripts/python.exe -c "import secrets;[print(secrets.token_hex(32)) for _ in range(4)]"

# 3. 起
cd deploy/langfuse && docker compose up -d

# 4. 等就绪（约 2~5 分钟）：
#    注意 web/worker 没有 healthcheck，只看 HTTP 健康检查，不要等 "healthy"
#    docker compose ps                          # 四个中间件应为 healthy，web/worker 为 Up
#    curl -s http://localhost:3000/api/public/health   # 期望 {"status":"OK","version":"4.x"}
docker compose ps

# 5. 打开 http://localhost:3000 ，用 .env 里的 INIT 账号登录
# 6. 把 pk/sk 写进项目 .env.dev，重启应用
# 7. 验证：启动日志 auth=ok；/health?detailed → components.langfuse.status == ok
```

---

## §10 LangSmith 下线记录（2026-10-20）

追踪后端已统一为 Langfuse，LangSmith 相关内容全部移除。清单如下，便于日后追溯：

| 位置 | 移除内容 |
|---|---|
| `agent/observability.py` | 整个 `init_tracing()`、`_is_truthy`、`_TRACING_ENV_FLAG`；`traced()` 去掉 LangSmith 分支（改为纯 Langfuse `@observe` + 可选导入兜底） |
| `core/config.py` | `langsmith_tracing` / `langsmith_project` / `langsmith_endpoint` 三个配置项 |
| `app/main.py` | `init_tracing` 的导入与调用 |
| `.env.dev` | `LANGCHAIN_TRACING_V2`、`LANGSMITH_ENDPOINT`、`LANGSMITH_API_KEY`、`LANGSMITH_PROJECT`、`LANGSMITH_TRACING`（共 8 行，含两条注释） |
| `requirements.txt` | `langsmith==0.12.1` 显式锁定 |
| `evaluation/dataset.py` | `create_langsmith_dataset` / `fetch_dataset_from_langsmith` / `fetch_dataset_from_langsmith_by_id` / `list_langsmith_datasets` 四个函数（数据集改为**只从本地 JSON 加载**） |
| `evaluation/evaluators.py` | `RunEvaluator` 基类 → 本地 `EvaluationResult` dataclass；`Run` / `Example` 类型注解 → 鸭子类型；批量执行处不再构造 langsmith `Run(...)` |
| `evaluation/run_eval.py` | `@traceable` → `traced()`；CLI 去掉 `--langsmith-dataset` / `--langsmith-dataset-id` / `--list-datasets` / `--upload-langsmith`；删除 `_upload_summary_to_langsmith`、`_print_langsmith_datasets` |
| `evaluation/__init__.py` | 四个数据集函数的导出与 `__all__` 条目 |

### §10.1 一个重要澄清：`langsmith` 包**删不掉**

`langsmith` 是 **`langchain-core` / `langchain-classic` / `langchain-community` 的传递依赖**
（`pip show langsmith` 的 `Required-by` 可验证），因此**它仍会留在环境里**，
通过 `requirements.txt` 无法移除。

这不影响数据安全：**没有 `LANGSMITH_TRACING` 环境变量时，langchain-core 不会挂任何 tracer，
不会产生任何上报。** 我们移除的是「显式用法 + 开关 + 依赖锁定」，
而不是也无法是「这个包本身」。

### §10.2 回滚方式

如需临时恢复 LangSmith 追踪（不建议），需同时：装回 `langsmith` 显式版本、
在 `.env.dev` 设 `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY`、并恢复 `init_tracing` 调用。
由于 `traced()` 已去掉 LangSmith 分支，检索链路不会再有 LangSmith span —— 回滚不完整，只覆盖主图。
