# 灵犀 Agent 配置中心（Nacos）设计方案

| 项 | 内容 |
|---|---|
| 版本 | v1.0 |
| 日期 | 2026-12-04 |
| 状态 | 待评审（**本文档只做设计，不含代码改动**） |
| 适用拓扑 | 2 台物理机 × 每台 4 个 uvicorn worker（共 8 进程） |
| 关联文档 | 主设计文档 `docs/lingxi_agent_langgraph_redesign.md` §39；限流方案 `docs/rate_limiting_design.md` §7.7 |
| 取代 | 限流方案原「ZooKeeper 仅作配置中心」的设计（ZK 在本仓**无任何运行时代码**，纯设计层替换） |

---

## 1. 结论摘要

1. **Nacos 只做配置中心，不做计数器、不做服务注册**。限流计数仍归 Redis；服务发现本期不做。
2. **服务端选 Nacos 2.5.5**（2.x 官方当前推荐版本），**不选 3.x**：Python SDK 官方声明支持「Nacos 2.x」，3.x 需 Java 17 且控制台迁到 8080，客户端兼容性未验证。
3. **客户端选 `nacos-sdk-python` 的 v1（HTTP 长轮询）API，不选 v2（gRPC）**。这是本方案最关键的一条决策，理由见 §4.3：v2 客户端与事件循环绑定，只能在 `lifespan` 里初始化，而本仓有**导入期就读 `settings` 的初始化**（Langfuse、DB 引擎、模块级单例），v2 会导致这些字段无法被 Nacos 覆盖。
4. **只有「可热更白名单」字段进 Nacos**，且必须同时满足两个条件：① 非敏感；② 读取点在函数体内（不是导入期/初始化期冻结）。密钥、数据库连接、JWT、COS、飞书、Langfuse key 一律留在环境变量。
5. **优先级：Nacos（白名单内且显式给出）> `.env` / 环境变量 > 代码默认值**。白名单外的键即使出现在 Nacos 也**忽略并告警**（防误配、防敏感项被塞进配置中心）。
6. **Nacos 不可用绝不阻断启动**：回落本地 `.env` + 代码默认值，与项目既有 `init_langfuse` 失败降级风格一致。
7. **总开关 `nacos_enabled` 默认 `False`** —— 合并后行为与改造前逐字节一致，由配置逐台打开。
8. **8 进程放大必须显式处理**：每个 worker 各自 bootstrap + 各自监听；**本地快照目录必须按进程隔离**，否则 8 个进程会并发写同一个快照文件。

---

## 2. 现状与约束（源码核对）

### 2.1 配置入口

| 项 | 现状 | 位置 |
|---|---|---|
| 配置类 | `Settings(BaseSettings)`，pydantic-settings | `core/config.py:17` |
| 实例 | 模块末尾单例 `settings = Settings()` | `core/config.py` 末行 |
| 字段数 | 100+（DB / JWT / COS / 文件 / 父子分段 / 语义缓存 / 审批 / 熔断 / Langfuse / 意图 …） | 同上 |
| 引用点 | **202 处，跨 36 个文件**（`settings.<field>`  grep 计数） | 全仓 |
| 引用方式 | 绝大多数是 `from core.config import settings` 后**在函数体内**读 `settings.x` | — |
| 环境文件 | `.env.dev`（存在时优先）/ `.env`；`extra="ignore"` | `core/config.py:19-23` |

> `extra="ignore"` 意味着 `.env` 里写错键名不会报错 —— 这也是「Nacos 覆盖必须自己做键名白名单校验」的原因之一。

### 2.2 导入期 / 初始化期冻结点（决定白名单边界的硬事实）

热更新只能改变**之后被读取**的值。以下位置在进程启动时就把 `settings` 的值固化进另一个对象，Nacos 改不动：

| # | 位置 | 冻结内容 | 处置建议 |
|---|---|---|---|
| 1 | `agent/approval/approval_service.py:50` | `APPROVAL_WAIT_TIMEOUT = settings.approval_wait_timeout` | 要热更则改为函数内读取（**需确认，见 §7.3**） |
| 2 | `api/routes/knowledge.py:53` | `SUMMARY_SOURCE_MAX_CHARS = settings.document_summary_max_chars` | 同上 |
| 3 | `prompt/prompt_storage.py:251` | `TASK_AGENT_SYSTEM_PROMPT` 拼接时 `getattr(settings, "agent_task_prompt_capability_clause", True)` | 同上；提示词是导入期常量，改动影响面较大 |
| 4 | `core/database.py:87-91` | `create_async_engine(..., pool_recycle=settings.db_pool_recycle_seconds, echo=settings.db_echo)` | **不进白名单**（连接类配置本就不可热更） |
| 5 | `rag/semantic_cache.py:195-224` | `init_semantic_cache()` 把 `cache_similarity_threshold` / `cache_ttl_seconds` / `cache_max_entries` 等注入缓存对象 | **不进白名单**，或明确「改阈值需重启」 |
| 6 | `app/main.py:49-74` | 模块级 `init_langfuse(settings.langfuse_*)` 在 **import 期**执行 | 决定 bootstrap 必须发生在它**之前**（§4.3） |

**结论**：白名单不是「按敏感度」划出来的，而是「按读取时机」划出来的。规则见 §7.1。

### 2.3 三个硬约束

**约束一：8 进程互不共享内存。**
2 台 × 4 worker = 8 个独立进程，各自 import、各自持有 `settings` 单例、各自的监听连接。任何「改一个进程就全站生效」的假设都不成立；Nacos 的价值正是把 8 份配置的**来源**收敛到一处。

**约束二：Nacos 不可用不能变成新的单点故障。**
配置中心挂掉时，8 个进程必须继续用本地配置正常服务。启动路径上任何一次 Nacos 调用都必须有超时与降级。

**约束三：内网私有 pypi / 离线部署。**
新增依赖必须同步进私有源（见 `docs/internal_pypi_guide.md`），且生产只配单一 `index-url`。`nacos-sdk-python` 的传递依赖较重（§5.2），需要一次性同步完整。

---

## 3. 目标与非目标

### 3.1 目标

- G1：可热更的开关 / 阈值 / 超时 / 采样率**不重启即可生效**，且 8 进程最终一致。
- G2：配置有**唯一权威源**与**变更留痕**（谁改的、改了什么、什么时候），告别「改 `.env` → 重启 → 忘了改了什么」。
- G3：Nacos 故障 / 配置写错时**服务不中断、不带入非法值**。
- G4：敏感信息**永不进入**配置中心。
- G5：合并后默认行为与改造前完全一致（总开关默认关）。

### 3.2 非目标

- 不做服务注册与发现（本期）。
- 不做限流计数（仍由 Redis 承担，见 `docs/rate_limiting_design.md`）。
- 不做 Prompt 托管（Nacos 3.1+ 有 Prompt 管理能力，但本期服务端选 2.x，不引入）。
- 不做配置灰度发布 / 按用户维度下发（Nacos 支持 beta 发布，本期不启用）。
- 不改造 202 处 `settings.x` 的读取写法（最小改动原则）。

---

## 4. 技术选型

### 4.1 服务端版本

| 候选 | 结论 | 依据 |
|---|---|---|
| **Nacos 2.5.5** | **选用** | 官方「2.x 系列当前推荐版本」（2026-10-29 发布）；Java 8；控制台仍在 `8848/nacos` |
| Nacos 3.3.1（最新） | 不选 | 需 Java 17；控制台迁至 `8080`；Python SDK 官方文档声明「支持 Nacos 服务端版本：Nacos 2.x」，3.x 兼容性未验证 |

**端口约定**（客户端必须能通 8848；用 v2 客户端才需要 9848）：

| 端口 | 用途 | 本方案是否需要 |
|---|---|---|
| 8848 | HTTP / OpenAPI / 控制台（2.x） | **必须** |
| 9848 | gRPC 客户端端口（= 8848 + 1000） | 否（选 v1 客户端） |
| 9849 | 服务间同步（集群模式） | 否（单机） |
| 7848 | Raft（集群模式） | 否（单机） |

### 4.2 客户端版本

`nacos-sdk-python`（社区维护，PyPI）：

| 版本 | 发布日期 | 备注 |
|---|---|---|
| 3.2.0 | 2026-04-27 | 最新稳定版 |
| 2.0.11 | 2026-03-04 | 2.x 末版 |
| 3.0.0 / 3.0.1 / 3.0.2 | 2025-12 ~ 2026-01 | **已被 yank**，禁止锁定 |

**锁定策略**：`requirements.txt` 写 `nacos-sdk-python==3.2.0`；**安装后必须先验证 v1 模块是否仍存在**：

```powershell
python -c "import nacos; print(nacos.__file__); print(nacos.NacosClient)"
```

若 3.2.0 已移除 v1（`import nacos` 失败），退回 `nacos-sdk-python==2.0.11`。**不要**在未验证前把版本写死进部署脚本。

### 4.3 v1（HTTP）vs v2（gRPC）：本方案选 v1

同一个包同时提供两套 API：

| 维度 | v1：`nacos.NacosClient` | v2：`v2.nacos.NacosConfigService` |
|---|---|---|
| 协议 | HTTP + 长轮询 | gRPC 长连接 |
| 形态 | **同步**，回调由 `threading.Thread` 执行 | **异步**（`await`），回调为 coroutine |
| 与事件循环 | **解耦**，任意时机可用 | **绑定创建它的 event loop** |
| 首次拉取 | `get_config()` 阻塞调用 | `await get_config(ConfigParam(...))` |
| 监听 | `add_config_watcher(data_id, group, cb)` | `await add_listener(data_id, group, listener)` |
| 本地兜底 | failover 目录 → 服务端 → snapshot 目录（三级） | `cache_dir` 快照 |
| 官方文档 | 仍保留（v2.4 手册） | 「latest」手册主推 |
| 依赖 | 包级依赖相同（见 §5.2） | 同左 |

**为什么必须选 v1 —— 事件循环与导入期初始化的冲突：**

```
进程启动
  ├─ import app.main
  │    ├─ settings = Settings()            ← 读 .env
  │    ├─ init_langfuse(settings.langfuse_*)   ← 【import 期就读 settings】
  │    ├─ core.database: create_async_engine(settings.db_*)  ← 【import 期】
  │    └─ 其它模块级单例
  └─ lifespan(app)                        ← v2 客户端唯一能初始化的地方
```

v2 客户端只能在 `lifespan` 里创建（跨 event loop 复用 gRPC 连接会出问题），而 `lifespan` **晚于**所有 import 期初始化。也就是说：选 v2 ⇒ `langfuse_*`、`db_*` 以及一切模块级单例**永远无法被 Nacos 覆盖**，除非把既有初始化整体搬进 `lifespan`（改动面大、风险高，违反最小改动原则）。

选 v1 则可以在 `app/main.py` 中 `settings` 实例化之后、`init_langfuse` 之前插入一次**同步阻塞的 bootstrap**，用几行代码就把「Nacos 覆盖」插到所有读取之前。

**v1 的代价与对冲：**

| 代价 | 对冲 |
|---|---|
| 回调在独立线程执行 | 回调内只做「解析 → 校验 → `setattr`」，不触碰事件循环对象；写操作本身是原子的引用赋值 |
| 长轮询而非 gRPC 推送 | 变更生效延迟实测在秒级；另加兜底定时校验（§9.3） |
| 8 进程 = 8 个长轮询线程 | 每进程 1 个线程，可接受 |
| 回调签名/参数顺序 | **以安装后的源码为准**，不要照抄网上示例（v2 的 listener 参数顺序在官方两个页面就不一致） |

---

## 5. 配置组织与依赖

### 5.1 命名空间 / 分组 / dataId

| 维度 | 规划 | 说明 |
|---|---|---|
| namespace | `dev` / `test` / `prod` 各一个 | **注意：客户端要传的是命名空间 ID（UUID），不是名称**；不传默认落 `public`，多环境会互相覆盖 |
| group | `LINGXI_AGENT` | 不用 `DEFAULT_GROUP`，避免与将来其它系统混放 |
| dataId | `lingxi-agent.yaml` | 一个进程一份配置集；将来拆分用 `lingxi-agent-<模块>.yaml` |
| 格式 | YAML | 支持注释，便于写「为什么是这个值」；代价是新增 `PyYAML` 显式依赖 |

> 若要**零新增依赖**，可改用 JSON（`lingxi-agent.json`），代价是配置无法写注释。**建议 YAML**：`PyYAML` 几乎必然已在环境里（LangChain 生态传递依赖），但必须在 `requirements.txt` **显式声明** —— 依赖传递链不该被当成契约。

### 5.2 依赖清单与私有源同步

`nacos-sdk-python` 的包级依赖（**装 v1 也会一并装上**）：

`aiofiles`、`aiohttp`、`alibabacloud-kms20160120`、`alibabacloud-tea-openapi`、`grpcio`、`protobuf`、`psutil`、`pycryptodome`、`pydantic>=2.10.4`

其中 `pydantic` 与本仓 `pydantic==2.11.7` 兼容（`>=2.10.4`）；`grpcio` 在离线环境需要对应平台的 wheel（Windows 开发机 / Linux 生产，**两边都要传**，见 `docs/internal_pypi_guide.md` 第 7 节「跨平台漏传」）。

`requirements.txt` 追加（放在「6. 配置管理与环境变量」段）：

```text
# Nacos 配置中心客户端（§39）。v1 HTTP API：nacos.NacosClient
# ⚠️ 3.0.0 / 3.0.1 / 3.0.2 已被 yank，禁止锁定
nacos-sdk-python==3.2.0
# Nacos 配置内容解析（YAML）。虽是传递依赖，但必须显式声明
pyyaml
```

**安装后必须执行**（项目既有约定，见 `requirements.txt` 末尾 otel 段的注释）：

```powershell
pip check          # 必须输出 "No broken requirements found."
```

---

## 6. 配置分层与优先级

```
                    ┌──────────────────────────────────────┐
   优先级 高 ──────▶ │ ① Nacos（仅白名单字段，且显式给出）    │
                    ├──────────────────────────────────────┤
                    │ ② 环境变量 / .env.dev / .env          │  ← 敏感项唯一来源
                    ├──────────────────────────────────────┤
   优先级 低 ──────▶ │ ③ core/config.py 代码默认值           │
                    └──────────────────────────────────────┘
```

规则：

1. **Nacos 只覆盖白名单内、且在配置内容中显式出现的键**。未出现的键不动 `settings`（保持 `.env` / 默认值）。
2. **白名单外的键一律忽略 + 告警**（`nacos.unknown_key`）。这是安全设计：防止有人把 `db_password` 之类塞进配置中心后被静默生效。
3. **Nacos 自身连接参数（地址、namespace、group、dataId、用户名、密码、开关）只能来自环境变量** —— 它们是「鸡生蛋」问题，不能放 Nacos。
4. 覆盖动作**只写 `settings` 实例属性**，不改 `Settings` 类定义、不改字段默认值 —— 保证「关掉 Nacos 即回到改造前」。

---

## 7. 热更白名单

### 7.1 准入规则（两条都满足才进）

| 规则 | 判据 |
|---|---|
| **R1 非敏感** | 不含密钥、口令、token、连接串、账号；泄露后不产生直接损失 |
| **R2 运行期读取** | 该字段在仓库中的**所有**读取点都在函数体内，不在导入期 / 初始化期 / 默认参数 / 类属性 |

**R2 的核验方法**（每个候选字段都要跑一遍）：

```powershell
# 列出该字段的全部读取点，逐个确认是否在函数体内
grep -rn "settings\.agent_tool_timeout_seconds" --include=*.py .
```

### 7.2 候选白名单（待逐项按 R2 核验）

| 分类 | 候选字段 | 备注 |
|---|---|---|
| Agent 预算与防护 | `agent_model_call_limit_enabled` / `agent_model_call_thread_limit` / `agent_model_call_run_limit` / `agent_repeat_call_guard_enabled` / `agent_repeat_call_max` | 开关与阈值，典型可热更 |
| 超时体系 | `agent_tool_timeout_seconds` / `agent_llm_timeout_seconds` / `agent_task_timeout_seconds` / `agent_request_timeout_seconds` / `agent_resume_timeout_seconds` / `agent_task_approval_timeout_seconds` | 调超时是最常见的线上应急动作 |
| 熔断与探测 | `agent_circuit_*`（阈值/窗口/冷却/半开/开关）、`agent_probe_*` | 熔断阈值热更是核心诉求 |
| 检索与缓存 | `parent_child_enabled` / `gold_chunk_boost_enabled` / `gold_chunk_max_promote` / `segment_store_enabled` / `cache_enabled` | ⚠️ `cache_similarity_threshold` 等在 `init_semantic_cache()` 冻结，**需重启**，不进白名单 |
| 意图识别 | `intent_gate_enabled` / `intent_slash_enabled` / `intent_embed_threshold` / `intent_llm_cache_confidence` | |
| 观测 | `langfuse_enabled` / `langfuse_sample_rate` / `langfuse_capture_io` / `langfuse_mask_enabled` / `langfuse_retrieval_capture` / `agent_metrics_enabled` | ⚠️ `init_langfuse` 在 import 期执行：改这些值**需重启**（bootstrap 在它之前，故启动时能生效，热更不能） |
| 审批 | `approval_wait_timeout` / `agent_insert_requires_approval` | ⚠️ 前者当前在 `approval_service.py:50` 冻结 |
| 限流（后续） | `rate_limit_*` 阈值 | 与 `docs/rate_limiting_design.md` §7.7 统一由 Nacos 下发 |

### 7.3 禁入清单（永远留在环境变量）

`db_*`、`jwt_secret_key`、`cos_secret_id/key`、`api_key`（DashScope）、`langfuse_public_key/secret_key`、`feishu_app_secret/encrypt_key/verification_token`、Nacos 自身的 `nacos_*` 连接参数。

### 7.4 需要改既有代码才能热更的 3 个点（**须先确认**）

以下改动会触碰他人代码，按项目「最小改动原则」需在实施前逐条确认：

| 文件:行 | 现状 | 建议改法 | 影响面 |
|---|---|---|---|
| `agent/approval/approval_service.py:50` | 模块级常量 | 改为函数内读 `settings.approval_wait_timeout` | 仅本模块 |
| `api/routes/knowledge.py:53` | 模块级常量 | 改为函数内读 `settings.document_summary_max_chars` | 仅本模块 |
| `prompt/prompt_storage.py:251` | 导入期拼接系统提示词 | 改为运行期拼接（或**明确放弃热更**，该项保持「需重启」） | 提示词构造，影响 Agent 行为，**建议本期不改** |

---

## 8. 应用侧接入设计

### 8.1 新增模块 `core/nacos_config.py`（唯一新增文件）

职责单一：**从 Nacos 取一份 YAML → 校验 → 覆盖 `settings` 的白名单字段 → 注册监听**。

对外接口（签名即契约，实施时不得偏离）：

```python
def bootstrap() -> None:
    """同步、幂等、绝不抛异常。
    在 app/main.py 中 settings 实例化之后、init_langfuse 之前调用。
    内部：nacos_enabled=False → 直接 return；连接失败/超时/解析失败 → 记日志并 return。"""

def start_watcher() -> None:
    """注册配置监听（回调在 SDK 线程执行）。失败降级为「只有启动期配置」。"""

def snapshot() -> dict:
    """供 /health?detailed 使用：{enabled, connected, source, applied_keys, config_md5, applied_at}"""

def shutdown() -> None:
    """移除监听、关闭客户端。lifespan 收尾调用。"""
```

### 8.2 校验模型：禁止裸 `setattr`

`Settings` 未开启 `validate_assignment`，直接 `setattr(settings, "agent_tool_timeout_seconds", "30")` 会把字符串塞进字段且**永不报错**。因此必须用独立模型做类型校验：

```python
class NacosOverrides(BaseModel):
    """白名单即字段定义；extra='forbid' 让写错的键直接报错而不是静默丢弃。"""
    model_config = ConfigDict(extra="forbid")

    agent_tool_timeout_seconds: int | None = None
    agent_llm_timeout_seconds: int | None = None
    # …… 逐字段与 §7.2 对齐
```

应用流程（**每次覆盖都走同一条路径，启动与热更共用**）：

```
raw(YAML 文本)
  → yaml.safe_load
  → NacosOverrides(**data)        # 类型校验 + 键名白名单（forbid）
  → 逐字段 setattr(settings, k, v)  # 仅非 None
  → 记录 applied_keys / config_md5 / applied_at
```

**校验失败的处理（关键）**：整体放弃本次覆盖、**保留旧值**、打 `nacos.apply_failed` 并告警。绝不出现「部分字段生效、部分字段是旧值」的中间态。

### 8.3 启动时序

```python
# app/main.py（示意，非最终代码）
from core.config import settings
from core.nacos_config import bootstrap

bootstrap()          # ← 插在这里：settings 之后、init_langfuse 之前

try:
    from agent.observability import init_langfuse, install_trace_logging
    ...
```

`lifespan` 中：

```
启动：bootstrap 已在 import 期完成 → start_watcher()（失败降级）
关闭：shutdown()
```

> 冒烟必须断言「`init_langfuse` 收到的是 Nacos 覆盖后的值」，否则 bootstrap 插错位置不会有任何报错 —— 只会**静默不生效**。

### 8.4 8 进程下的三个坑

| # | 坑 | 后果 | 处置 |
|---|---|---|---|
| 1 | **本地快照目录同名** | v1 客户端默认写 `${cwd}/nacos-data/snapshot`；8 个 worker 同 cwd → 并发写同一文件，快照可能损坏，进而在 Nacos 宕机时读到坏配置 | 快照/ failover 目录**按进程隔离**（如 `./data/nacos/<pid>/`），并加入 `.gitignore` |
| 2 | **生效时间差** | 8 进程各自收到推送，存在秒级不一致窗口 | 可接受（最终一致）；需要观测时看 `config_md5`（§10） |
| 3 | **日志混淆** | 8 份日志交错，排查时无法区分进程 | 日志必须带 `pid`（或 uvicorn worker id） |

---

## 9. 服务端部署

### 9.1 单机 Docker Compose（模板）

放在 `deploy/nacos/`（与 `deploy/langfuse/` 同风格），**本文档只给模板，实施时再落文件**：

```yaml
services:
  nacos:
    image: nacos/nacos-server:${NACOS_IMAGE_TAG:-v2.5.5}
    restart: always
    environment:
      MODE: standalone
      JVM_XMS: 512m
      JVM_XMX: 512m
      JVM_XMN: 256m
      # 鉴权：生产必须开启
      NACOS_AUTH_ENABLE: "true"
      NACOS_AUTH_TOKEN: ${NACOS_AUTH_TOKEN}                  # base64，≥32 字节
      NACOS_AUTH_IDENTITY_KEY: ${NACOS_AUTH_IDENTITY_KEY}
      NACOS_AUTH_IDENTITY_VALUE: ${NACOS_AUTH_IDENTITY_VALUE}
    ports:
      - ${NACOS_BIND_IP:-127.0.0.1}:8848:8848                # HTTP / OpenAPI / 控制台(2.x)
      # 9848 仅 v2(gRPC) 客户端需要，本方案用 v1，可不映射
    volumes:
      - nacos_data:/home/nacos/data
      - nacos_logs:/home/nacos/logs
    healthcheck:
      test: ["CMD-SHELL", "curl -fsS http://localhost:8848/nacos/v1/console/health/readiness || exit 1"]
      interval: 10s
      timeout: 5s
      retries: 12
      start_period: 40s

volumes:
  nacos_data:
  nacos_logs:
```

**部署要点：**

1. **不要用 `latest` 标签** —— Nacos 3.x 已把控制台迁到 8080 且需 Java 17，`latest` 会直接跳到 3.x。
2. **鉴权必须开**（`NACOS_AUTH_ENABLE=true`）。默认 token `SecretKey0123...` 是公开的默认值，**必须替换**。
3. **端口只对内网开放**。配置中心是「全站配置的钥匙」，暴露公网等于把开关交给外部。
4. **存储选型**：
   - 单机 + 内嵌 Derby：能跑，但 Derby 不适合生产（备份靠文件、无法平滑升集群）。
   - **建议接 MySQL**（`SPRING_DATASOURCE_PLATFORM=mysql` + `MYSQL_SERVICE_*`）：项目已有 MySQL 实例，可**同实例不同库**（如 `nacos_config`），首次需执行官方初始化 SQL。
   - 决策点见 §13 待确认事项。
5. **备份**：配置是「改一行影响全站」的东西，**必须有版本留痕 + 定期备份**。Nacos 自带配置历史版本（回滚到任意历史版本），这是选它的主要收益之一。

### 9.2 首次配置录入

控制台 → 命名空间（新建 `dev`/`test`/`prod`，**复制 ID**）→ group `LINGXI_AGENT` → dataId `lingxi-agent.yaml` → 类型 YAML → 内容只写白名单字段：

```yaml
# 灵犀 Agent 可热更配置（§39）。仅白名单字段有效，其余键会被忽略并告警。
agent_tool_timeout_seconds: 30
agent_llm_timeout_seconds: 60
agent_circuit_failure_threshold: 5
agent_probe_interval_seconds: 300
langfuse_sample_rate: 1.0
```

> 建议：把「当前 `.env.dev` 里对应的值」原样搬进 Nacos 作为初值，避免上线瞬间行为漂移。

---

## 10. 降级、容灾与可观测

### 10.1 故障矩阵

| 故障 | 行为 | 依据 |
|---|---|---|
| Nacos 不可达（启动时） | 用 `.env` + 默认值启动，记 `nacos.bootstrap_failed` | 配置中心不是启动依赖 |
| Nacos 不可达（运行中） | 保持当前 `settings` 不变；监听线程由 SDK 重试 | 避免「配置抖动导致行为抖动」 |
| Nacos 返回空 / dataId 不存在 | 等价于「无覆盖」，不报错 | 新环境初次接入的正常状态 |
| YAML 解析失败 / 类型不合法 / 出现白名单外键 | **整体放弃本次覆盖**，保留旧值 + 告警 | 绝不把非法值写进 `settings` |
| 监听丢失（服务端重启 / 网络闪断） | 兜底定时校验（§10.3） | v1 客户端不保证自动恢复 watcher |
| 快照文件损坏 | 只影响「Nacos 不可用时的兜底读取」，启动仍可用 `.env` | 快照是最后一级兜底 |

### 10.2 指标与日志

沿用 `agent/observability.py::metrics`，新增前缀 `nacos.*`：

| 指标 | 类型 | 标签 | 用途 |
|---|---|---|---|
| `nacos.apply` | counter | source(nacos/local) / result(ok/failed) | 覆盖成功/失败 |
| `nacos.unknown_key` | counter | key | 白名单外键告警 |
| `nacos.bootstrap_failed` | counter | reason | 启动期降级 |
| `nacos.watcher_lost` | counter | — | 监听脱钩 |

日志要求：
- **禁止打印配置全文**（白名单虽非敏感，但「配置内容 + 变更历史」本身就是攻击面）。
- 每条日志带 `pid`、`config_md5`、`applied_keys` 数量。
- 覆盖失败时打印**失败原因与键名**，不打印值。

### 10.3 兜底定时校验

v1 客户端的 watcher 在服务端重启后不保证自愈，因此加一层兜底（低频、开销可忽略）：

- 每 `nacos_fallback_check_interval_seconds`（默认 300s）用 `get_config()` 拉一次，比对 `config_md5`；
- 不一致则按 §8.2 流程重新覆盖，并记 `nacos.fallback_reload`；
- 拉取失败只记指标，不动 `settings`。

### 10.4 `/health?detailed`

新增 `nacos` 段（与既有 Langfuse 段同风格）：

```json
{
  "nacos": {
    "enabled": true,
    "connected": true,
    "source": "nacos",
    "applied_keys": 12,
    "config_md5": "9f2c…",
    "applied_at": "2026-12-04T10:15:30Z"
  }
}
```

**验证 8 进程一致性的方法**：连续请求 `/health?detailed` 若干次（负载均衡会轮询到不同 worker），比对 `config_md5` —— 全部相同即最终一致；出现多个值说明有进程脱钩。

---

## 11. 灰度与回滚

### 11.1 灰度步骤

1. **只读观察**：`nacos_enabled=true` 但配置内容**留空** → 断言 `applied_keys=0`、行为与改造前一致。
2. **单环境**：只在 `dev` namespace 录入 1~2 个低风险字段（如 `agent_probe_interval_seconds`），观察 24h。
3. **逐类放开**：按「超时 → 熔断阈值 → 检索开关 → 观测采样」的顺序扩字段。
4. **生产**：先 1 台机器（4 worker）开，另 1 台保持关闭，对比行为与指标。

### 11.2 回滚

| 层级 | 回滚方式 | 生效时间 |
|---|---|---|
| 单个字段 | Nacos 控制台回滚到历史版本 | 秒级 |
| 全部覆盖 | Nacos 配置内容清空 | 秒级 |
| 进程级 | `nacos_enabled=false` + 重启 | 分钟级 |
| 极端 | 停掉 Nacos 容器 | 立即（回落 `.env`） |

> 与项目既有约定一致：**所有开关必须有默认值且默认可关闭**，「关掉即回到改造前行为」。

---

## 12. 验收清单

冒烟脚本：`scripts/smoke_nacos_config.py`（沿用 `scripts/smoke_*.py` 既有风格）。

- [ ] `nacos_enabled=false` 时：不产生任何 Nacos 连接，`settings` 与改造前逐字段一致
- [ ] bootstrap 插在 `init_langfuse` 之前：`init_langfuse` 收到的是覆盖后的值
- [ ] 白名单字段覆盖成功，类型正确（int/float/bool 不被 YAML 解析成字符串）
- [ ] 白名单外键被忽略且产生 `nacos.unknown_key`
- [ ] 类型非法（如 `agent_tool_timeout_seconds: "abc"`）→ 整体不覆盖、旧值保留、有告警
- [ ] Nacos 不可达时服务正常启动，`source=local`
- [ ] Nacos 宕机后配置变更不再生效，但业务不中断
- [ ] 8 worker 下 `/health?detailed` 的 `config_md5` 全部一致
- [ ] 快照目录按 pid 隔离，8 进程无同文件写冲突
- [ ] `pip check` 输出 `No broken requirements found.`
- [ ] 私有源已同步 `nacos-sdk-python` 及其全部传递依赖（含 Linux + Windows 双平台 wheel）
- [ ] 敏感字段（`db_password` / `jwt_secret_key` / `api_key` / `langfuse_secret_key`）不出现在 Nacos 配置中
- [ ] 日志中无配置全文、无敏感值

---

## 13. 风险与待确认事项

| # | 事项 | 说明 |
|---|---|---|
| 1 | **`nacos-sdk-python` 3.2.0 是否仍含 v1 模块** | 必须安装后实测；不可用则退 2.0.11 |
| 2 | **存储：Derby 还是 MySQL** | 建议 MySQL（同实例不同库）；需确认运维是否接受新增库与初始化 SQL |
| 3 | **§7.4 的 3 处冻结点是否允许改** | 涉及他人代码，需逐条确认；不改则对应字段「仅启动期生效」 |
| 4 | **YAML 还是 JSON** | 建议 YAML（可注释）+ 显式声明 `pyyaml`；若要求零新增依赖则改 JSON |
| 5 | **白名单最终清单** | §7.2 是候选，需按 R2 逐字段核验读取时机后才能定稿 |
| 6 | **Nacos 部署位置** | 与应用同机 / 独立主机 / 与 Langfuse 同 compose？影响 `nacos_server_addr` 与端口暴露策略 |
| 7 | **是否需要配置变更审批** | Nacos 支持权限控制（只读/读写账号分离），生产建议应用账号**只读** |
| 8 | **v1 回调参数签名** | 以安装后的 SDK 源码为准，不照抄网络示例 |

---

## 14. 变更记录

| 日期 | 版本 | 变更 |
|---|---|---|
| 2026-12-04 | v1.0 | 初稿：服务端 2.5.5 + 客户端 v1(HTTP)、白名单与禁入清单、8 进程注意事项、降级与验收 |
