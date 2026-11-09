# 内网私有依赖源：架构与增量同步方案

> 目标：开发 / 测试 / 生产三套环境都从**同一个内网源**拉依赖；开发新增依赖时先上传到源；
> 依赖文件变化时环境能**增量对齐**，不重复装、不联网、可回滚。
>
> 一句话结论：**私有源必须有；「启动时自动 pip install」不要做**，改成「部署期增量安装 + 启动期校验」。

---

## 1. 你要的东西拆成两件事

| 事项 | 你的设想 | 建议做法 |
|---|---|---|
| 内网依赖仓库 | 建一个仓库，所有环境都从它拉 | ✅ 完全正确，但要分 **proxy 源 + 分层 hosted 源**（§2） |
| 新增依赖先上传 | 开发机上 `pip download` 后上传 | ✅ 正确，但要区分 **dev 源 → release 源** 的晋升（§6） |
| 启动时按 requirements 增量检测 | 启动时发现新依赖就去拉 | ⚠️ **检测可以，拉取不行**：检测放启动期，安装放部署期（§5） |

---

## 2. 仓库怎么建：一个 proxy + 三个 hosted

```
                    ┌──────────────────────────────────────────┐
   外网（仅平台组）  │  pypi-proxy（只读，自动缓存 pypi.org）      │
        │           └───────────────┬──────────────────────────┘
        │ pip download              │ 缓存命中后内网可用
        ▼                           ▼
  ┌──────────────┐        ┌─────────────────────────┐
  │ 开发机        │ twine  │  pypi-hosted-dev        │ ← 新依赖先落这里
  │ (可上网)      │───────▶│  （开发自测，随意重传）   │
  └──────────────┘        └───────────┬─────────────┘
                                      │ 验收通过后晋升（人工/脚本）
                                      ▼
                          ┌─────────────────────────┐
                          │  pypi-hosted-release    │ ← 测试/生产只读这里
                          │  （禁止覆盖，需 hash 校验）│
                          └───────────┬─────────────┘
                                      │
                     ┌────────────────┴───────────────┐
                     ▼                                ▼
              测试环境 venv                      生产环境 venv / 镜像
```

关键点：

1. **`pypi-proxy` 必须有缓存能力**（Nexus / devpi / Artifactory 都自带）。第一次有人拉某个包时它去外网取并缓存，
   之后就纯内网。这能省掉 80% 的「手动下载 + 上传」工作量 —— 只有外网完全隔离时才必须全手动。
2. **dev 与 release 必须分开**。否则开发把自己试的 `numpy==2.5.0rc1` 传上去，测试环境一 `pip install` 就装到了 rc 版，
   而生产锁的是 2.4.6，三方版本漂移。分层是为了让「谁能装什么」由仓库权限保证，而不是靠人的自觉。
3. release 源设 **不可覆盖（no redeploy）+ 只读权限**，并开启 `--require-hashes`（§5.3）。
   「同一个版本号被覆盖成不同内容」是供应链攻击和诡异故障的头号来源。

### 2.1 选型对比（团队 3~20 人量级）

| 方案 | 优点 | 缺点 | 适合 |
|---|---|---|---|
| **Nexus Repository OSS** | 一个服务管 pypi/npm/maven/docker；proxy+hosted+group 模型清晰；权限细 | Java 应用，吃内存（建议 2C4G）；UI 略重 | **推荐**，尤其还要管 Docker 镜像 |
| **devpi**（Python 原生） | 就是给 pip 设计的；`index` 继承链天然适合 dev→prod；`devpi push` 一行晋升 | 只管 Python；文档偏少 | 纯 Python 团队，更轻 |
| pypiserver | 最简单，一个进程 | 无 proxy 缓存、无权限体系、无晋升 | 一次性交付/极小编制 |
| 静态目录 + nginx | 把 wheel 扔目录，`--find-links http://…` | 无 PEP 503 索引（要自己生成 `/simple/`）、无鉴权 | 应急，不建议长期 |

> 本项目已有 `deploy/langfuse/docker-compose.yml` 在用 Docker，后续大概率也要同步镜像 →
> **直接上 Nexus** 更省事：pypi 与 docker 两个 repository 一套账号体系。

---

## 3. 依赖文件怎么分层：`.in` → `lock` → 环境

现在 `requirements.txt` 里混着「直接依赖」和「顺手写的版本」，还有 8 个包没钉版本
（`pypdf` / `sentence-transformers` / `numpy` / `pydantic-settings` / `python-docx` /
`modelscope` / `apscheduler>=3.10,<4` / `langfuse>=5,<6`）。这在单机开发时无所谓，
多环境 + 私有源时就是**不可复现**的根源。

建议拆成三层：

```
requirements.in          # 人写的直接依赖（可留区间，带业务注释）
        │  pip-compile --generate-hashes
        ▼
requirements.lock.txt    # 机器生成，含全部传递依赖 + hash（唯一的安装依据）
        │
        ├── 开发/测试：pip install -r requirements.lock.txt --index-url …/pypi-hosted-dev/simple
        └── 生产：      pip install -r requirements.lock.txt --require-hashes --index-url …/pypi-hosted-release/simple
```

- **lock 文件必须入库**，且**必须由 CI 生成**（避免「谁的机器上 freeze 的」这种不可考来源）。
- 已生成一版可用的基线：`scripts/offline/requirements.lock.txt`（176 项，来自当前 `.venv`）。
- 注意 `torch==2.6.0+cpu` 这种 local version 在私有源里能正常上传/安装，但它**只在**
  `download.pytorch.org/whl/cpu` 有货 → 必须有人把它下好传到 hosted 源，proxy 缓存不到。

---

## 4. 环境侧怎么配（配一次，之后零心智负担）

配置文件位置（pip 会自动读，不用每个命令带参数）：

| 环境 | 路径 |
|---|---|
| Linux/macOS | `/etc/pip.conf`（全局）或 `~/.config/pip/pip.conf` |
| Windows | `%APPDATA%\pip\pip.ini` 或 `<venv>\pip.ini` |
| Docker 镜像 | `/etc/pip.conf`（在 Dockerfile 里 COPY 进去） |

模板见 `deploy/pip/pip.conf.example`（Linux）与 `deploy/pip/pip.ini.example`（Windows）。

生产镜像的关键是**把源地址焊进镜像**，不依赖开发者本机配置：

```dockerfile
COPY deploy/pip/pip.conf /etc/pip.conf
RUN pip install --no-cache-dir -r requirements.lock.txt --require-hashes
```

> 反过来，**不要**在代码里 `subprocess pip install`，也不要让开发者各自设 `PIP_INDEX_URL`。
> 「环境行为取决于谁的机器」是所有依赖事故的共同起点。

---

## 5. 增量检测：检测放启动期，安装放部署期

### 5.1 为什么「启动时自动装」不要做

| 问题 | 具体后果（都会在真实环境发生） |
|---|---|
| **并发** | uvicorn `--workers 4` → 4 个进程同时往同一个 venv 装，互相覆盖 `.dist-info`，症状是「随机 import 失败，重启就好」 |
| **时序** | 装包发生在 `on_event("startup")` 里，此时端口已监听/健康检查已通过，流量已经进来了，服务却还在改自己的依赖 |
| **不可回滚** | 装到一半失败（内网源抖动 / 磁盘满 / 缺系统库），环境处于**半安装**状态，没有任何事务能回滚 |
| **不可预测的启动时间** | 冷启动可能几十秒到几分钟，K8s 的 readiness/liveness 探测直接判死并反复重启，形成循环 |
| **权限** | 生产进程用户通常没有 venv 写权限（这是对的）；要让它能装，就得放开权限 —— 等于把供应链入口交给运行时 |
| **不可复现** | 同一个镜像/同一台机器，两次启动可能装出不同结果（源上包被覆盖、缓存状态不同），排查时无法还原现场 |
| **拖慢一切** | 本地开发每次热重载都跑一遍 `pip install`，即使什么都不装也要 1~3s（pip 自身解析开销） |

**「增量检测」的真正价值不是「自动装」，而是「早知道不一致」。** 所以：

- 检测 → 启动期，**不一致就 fail-fast**（服务不启动，比带着错依赖跑起来生产脏数据好）；
- 安装 → 部署期（CI / 部署脚本 / Dockerfile 层），有日志、有锁、可重试、可回滚。

### 5.2 正确的增量粒度：lock 的 hash，不是「逐个包比对」

```
lock 文件 sha256 ──► 与 .deps/state.json 里记录的值比
                      │ 相同 → 空转返回（<1s，不访问网络）
                      │ 不同 → pip install -r lock（pip 自己只下载缺的包，这本身就是"增量"）
                      ▼
              安装成功后记录：lock hash + pip freeze 快照（用于发现"有人手动改过 venv"）
```

逐包比对是错的：版本约束的表达形式太多（`>=`、`extras`、`; python_version`），
自己解析只会得出与 pip 不一致的结论。**hash 是唯一可靠判据**，而「只下载缺的包」pip 已经做得很好。

### 5.3 落地：`scripts/offline/deps_sync.py`

```bash
# 部署期（CI / 部署脚本）：变了才装，没变 1 秒内返回
python scripts/offline/deps_sync.py --index-url http://nexus.internal/repository/pypi-hosted-release/simple

# 启动期（run.py 里或 systemd ExecStartPre）：只校验，不一致 exit 2
python scripts/offline/deps_sync.py --check && python run.py

# 先看会装什么
python scripts/offline/deps_sync.py --dry-run

# 生产：强制 hash 校验
python scripts/offline/deps_sync.py --require-hashes
```

它做的事（都是上面那些坑的对症处理）：

- **跨进程文件锁**（`msvcrt`/`fcntl`）：多 worker 并发启动只有一个真安装，其余等锁后跳过。
- **锁后二次判断**：等锁的进程醒来先重读状态，避免「排队装同一份依赖」。
- **环境漂移检测**：lock 没变但 `pip freeze` 快照变了 → 明确告警「有人手动改过 venv」，而不是静默重装掩盖。
- **安装后 `pip check`**：版本冲突在这里暴露（本项目最容易踩的是 opentelemetry 家族版本错配）。
- **状态落盘** `.deps/state.json`：可审计、可对比、可直接删掉重来。

接入 `run.py` 的推荐方式（**失败即不启动**）：

```python
# run.py，在 uvicorn.run 之前
rc = subprocess.call([sys.executable, "scripts/offline/deps_sync.py", "--check"])
if rc == 2:
    sys.exit("依赖与 requirements.lock.txt 不一致，请先执行 deps_sync.py 或重新部署")
```

> 如果你的部署形态是 Docker 镜像，连 `--check` 都可以省：镜像构建期装完就固化了。
> 需要 `--check` 的是**物理机 / 虚拟机 + venv** 这种「代码更新了但环境不动」的场景。

---

## 6. 新增一个依赖的标准流程（5 步）

```bash
# 1) 开发机：改 requirements.in 并锁定（需要能出网或能连 proxy 源）
pip install pip-tools
pip-compile --generate-hashes -o requirements.lock.txt requirements.in

# 2) 下载到本地（必须指定目标平台！torch/greenlet 等是二进制包）
pip download -r requirements.lock.txt -d ./new-wheels \
    --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.11 --abi cp311

# 3) 上传到 dev 源（必须先上传再提交 lock，否则别人 pip install 会 404）
python scripts/offline/upload_to_repo.py --dir ./new-wheels \
    --url http://nexus.internal/repository/pypi-dev/ --username deploy --password '***'

# 4) 开发/测试环境验证（在测试环境跑一遍冒烟，确认新依赖不破坏链路）
python scripts/offline/deps_sync.py --index-url http://nexus.internal/repository/pypi-dev/simple

# 5) 验收通过 → 晋升到 release 源，再合并 lock 变更
#    Nexus：对 dev 包执行「Move to repository pypi-hosted-release」
#    devpi： devpi push <pkg>==<ver> prod
```

**顺序不能反**：先上传、后提交 lock。反了会出现「CI 拿最新 lock 去装，源上还没有这个包」→ 全员红。

---

## 7. 私有源的坑（按遇到概率排序）

1. **传了但 pip 找不到** —— 用 `cp` 把 wheel 复制进目录是最常见的错。必须走 `twine upload` 或 Nexus UI，
   `/simple/` 索引才会更新。验证：`pip index versions <包名> --index-url http://…/simple/`。
2. **409 已存在** —— Nexus 的 hosted repo 默认不允许 redeploy。批量补包时加 `--skip-existing`。
   若确实要覆盖（只该发生在 dev 源），去 repo 设置里开 `Allow redeploy`。
3. **404** —— `--repository-url` 写成了 `/simple/`。上传地址是 repository 根，`/simple/` 是 pip 读的地址。
4. **http 源要 `trusted-host`** —— 否则 pip 直接拒绝（`WARNING: The repository located at … is not a trusted host`）。
   正确做法是给内网源配 HTTPS 证书，`trusted-host` 只是过渡。
5. **跨平台漏传** —— 开发 Windows、生产 Linux，只传了 `win_amd64` 的 wheel。私有源不会替你下别的平台，
   必须按目标平台 `pip download`。`upload_to_repo.py` 会打印平台标签分布，便于核对。
6. **`--require-hashes` 的隐藏要求** —— 一旦开启，**所有**依赖（含间接依赖）都必须带 hash，且不能用
   `>=` 这类区间。所以 lock 必须是 pip-compile 生成的完整文件，不能是手写 requirements.txt。
7. **proxy 源第一次拉取仍要出网** —— 内网完全隔离时 proxy 起不到作用，只能走「外网机下载 + 上传」。
   这个决策要提前确认：**内网是「无外网」还是「只能过代理」**，方案完全不同。
8. **镜像源与私有源混用** —— `extra-index-url` 混用公网镜像时，pip 有依赖混淆风险（同名包可能来自公网）。
   生产只配 `index-url`（单一 release 源），不配 `extra-index-url`。

---

## 8. 本项目落地清单

- [ ] 确认网络形态：内网「完全隔离」还是「可过代理」→ 决定 proxy 源是否有用
- [ ] 部署 Nexus（或 devpi），建 `pypi-proxy` / `pypi-hosted-dev` / `pypi-hosted-release` 三个 repo
- [ ] 把 `scripts/offline/requirements.lock.txt` 里的 176 个包传到 dev 源（`upload_to_repo.py --skip-existing`）
- [ ] 单独处理 `torch==2.6.0+cpu`（PyPI 没有，须从 `download.pytorch.org/whl/cpu` 下）
- [ ] 三个环境分别放 `pip.conf` / `pip.ini`（模板在 `deploy/pip/`）
- [ ] 部署脚本接 `deps_sync.py`；`run.py` 启动前接 `--check`
- [ ] 验收：改一次 lock（加个包）→ 部署 → 只有新增的包被下载；再部署一次 → 1 秒内跳过
