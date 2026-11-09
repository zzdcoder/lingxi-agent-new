# 知识库文档列表：表设计与接口（§37）

> 对应前端 `D:\lingxi-agent-portal\src\pages\KnowledgeBasePage.tsx`（知识库维护 · 文档）
>
> 结论先行：这张页面此前**没有任何后端数据源**，整页是 `MOCK_DOCS` 硬编码。
> 本文记录新增的 `knowledge_document` 表、接口清单、以及功能实现优先级。

## 0. 页面功能盘点（改造前）

| 功能 | UI | 数据/交互 | 结论 |
|---|---|---|---|
| 文档列表 | ✅ | `MOCK_DOCS` 硬编码 | ❌ 无后端 |
| 搜索 | ✅ | 前端本地 filter mock | ❌ 改为服务端分页搜索 |
| 排序（上传时间/名称/召回次数） | ✅ | 前端本地 sort mock | ❌ 改为服务端排序 |
| 排序方向切换 | ✅ 按钮 | **无 onClick** | ❌ 是纯装饰 |
| 筛选标签「全部」 | ✅ 静态 | **无 onClick** | ❌ 无状态筛选 |
| 分页 + 每页 10/25/50 | ✅ | 前端本地 slice mock | ❌ 改为服务端分页 |
| 多选 / 全选 | ✅ | 前端 state | ⚠️ 仅 UI，无批量动作 |
| 批量操作栏（7 个按钮） | ✅ | **全部空 onClick** | ❌ 全未实现 |
| 行内预览（▶） | ✅ | **空 onClick** | ❌ |
| 行内更多（⋯） | ✅ | **空 onClick** | ❌ |
| 元数据面板 / 新建元数据 | ✅ | 真实接 `/api/metadata` | ✅ 本来就通，保留 |
| 添加文件 | ✅ | 跳转创建页 | ✅ 本来就通，保留 |
| 字符数 / 召回次数 / 状态 | ✅ 列 | 全是 mock 值 | ❌ 无字段可存 |

## 1. 为什么需要新建一张表

改造前，系统里**没有「一篇文档」这一层的实体**：

| 表 | 粒度 | 缺什么 |
|---|---|---|
| `uploaded_files` | 上传记录 | 没有分段模式、字符数、状态、召回次数 |
| `document_segment` | **块**级别 | 一篇文章几十上百行，不能直接当列表数据源 |
| `metadata_definitions` | 字段定义 | 不是文档 |

所以「已启用 / 已禁用 / 已归档」「召回次数」无处可存，列表只能 mock。

## 2. 表结构

`knowledge_document`（模型：`models/document_model.py`），**一行 = 一篇已向量化文档**：

| 列 | 说明 |
|---|---|
| `doc_id` | **唯一键**，与 `document_segment.doc_id` 同口径（新数据即 `file_id`） |
| `file_id` | 上传记录 id（下载用） |
| `original_name` / `file_type` | 名称列、图标 |
| `segment_mode` | `general` / `parent_child` → 前端显示「通用 / 父子」 |
| `char_count` | 字符数列（前端格式化为 `5.2k`） |
| `chunk_count` | **真正写进向量库的点数**（检索单元数） |
| `parent_count` | 父块数（仅父子模式） |
| `recall_count` | 召回次数，检索命中后累加 |
| `status` | `active` / `disabled` / `archived` |
| `vector_status` | `success` / `failed` / `pending` |
| `vector_error` | 失败原因（排查用） |
| `summary` | 「生成摘要」写入 |
| `auth_option` / `create_username` | 权限，与分段表/向量 payload 同口径 |
| `belong_domain` / `doc_metadata` | 领域、用户填的业务元数据（JSON） |
| `cos_key` / `cos_url` / `size` | 下载与体积 |
| `vectorized_at` / `created_at` / `updated_at` | 时间列 |

### 两个容易踩的设计点

**① `vector_status` 与 `status` 必须分开**

- `vector_status` = 「这篇有没有成功进检索」；
- `status` = 「用户让不让它参与检索」。

混成一个字段会互相污染：向量化失败被显示成「已禁用」，用户会去点「启用」，
点了也没用（根本没有向量）。

**② upsert 不覆盖 `status` 与 `recall_count`**

重新处理同一份文件是常规操作（换切分参数、修正文）。如果 upsert 顺手把
`status` 重置为 `active`，用户之前显式禁用的文档会在一次「重新上传」后
**悄悄复活并参与检索** —— 属于静默的行为变化。

## 3. 接口清单

前缀 `/api/knowledge/documents`，路由文件 `api/routes/knowledge.py`。

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `` | 列表：`page` / `page_size` / `keyword` / `status` / `sort_by` / `order` |
| GET | `/counts` | 各状态计数（筛选标签角标） |
| GET | `/{doc_id}` | 详情 + 分块（`chunk_limit`） |
| PATCH | `/{doc_id}/status` | 单个状态变更 |
| POST | `/batch/status` | 批量状态变更 |
| POST | `/batch/delete` | 批量删除 |
| DELETE | `/{doc_id}` | 单个删除 |
| GET | `/{doc_id}/download` | COS 预签名下载链接（1 小时） |
| POST | `/{doc_id}/summary` | 生成摘要（LLM） |

⚠️ **静态路径必须定义在 `/{doc_id}` 之前**：否则 `/counts` 会被当成
`doc_id="counts"` 去查库，表现为「统计接口返回 404 文档不存在」。

### 批量操作为什么不做「全成功或全失败」

批量删除里只要有一篇的向量清理失败，整批回滚会让用户反复重试同一批、
永远删不完其余文档。所以逐条返回：

```json
{ "succeeded": ["d1", "d2"], "failed": [{"doc_id": "d3", "error": "..."}] }
```

前端只把失败项留在选中状态，直接重试即可。

## 4. 删除的级联顺序（不能反）

```
向量库点  →  document_segment 行  →  knowledge_document 行
```

两个方向的失败后果不对称：

- 先删向量、失败就抛错：MySQL 一行不动，最坏是「文档还在」，可重试；
- 反过来先删 MySQL、再删向量失败：库里会出现一篇**列表里看不见、却仍被检索命中**
  的幽灵文档，用户无法通过任何界面操作清掉它。

## 5. 禁用/归档必须真的退出检索

向量库的 payload **没有文档状态字段**，`status=disabled` 只改了 MySQL。
不后过滤的话，用户点了「禁用」，这篇文档仍然会被检索命中并出现在答案里 ——
按钮等于装饰品。

实现：`RAGConversationService._filter_inactive_documents`，在检索后、
父块回填前剔除命中（`ingestion/document_store.py::load_inactive_doc_ids_cached`）。

- 禁用集合带 **30 秒进程内缓存**：多 worker 下靠进程内失效通知会变成
  「行为取决于请求落到哪个 worker」，30 秒延迟对低频人工操作可接受且各 worker 一致。
- 读取失败 → 按空集合处理（宁可多召回，不能让问答失败）。
- 缺 `doc_id` 的命中无法判定状态 → **保留**。

## 6. 召回次数

- **累加**而非覆盖；同一文档在一次检索里命中多次只 `+1`（父块与子块同属一篇）。
- 用**独立会话**（`bump_recall_counts_isolated`）：检索发生在问答主链路中间，
  在调用方事务里 commit 会把不该提交的中间状态一起提交掉。
- 任何异常都吞掉，绝不影响问答。

## 7. 开发优先级（按难易）

| 优先级 | 内容 | 说明 |
|---|---|---|
| **P0** | 建表 + 入库落库 + 列表接口 | 没有它页面永远是 mock |
| **P1** | 状态变更（单个/批量）、删除（级联）、详情分块 | 页面主要交互 |
| **P2** | 召回统计、下载、生成摘要 | 列数据与辅助功能 |
| **P3** | 禁用文档退出检索 | 语义正确性，容易被漏掉 |

## 8. 历史数据回填

```bash
.venv/Scripts/python.exe scripts/backfill_knowledge_documents.py
```

- 幂等：`create_all` 只建缺失表；回填**只插入不存在的 `doc_id`**，
  不覆盖用户改过的 `status` / `recall_count`。
- `segment_mode` 在分段表里**没有独立列**（`_LIFTED_KEYS` 把它从 JSON 剔除却没落列），
  只能按「有没有父块」反推。
- 只在向量库、从未落分段表的老数据（§35 之前）**无法回填**，需重灌一次。

## 9. 回归

```bash
# 存取层（upsert/列表/计数/权限/状态/召回/删除/统计口径）
.venv/Scripts/python.exe scripts/smoke_document_store.py

# 禁用过滤 / 降级 / 召回去重 / 缓存
.venv/Scripts/python.exe scripts/smoke_document_retrieval_filter.py

# 接口层（真实 MySQL + TestClient，跳过鉴权）
.venv/Scripts/python.exe scripts/smoke_knowledge_api.py
```

## 10. 前端改动

- 新增 `src/services/knowledge.ts`（类型 + 9 个接口封装）。
- `KnowledgeBasePage.tsx` 去掉 `MOCK_DOCS`，接真数据：
  搜索防抖 300ms、服务端分页/排序/方向、状态筛选（带计数）、
  行内预览（分块树）、行内菜单（启用/禁用/归档/摘要/下载/删除）、
  批量操作栏全部接上、加载/错误/空态、操作后自动刷新。

## 11. 未做

- 文档级**元数据值编辑**（只展示定义与新建定义；批量「元数据」按钮打开的是字段面板）。
- 文档详情里没有「重新切分」入口。
- 召回次数只统计「命中篇数」，没有按时间窗口的趋势。
