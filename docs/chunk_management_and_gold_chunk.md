# 分块管理与 gold chunk（§38）

> 对应前端 `KnowledgeChunksPage.tsx`（文档详情 · 分块管理）
>
> 本文回答三件事：**chunk 级操作在向量库上可不可行、会不会破坏检索**；
> **gold chunk 怎么做**；**普通分块与父子分块怎么区分展示**。

## 0. 页面功能

| 区域 | 功能 | 实现 |
|---|---|---|
| 顶部 | 返回、文档名、分段模式、文档状态（启用/禁用/归档）、下载、摘要、删除文档 | ✅ |
| 左列表 | 分页、搜索、筛选（全部/已启用/已禁用/gold）、全选、批量操作 | ✅ |
| 每条分块 | 编辑正文、删除、启用/禁用、gold 标记、展开/收起、召回次数、已编辑角标 | ✅ |
| 右面板 | 文档信息（名称/大小/上传/更新/来源）、技术参数（分段规则/长度/数量/父 child/召回/gold/禁用） | ✅ |
| 顶部「添加分段」 | 手动新增分块 | ⛔ 未做（置灰 + 提示），见 §7 |

## 1. 可行性评估：向量库操作

核心约束：**点 ID 永远是 `point_id_of(chunk_id)`**（`uuid5`），所有操作按 id 定位，
不重建集合、不换 id。换 id 会让同一段内容被召回两次，且按 chunk_id 的删除全部失配。

| 操作 | 向量库动作 | 需要重算向量 | 成本 | 风险 | 结论 |
|---|---|---|---|---|---|
| 改**子块**正文 | upsert 同一个 id（新 dense + sparse） | ✅ 1 次 embedding | 一次 API 调用（~百毫秒） | 要保证 MySQL 不先改（否则分叉） | ✅ 可行 |
| 改**父块**正文 | **不动向量库** | ❌ | 0 | 父块不参与召回，改它不影响命中；但子块仍是旧文本 | ✅ 可行，需提示 |
| 删分块 | 按 point id `delete` | ❌ | 0 | 父块要级联子块，否则留孤儿 | ✅ 可行 |
| 启用/禁用 | `set_payload` 局部字段 | ❌ | 0 | 见 §2 的 payload 陷阱 | ✅ 可行 |
| gold 标记 | `set_payload` 局部字段 | ❌ | 0 | 无 | ✅ 可行 |

### 1.1 为什么改正文只重算那一个块

整篇重灌一次的成本 ≈ N 次 embedding + N 次写入，而用户可能只想改一个错别字。
单块 upsert 的代价是常数级，且因为 id 不变，其它块、引用关系、gold 标注全部不受影响。

### 1.2 父块为什么不能碰向量库

§35 之后父块**不向量化**（只落 MySQL）。如果编辑父块时顺手 `upsert` 一个新点，
父块会开始参与召回 —— 它又大又少，会挤掉精确子块，父子检索的语义当场混乱。
所以 `upsert_chunk_point` 先 `retrieve` 判断点是否存在，**不存在就返回 False**，
由调用方只改 MySQL。

## 2. 一个必须知道的陷阱：`set_payload` 的嵌套语义（已实测）

这是本次最容易踩、后果最严重的地方：

```python
# ❌ 方式 A：点号路径
client.set_payload(payload={"metadata.chunk_enabled": False}, points=[pid])
```
→ 不会写进嵌套的 `metadata`，而是在 payload **顶层**造一个字面键
`"metadata.chunk_enabled"`。过滤条件写 `metadata.chunk_enabled` 永远查不到，
payload 里还多一个垃圾键。

```python
# ❌ 方式 B：嵌套对象
client.set_payload(payload={"metadata": {"chunk_enabled": False}}, points=[pid])
```
→ **整个 metadata 对象被替换**，`doc_id` / `auth_option` / `create_username` 全部丢失。
点还在、正文还在，但权限过滤与文档归属当场失效 —— **没有任何报错**。

实测结果（副本上跑）：

```
方式 A：顶层 keys = ['metadata', 'metadata.chunk_enabled', 'page_content']  # 垃圾键
方式 B：metadata keys 数量 = 2 ['chunk_enabled', 'is_gold']                  # doc_id 没了
```

**正确做法**：读出来 → 合并 → 整个 metadata 写回（`update_chunk_metadata`）。
回归 `scripts/smoke_chunk_vector_ops.py` 专门断言「doc_id / auth_option 必须保留」。

## 3. 怎么保证「不破坏正常检索」

四条互不替代的保证：

**① 过滤只用 `must_not`，绝不用 `must` 正向条件**

判断「块被禁用」的条件是 payload 里 `metadata.chunk_enabled == False`。
绝大多数块**没有**这个字段（只有被禁用过的才写）。
如果用 `must: chunk_enabled == True`，所有历史点会瞬间检索不到 ——
症状是「功能上线后知识库什么都答不出来」，不报错、极难定位。
和 §34 的 `is_parent` 是同一个坑。

**② 在 Qdrant 过滤阶段排除，而不是检索后丢弃**

后过滤（取完 top_k 再删）会让「禁用了几十个块」的文档只剩两三条结果，
而且用户不知道少了。过滤阶段排除是**把位置让给其它块**，召回质量不变。

**③ 写操作顺序：先向量、后 MySQL**

向量写失败 → MySQL 一行不动，用户重试即可。
反过来的失败会留下「MySQL 是新文本、检索命中旧文本」的分叉，
表现为"改了没用"，且没有任何报错。

**④ 改完必须清缓存**

语义缓存（相同问题复用旧答案）与检索缓存（相同查询复用旧文档集），
任意一个没清，用户改完去提问看到的还是旧内容。
`_invalidate_caches()` 两处都清，失败只告警不阻断。

## 4. 父子分块 vs 普通分块的展示

| | 通用模式 | 父子模式 |
|---|---|---|
| 分页单位 | 分块 | **父块** |
| 列表项 | 扁平分块 | 父块 + `children` 嵌套 |
| 页头计数 | 分块总数 | 父块数 + 检索单元数 |
| 筛选 | 直接筛分块 | 父块命中 **或** 有命中的子块 |
| 编辑父块 | - | 只改 MySQL，提示"子块未重切" |

**为什么分页单位必须是父块**：按扁平分块分页时，第 1 页可能只有父块、
第 2 页只剩零散子块，用户看到的是「一堆没有上下文的碎片」。
一个父块 7 个子块的话，翻 10 页才看完 10 个语义单元。

**为什么筛选要看子块**：用户点「已禁用」，想看到的是被禁用的块 ——
而父子模式下被禁用的往往是个子块，父块自身仍是启用的。
只拿条件去匹配父块，结果是「筛已禁用 → 列表空空」，用户以为数据丢了。
（这个 bug 在实现时真的出现了，回归里专门有一条断言守着。）

## 5. gold chunk 方案

### 5.1 它是什么

用户人工认可的「高质量片段」。价值有两层：

1. **检索**：小幅提升排序位置；
2. **评估/导出**：作为标准样本集 —— 这是更重要的用途。能做人工标注的样本，
   说明知识库已经进入可治理阶段，可以直接拿 gold 集合做召回评估的 ground truth。

### 5.2 后端实现

- 数据：`document_segment.is_gold`（MySQL 事实源）+ Qdrant `metadata.is_gold`（检索用）。
- 接口：`PATCH /{doc_id}/chunks/{chunk_id}/gold`、`POST .../batch/gold`。
- 检索：`_apply_gold_promotion(docs, max_promote)`
  —— **在已召回的候选内部最多上移 N 位**，默认 `N=2`。

**为什么是「有界上移」而不是分数加权**：

加权需要每一路的原始分数，而 RRF 融合后的分数尺度（≈0.016）与 reranker 的
0~1 尺度完全不同 —— 同一个权重在一套链路里刚好、在另一套里就把相关性掀翻。
「最多上移 N 位」与分数尺度无关，而且：

> **召回集合一个都不变**，它只能在已召回的候选里调整顺序。
> 因此这个机制在数学上不可能降低召回率，最坏情况是把一条 gold 块从第 8 位挪到第 6 位。

配置：

```python
gold_chunk_boost_enabled: bool = True   # False = 纯标注，完全不影响检索
gold_chunk_max_promote: int = 2         # 0 = 等于关闭
```

### 5.3 前端 UI

- 每条（含子块）右侧一颗星：未标记为空心灰、已标记为实心琥珀；
- 「开始标注 →」进入标注模式：顶部出现提示条，未标记的星加琥珀描边，
  引导用户逐条点选；
- 筛选下拉里有「gold 片段」，可直接查看/批量取消；
- 批量栏支持「gold / 取消 gold」。

## 6. 数据模型与接口

### 6.1 表变更（`document_segment`）

```sql
ALTER TABLE document_segment
  ADD COLUMN is_gold TINYINT(1) NOT NULL DEFAULT 0,
  ADD COLUMN chunk_recall_count INT NOT NULL DEFAULT 0,
  ADD COLUMN is_edited TINYINT(1) NOT NULL DEFAULT 0,
  ADD INDEX idx_seg_doc_gold (doc_id, is_gold);
```

仓里**没有 Alembic**，所以是显式幂等脚本：`scripts/migrate_chunk_columns.py`
（先查 `information_schema` 再决定是否 ALTER，可反复执行）。

`is_edited` 用独立布尔而不是比较 `created_at`/`updated_at`：
入库时两者本身就有毫秒差，拿时间比会让刚入库的块立刻显示「已编辑」。

### 6.2 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/{doc_id}/chunks` | 列表（page/page_size/keyword/status/gold_only） |
| GET | `/{doc_id}/chunks/stats` | 右栏技术参数 |
| PATCH | `/{doc_id}/chunks/{chunk_id}` | 编辑正文 |
| PATCH | `/{doc_id}/chunks/{chunk_id}/enabled` | 启用/禁用 |
| PATCH | `/{doc_id}/chunks/{chunk_id}/gold` | gold 标注 |
| DELETE | `/{doc_id}/chunks/{chunk_id}` | 删除（父块级联子块） |
| POST | `/{doc_id}/chunks/batch/enabled\|gold\|delete` | 批量 |

## 7. 未做与取舍

- **手动「添加分段」**：置灰未实现。新增分块要同时决定 chunk_id 命名、父块归属、
  向量写入与文档统计，还要处理与下次重灌的冲突（重灌会先删后插，手工块会丢）。
  需要先设计「手工块如何在重灌后存活」，不是加个接口就能收尾的。
- **父块编辑不重切子块**：自动重切会改变 chunk_id 体系（子块重排），
  进而打断引用溯源与已有 gold 标注。因此只改父块正文并提示用户重新上传。
- **嵌入时间 / 嵌入花费**：当前没有采集，右栏如实显示 `-`，没有编数字。
  要补需要在入库时记录耗时与 token 用量（新增两列 + 写入链路改动）。

## 8. 回归

```bash
# 服务层（SQLite 内存库）
.venv/Scripts/python.exe scripts/smoke_chunk_store.py

# 向量层（真实 Qdrant 副本，不需要 embedding 网络调用）
.venv/Scripts/python.exe scripts/smoke_chunk_vector_ops.py

# 接口层（真实 MySQL + TestClient，向量写操作被替换）
.venv/Scripts/python.exe scripts/smoke_chunk_api.py

# 表变更
.venv/Scripts/python.exe scripts/migrate_chunk_columns.py
```

要点断言：

- `smoke_chunk_vector_ops`：payload 合并**不得丢 doc_id / auth_option**、
  不得造出 `"metadata.chunk_enabled"` 字面键、父块不得被凭空建点、删除不误伤同文档其它点。
- `smoke_chunk_store`：父子模式分页单位是父块、筛选要看子块、删父块级联子块。
- `smoke_chunk_api`：编辑改完 `char_count` 同步、空正文被拒、权限 404、级联删除生效。
