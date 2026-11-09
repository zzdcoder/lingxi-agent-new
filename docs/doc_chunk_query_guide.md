# 按文档 ID 查询全部 chunk（§36）

> 问题：向量库里存的向量元数据里有 doc_id，能不能按 doc_id 查出这个文档的**所有 chunk**？
>
> 结论：**能，但必须区分「查向量库」和「查文档全貌」两条路**，二者结果不一样。

## 0. 一句话答案

| 你要什么 | 走哪条路 | 方法 | 返回 |
|---|---|---|---|
| 这个文档在**向量库里**的点（能被检索到的） | Qdrant payload 过滤 | `EmbeddingHandler.list_chunks_by_doc_id(doc_id)` | 只有**子块**（新数据），父块仅历史数据有 |
| 这个文档的**完整切分结构**（父块 + 子块 + 顺序 + 权限） | MySQL 关系库 | `SegmentStore.list_document(doc_id)` | 全部分段，父块在前、子块按序 |

§35 起父块只落 MySQL `document_segment`，向量库只存子块（检索单元）。
所以「向量库 = 文档全貌」这个等式**已经不成立** —— 用向量库查会漏掉父块。

## 1. 向量库侧：怎么查

### 1.1 用 scroll，不能用 search

Qdrant 的 `search` / `query_points` 是**向量检索**（必须给 query vector），
语义是「找最相似的 N 个」；这里要的是「这一个文档下的全部块」，是**过滤**语义。

```python
from qdrant_client.http.models import FieldCondition, Filter, MatchValue

points, next_offset = client.scroll(
    collection_name="lingxi-agent-collection",
    scroll_filter=Filter(
        should=[
            FieldCondition(key="metadata.doc_id",  match=MatchValue(value=doc_id)),
            FieldCondition(key="metadata.file_id", match=MatchValue(value=doc_id)),
        ]
    ),
    limit=256,
    offset=next_offset,          # 翻页
    with_payload=True,
    with_vectors=False,          # 不取向量 → 便宜很多
)
```

用 `search` 做这件事的结果是：受相似度影响、受 top_k 限制，块越多漏得越多，
而且**看起来是正常的**（返回了内容，只是少了几块）。

### 1.2 三个必须注意的坑

**① filter key 是 `metadata.doc_id`，不是 `doc_id`**

写入侧 payload 结构是 `{"page_content": ..., "metadata": {...}}`，metadata **嵌套一层**：

```
payload 顶层 keys = ['page_content', 'metadata']
metadata keys     = ['doc_id', 'file_id', 'chunk_id', 'is_parent', 'parent_id',
                     'auth_option', 'create_username', 'original_name', ...]
```

**② 必须 `doc_id` OR `file_id` 双条件**

历史上 general 模式从不写 `doc_id`（也没有 `chunk_id`），旧点元数据里只有 `file_id`。
只按 `doc_id` 过滤会漏掉这些老点。实测本地库 87 个点里有 6 个无 `doc_id`：

```
[stats] 遍历点数 = 87
[stats] {'has_doc_id': 81, 'has_file_id': 87, 'both': 81, 'no_doc_id': 6}
```

这与 `delete_by_doc_id` 的口径一致 —— 查询与删除必须用同一套条件，
否则会出现「删得掉但查不到」或「查得到但删不掉」的不对称。

**③ 排除父块只能用 `must_not`，不能用 `must: is_parent == False`**

老数据**没有** `is_parent` 字段，正向条件对「字段缺失」不匹配，
一旦用 `must` 正向条件，这批老点会凭空消失。

```python
# ✅ 只排除"明确标记为父块"的点
Filter(must_not=[FieldCondition(key="metadata.is_parent", match=MatchValue(value=True))])
# ❌ 老数据会被误伤
Filter(must=[FieldCondition(key="metadata.is_parent", match=MatchValue(value=False))])
```

### 1.3 性能：本地模式没有 payload 索引

主集合实测 `payload_schema` 为空 —— **一个索引都没有**。
Qdrant 在无索引字段上过滤会退化为全量扫描。

⚠️ 但更关键的是：**本地磁盘模式（`QdrantClient(path=...)`）下 payload 索引无效**，
Qdrant 会直接告警：

```
UserWarning: Payload indexes have no effect in the local Qdrant.
Please use server Qdrant if you need payload indexes.
```

这是本地模式的固有限制，不是调用方式错误。当前 87 个点无所谓，
但量级上来后应切服务端 Qdrant。`EmbeddingHandler.ensure_payload_indexes()`
在本地模式下会**静默跳过**（不刷无效告警），切到服务端后同一份调用即生效。

### 1.4 权限：查全量会绕过检索链路的权限过滤

检索链路（`rag_conversation_service`）按 `auth_option` / `create_username` 过滤。
直接查全量 chunk 等于绕过它 —— 私有文档的正文会被一并取走。
所以 `list_chunks_by_doc_id` 提供了 `username` 参数做二次校验：

```python
# 权限条件是「public 或 本人 private」，与检索侧口径一致
perm = Filter(should=[
    FieldCondition(key="metadata.auth_option", match=MatchValue(value="public")),
    Filter(must=[
        FieldCondition(key="metadata.auth_option", match=MatchValue(value="private")),
        FieldCondition(key="metadata.create_username", match=MatchValue(value=username)),
    ]),
])
```

注意语义分层：`doc_id OR file_id` 是**文档定位**，`权限` 是**可见性**，两者 AND，
必须分两层嵌套，**不能平铺成同一个 should**。

## 2. 关系库侧：完整文档结构

```python
from ingestion.segment_store import SegmentStore

rows = await SegmentStore(db).list_document(
    doc_id,
    username=None,          # 权限过滤（public 或本人 private）
    include_parents=True,   # 是否含父块
    include_disabled=False, # 是否含 enabled=False 的行
)
```

实测（真实 MySQL）：

```
rows = 9
  is_parent=True  idx=0 chunk_id=af12c5be-...::p0     len=2316  name=北京ET测试环境使用手册.docx
  is_parent=False idx=0 chunk_id=af12c5be-...::p0::c0 len=344
  is_parent=False idx=1 chunk_id=af12c5be-...::p0::c1 len=319
  ...
only children = 8
```

排序口径：**父块在前，块内按 `segment_index`**。
不能只按 `segment_index` 排 —— 父块与子块的 index 来自不同来源，
直接混排会得到「父0 子0 父1 子1」这种交错顺序。

## 3. 已实现的代码

| 位置 | 方法 | 作用 |
|---|---|---|
| `embeddings/embedding_deal.py` | `EmbeddingHandler.list_chunks_by_doc_id()` | 向量库侧按 doc_id 取点（含老数据兼容 / 父块过滤 / 权限校验） |
| `embeddings/embedding_deal.py` | `EmbeddingHandler.ensure_payload_indexes()` | 建 payload 索引（本地模式自动跳过） |
| `ingestion/segment_store.py` | `SegmentStore.list_document()` | 关系库侧列出全部分段 |

## 4. 回归

```bash
# 向量库侧（含老数据 / 父块 / 权限 / 删除一致性）
.venv/Scripts/python.exe scripts/smoke_doc_id_chunk_query.py
SMOKE_DOCID_FAKE=1 .venv/Scripts/python.exe scripts/smoke_doc_id_chunk_query.py

# 关系库侧
.venv/Scripts/python.exe scripts/smoke_segment_store.py

# 诊断：打印真实 payload 结构与 doc_id 覆盖率（只读）
.venv/Scripts/python.exe scripts/diag_qdrant_doc_id_query.py
```

⚠️ **本地 Qdrant 不支持多实例并发访问同一目录**：
服务进程持有 `.lock` 时，直接 `QdrantClient(path=...)` 会抛
`PermissionError: [Errno 13] Permission denied: './qdrant_data\.lock'`。
要离线查库，先复制 `qdrant_data/collection` + `meta.json` 到临时目录（跳过 `.lock`）再读。

## 5. 未做

- 没有对应的 HTTP 接口（管理台「查看这篇文档切成了什么」尚未提供）。
- 向量库侧不支持按 `chunk_id` 批量取点（`retrieve` 按 id 取点更快，见 `_expand_parents`）。
