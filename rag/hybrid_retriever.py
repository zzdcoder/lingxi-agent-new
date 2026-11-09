"""
企业级混合检索模块 (Hybrid Retriever)

设计目标：
    结合 Qdrant 稀疏向量（text-embedding-v4 关键词检索）与稠密向量（语义检索），
    通过 RRF (Reciprocal Rank Fusion) 算法融合多路结果，解决单一检索方式的局限性：
    - 稀疏向量擅长精确匹配关键词（如产品型号、专有名词、身份证号）
    - 稠密向量擅长语义理解（如同义词、近义表达、上下文推理）
    - RRF 融合不依赖分数绝对值，只利用排名的相对位置，天然适配不同检索方式的分数尺度差异

架构组成：
    1. Qdrant 稀疏向量: 由 text-embedding-v4 一次调用双输出生成，写入时随稠密向量
       一并存入 Qdrant（命名向量 "sparse"）；
    2. HybridRetriever: 编排 稀疏 + 稠密 两路检索，执行 RRF 融合，输出最终排序结果。

设计演进（相对旧版内存 BM25 索引）：
    - 不再维护独立的 BM25 索引文件与全量重建流程（索引持久化/同步机制一并移除）；
    - 稀疏向量与稠密向量在文档写入时一并落库，检索完全由 Qdrant 完成；
    - 文档更新时按 doc_id 先删后插（Qdrant 删点即删全部向量），无需重建索引。

依赖说明：
    无需额外分词/稀疏算法依赖，稀疏向量由 text-embedding-v4 直接生成。
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

# §31：不再直接依赖 langsmith.traceable —— 改用观测层的 traced() 装饰器。
# 理由：本模块的装饰器在 **import 期**执行，直接 import langfuse 会让
# 「未安装 langfuse」的环境在 import 阶段就失败，从而**整个检索链路不可用**。
# `traced` 内部对未安装 langfuse 的情形做了兜底（退化为原函数直通）。
from agent.observability import mark_current_span, traced
from core.config import settings
from qdrant_client.http.models import Filter
from qdrant_client.models import FieldCondition, MatchValue, SparseVector

from embeddings.embedding_deal import SPARSE_VECTOR_NAME, point_id_of

logger = logging.getLogger(__name__)

# =============================================================================
# 常量与默认配置
# =============================================================================

DEFAULT_RRF_K: int = 60
"""RRF 公式中的平滑常数 k，论文推荐值为 60。

k 越大，低排名文档获得的分数衰减越慢，等于给后排文档更多"翻身"机会；
k 越小，排名靠前的文档优势越明显。60 是 Cormack 等人在 TREC 实验中验证的通用最优值。
"""

DEFAULT_SPARSE_TOPK: int = 50
"""稀疏向量单路检索召回数量。由于 RRF 依赖排名而非分数，每路都需要召回足够多
的候选（通常取最终 top_k 的 3~5 倍），否则融合时会因候选池太小而损失精度。"""

DEFAULT_VECTOR_TOPK: int = 50
"""稠密向量单路检索召回数量，理由同上。"""


# =============================================================================
# 工具函数
# =============================================================================

def _compute_doc_id(doc: Document, key: str = "chunk_id") -> str:
    """
    为 Document 计算稳定唯一标识。

    策略（按优先级）：
        1. 如果 metadata 中存在指定的 key（默认 chunk_id），直接复用；
        2. 否则计算 page_content 的 MD5 摘要作为兜底标识。

    为什么用 MD5 而非随机 UUID？
        - 相同内容总是生成相同 ID，天然去重；
        - 在 RRF 融合时，两路检索召回同一内容能正确合并得分。

    注意：如果两份不同文档的内容恰好完全一致（如两个 FAQ 问答答案相同），
    它们会被视为同一个文档。此时建议在写入向量库时显式注入 chunk_id。
    """
    if key in doc.metadata and doc.metadata[key]:
        return str(doc.metadata[key])
    # MD5 生成 32 位十六进制字符串，足够唯一且长度固定
    return hashlib.md5(doc.page_content.encode("utf-8")).hexdigest()


# =============================================================================
# §34：父子检索（子块召回 / 父块回填）
# =============================================================================

PARENT_FLAG_KEY = "metadata.is_parent"
"""父块标记字段。写入侧（text_splitter.split_parent_child）打在 metadata 里，
检索侧据此把父块排除出候选集、并反过来按 parent_id 回填。"""

# §38：块级禁用标记。写入侧默认**不打这个字段**（只有被人工禁用过的块才写
# `chunk_enabled=False`），因此过滤必须用 must_not —— 用 `must: ==True` 会让
# 全量历史数据瞬间检索不到（和 is_parent 同一个坑，见 _exclude_parent_points）。
CHUNK_ENABLED_KEY = "metadata.chunk_enabled"

# §38：gold chunk 标记
GOLD_FLAG_KEY = "metadata.is_gold"


def _exclude_disabled_chunks(filter_obj: Optional[Filter]) -> Filter:
    """给检索过滤条件追加「排除被人工禁用的块」（§38）。

    与 `_exclude_parent_points` 同一套写法，理由也一样：

    - **必须 must_not**：绝大多数块没有 `chunk_enabled` 字段（只有被禁用过的才写），
      用 `must: chunk_enabled == True` 会把它们全部排除 —— 表现为"启用禁用功能上线后，
      知识库突然什么都搜不到"，且不报错。
    - must_not 与权限 should 是 AND 关系，追加后不会放宽权限。

    为什么不用"检索后过滤"：那是在 top_k 之后丢弃，
    一个文档禁用了几十个块时，最终可能只剩两三条结果，而且用户完全不知道少了。
    在 Qdrant 过滤阶段排除，是**真正把位置让给其它块**。
    """
    cond = FieldCondition(key=CHUNK_ENABLED_KEY, match=MatchValue(value=False))
    if filter_obj is None:
        return Filter(must_not=[cond])

    kwargs: Dict[str, Any] = {"must_not": list(filter_obj.must_not or []) + [cond]}
    if filter_obj.must:
        kwargs["must"] = list(filter_obj.must)
    if filter_obj.should:
        kwargs["should"] = list(filter_obj.should)
    if filter_obj.min_should:
        kwargs["min_should"] = filter_obj.min_should
    return Filter(**kwargs)


def _apply_gold_promotion(
    docs: List[Document], max_promote: int
) -> List[Document]:
    """把 gold chunk 在**已召回的候选内部**小幅上移（§38）。

    为什么是「有界上移」而不是加权求和：

    - 加权需要拿到每一路的原始分数，而 RRF 融合后的分数尺度与 reranker 的
      0~1 尺度不同，同一个权重在两套链路里的效果完全不一样 —— 调好了一套，
      另一套就坏了。
    - 「最多上移 N 位」与分数尺度无关，且**不会把不相关的 gold 块拽进结果**：
      它只能在已经召回的候选里调整顺序，召回集合一个都不变。

    因此这个改动无法影响召回率，最多影响同一批候选的相对顺序。
    `max_promote <= 0` 时原样返回（彻底关闭）。
    """
    if max_promote <= 0 or not docs:
        return docs

    result = list(docs)
    moved = 0
    for index in range(len(result)):
        meta = getattr(result[index], "metadata", None) or {}
        if not meta.get("is_gold"):
            continue
        target = max(0, index - max_promote)
        if target < index:
            result.insert(target, result.pop(index))
            moved += 1
    if moved:
        logger.info(f"[§38] gold 片段上移 {moved} 条（上限 {max_promote} 位）")
    return result


def _exclude_parent_points(filter_obj: Optional[Filter]) -> Filter:
    """给检索过滤条件追加「排除父块」，用于父子检索模式（§34）。

    ⚠️ 必须用 `must_not: is_parent == True`，不能用 `must: is_parent == False`：
    老数据点**没有** is_parent 字段，`MatchValue(False)` 对「字段缺失」不匹配，
    一旦用 must 正向条件，全量历史数据会瞬间检索不到 —— 症状是「打开开关后
    知识库突然什么都答不出来」，而且不报错、只看日志很难定位。

    must_not 只排除「明确标记为父块」的点，字段缺失的点自然保留，
    因此**不需要先重灌库**就能安全打开开关。

    权限条件（should）原样保留：must_not 与 should 是 AND 关系，
    追加后语义是「不是父块 且 (public 或 本人私有)」，不会放宽权限。
    """
    cond = FieldCondition(key=PARENT_FLAG_KEY, match=MatchValue(value=True))
    if filter_obj is None:
        return Filter(must_not=[cond])

    kwargs: Dict[str, Any] = {"must_not": list(filter_obj.must_not or []) + [cond]}
    if filter_obj.must:
        kwargs["must"] = list(filter_obj.must)
    if filter_obj.should:
        kwargs["should"] = list(filter_obj.should)
    if filter_obj.min_should:
        kwargs["min_should"] = filter_obj.min_should
    return Filter(**kwargs)


def assemble_with_parents(
    docs: List[Document],
    parent_map: Dict[str, Tuple[str, Dict[str, Any]]],
    max_chars: int,
    source: str = "vector",
) -> List[Document]:
    """把命中的子块替换成父块正文（去重 + 预算截断）。

    抽成模块级函数的理由：父块有两个来源
    —— 向量库里的父块点（历史数据）与 MySQL `document_segment` 表（§35 新路径）。
    两条路径的**取数**方式不同，但**组装规则**必须完全一致：
    同一父块只保留一份、保持子块的相关性顺序、总量不超预算。
    实现写两遍的话，两边迟早会在「预算算不算父块」「重复父块怎么处理」上分叉，
    而这种分叉在线上表现为"偶尔上下文特别长 / 偶尔漏掉一篇"，极难复现。

    :param docs: 重排后的子块列表（顺序即相关性顺序）
    :param parent_map: `{parent_id: (父块正文, 父块 metadata)}`
    :param max_chars: 上下文总字数预算；<=0 表示不限制
    :param source: 父块来源（only for 日志/观测：vector / store）
    :return: 按父块去重后的上下文列表
    """
    if not docs or not parent_map:
        return docs

    # 记录每个父块被哪些子块命中（溯源：LLM 看到的是父块，命中来自子块）
    child_ids_by_parent: Dict[str, List[str]] = {}
    for doc in docs:
        meta = doc.metadata or {}
        parent_id = meta.get("parent_id")
        if parent_id and not meta.get("is_parent"):
            child_ids_by_parent.setdefault(str(parent_id), []).append(
                str(meta.get("chunk_id") or "")
            )

    result: List[Document] = []
    used_parents: set = set()
    used_keys: set = set()
    used_chars = 0
    expanded = 0

    for doc in docs:
        meta = doc.metadata or {}
        parent_id = str(meta["parent_id"]) if meta.get("parent_id") else ""
        hit = parent_map.get(parent_id) if parent_id else None

        if hit is not None:
            # 同一父块被多个子块命中 → 只保留一份（多个子块指向同一段上下文）
            if parent_id in used_parents:
                continue
            text, parent_meta = hit
            if result and max_chars > 0 and used_chars + len(text) > max_chars:
                logger.info(
                    f"父块回填预算耗尽（已用 {used_chars}/{max_chars} 字），丢弃后续父块"
                )
                continue
            new_meta = dict(parent_meta)
            new_meta["expanded_from_children"] = child_ids_by_parent.get(parent_id, [])
            used_parents.add(parent_id)
            used_chars += len(text)
            expanded += 1
            result.append(Document(page_content=text, metadata=new_meta))
            continue

        # 本身就是父块，或老数据没有 parent_id → 原样保留（保守放行）
        key = str(meta.get("chunk_id") or doc.page_content[:64])
        if key in used_keys:
            continue
        if result and max_chars > 0 and used_chars + len(doc.page_content) > max_chars:
            logger.info(
                f"父块回填预算耗尽（已用 {used_chars}/{max_chars} 字），丢弃后续子块"
            )
            continue
        used_keys.add(key)
        used_chars += len(doc.page_content)
        result.append(doc)

    logger.info(
        f"父块回填完成({source}): 子块 {len(docs)} → 上下文 {len(result)} 段"
        f"（{expanded} 个父块，共 {used_chars} 字）"
    )
    # 观测：只上报计数，不上报正文（父块更长，全文会撑爆 trace）
    mark_current_span(
        metadata={
            "retrieval.stage": "parent_expand",
            "retrieval.parent_source": source,
            "retrieval.expanded_parents": expanded,
            "retrieval.input_docs": len(docs),
            "retrieval.output_docs": len(result),
            "retrieval.chars": used_chars,
        }
    )
    return result



# =============================================================================
# 观测辅助：检索各层明文的限流序列化
# =============================================================================
#
# 为什么不能直接用 `@observe` 的自动采集：
#   本层函数返回/接收的是 `List[Document]`（含**全文**），而单次检索的候选量是
#   稀疏 50 + 稠密 50。若自动采集，一条 query 就可能上报上百篇完整文档，
#   既撑爆 ClickHouse，也会触发 mask 的单属性截断（默认 4000 字符），
#   **把 JSON 截断成非法结构**，在 Langfuse 里显示为坏数据。
#
# 因此在代码侧主动按「篇数 × 单篇字数 × 总预算」三重限流，
# 并保证序列化结果一定小于 mask 的上限 —— 让 mask 只需做脱敏，不必做截断。


def _preview(text: str, limit: int) -> str:
    """压平换行并截断，避免多行正文把 trace 瀑布图撑开、也便于肉眼扫读。"""
    flat = " ".join(str(text or "").split())
    if limit > 0 and len(flat) > limit:
        return flat[:limit] + "…"
    return flat


def _fit_budget(payload: Dict[str, Any], budget: int) -> Dict[str, Any]:
    """
    把 payload 序列化后压到 budget 字符以内（逐条丢弃**任意嵌套层级**的 docs 尾部）。

    为什么必须递归：RRF 融合的入参是 `{"sparse": {...}, "vector": {...}}` 这种
    两层嵌套，两个子列表各自都能满足预算，合起来却会超 —— 只处理顶层 `docs`
    的版本对此无效，会让 payload 越过 mask 的上限被硬截断成非法 JSON。

    ⚠️ **必须用 `json.dumps(payload)`（ensure_ascii 默认 True）量长度，不能用
    `ensure_ascii=False`** —— 这是实测踩出来的：
    OTel 属性最终以**转义后的 JSON 文本**上报，一个中文字符会变成 `\\uXXXX`
    六个字符，长度膨胀 4~6 倍。按不转义的长度算（中文按 1 算）会严重低估，
    结果就是 payload 在 mask 的 4000 字符处被腰斩 → Langfuse 里显示成
    `Invalid \\uXXXX escape` 的坏 JSON。故预算必须以**转义后**的长度为准。
    """
    def _collect(node: Any, out: List[Tuple[Dict[str, Any], List[Any]]], depth: int = 0) -> None:
        if depth > 3 or not isinstance(node, dict):
            return
        for key, value in node.items():
            if key == "docs" and isinstance(value, list):
                out.append((node, value))
            elif isinstance(value, dict):
                _collect(value, out, depth + 1)

    entries: List[Tuple[Dict[str, Any], List[Any]]] = []
    _collect(payload, entries)

    # 上限 500 次：正常 payload 只有几十条，纯粹防死循环
    for _ in range(500):
        # ensure_ascii=True（默认）→ 按转义后的长度量，与 OTel 上报形态一致
        if len(json.dumps(payload)) <= budget:
            break
        # 每次从「当前最长的那个 docs 列表」末尾丢一条，尽量均衡地削减
        target = max(entries, key=lambda item: len(item[1]), default=None)
        if target is None or not target[1]:
            break
        target[1].pop()

    # 回填计数：`count` 始终是完整数量（诊断召回率用），`shown` 是实际附带的条数
    for node, docs in entries:
        node["shown"] = len(docs)
        node["truncated"] = len(docs) < node.get("count", 0)

    return payload


def _trace_docs_payload(
    docs: Sequence[Document],
    *,
    scores: Optional[Sequence[Optional[float]]] = None,
    budget: Optional[int] = None,
) -> Dict[str, Any]:
    """
    把文档列表渲染成「可读且定量」的上报结构。

    返回形如：
        {"count": 50, "shown": 8, "truncated": true,
         "docs": [{"rank": 1, "id": "a1b2...", "score": 0.8734, "text": "..."}]}

    `count` 是**完整**召回数（诊断召回率用），`shown` 是实际附带正文的条数。
    返回 `count` 而不仅是截断后的列表，是为了避免「以为只召回了 8 条」的误判。
    """
    limit = settings.langfuse_retrieval_capture_docs
    per_doc_chars = settings.langfuse_retrieval_capture_chars
    budget = settings.langfuse_retrieval_capture_budget if budget is None else budget

    items: List[Dict[str, Any]] = []
    for rank, doc in enumerate(docs, start=1):
        if limit > 0 and rank > limit:
            break
        item: Dict[str, Any] = {
            "rank": rank,
            # 只留前 16 位：完整 chunk_id 无信息增量，却显著占预算
            "id": _compute_doc_id(doc, "chunk_id")[:16],
            "text": _preview(doc.page_content, per_doc_chars),
        }
        if scores is not None and rank - 1 < len(scores):
            raw = scores[rank - 1]
            if raw is not None:
                try:
                    item["score"] = round(float(raw), 4)
                except (TypeError, ValueError):
                    pass
        items.append(item)

    return _fit_budget(
        {
            "count": len(docs),
            "shown": len(items),
            "truncated": len(items) < len(docs),
            "docs": items,
        },
        budget,
    )


def _stage_input(
    *, stage: str, query: Optional[str] = None, **extra: Any
) -> Dict[str, Any]:
    """构造某一层的 input 载荷（统一带上 stage 名，便于在 trace 里对齐代码）。"""
    payload: Dict[str, Any] = {"stage": stage}
    if query is not None:
        payload["query"] = query
    payload.update(extra)
    return payload


def _attr_budget() -> int:
    """
    单个属性的可用预算。

    为什么入参和出参**不各占一半**：`langfuse.observation.input` 与
    `.output` 是**两个独立的 span 属性**，mask 也是按属性逐个限流的，
    所以两者各自都能用满整份预算 —— 对半分会白白浪费一半可读性。
    只有「一个属性里塞两路并列结构」（如 RRF 入参）时才需要在内部平分。
    """
    return max(800, settings.langfuse_retrieval_capture_budget)


def _annotate_rrf(
    sparse_results: Sequence[Document],
    vector_results: Sequence[Document],
    fused: Sequence[Tuple[str, Dict[str, Any]]],
    *,
    rrf_k: int,
    weights: Dict[str, float],
) -> None:
    """
    上报 RRF 融合的明文入参与出参。

    入参保留两路**各自**的排名列表，而不是混成一个池：融合质量的典型故障是
    「某一路整体偏移」（例如稀疏路因分词问题全部召回无关结果），混池后
    就看不出该归咎于哪一路。

    出参带 `rrf_score` 与 `sources`，可直接回答两个调优期最常问的问题：
        - 这篇是靠哪几路共同推上来的？（sources 含 sparse/vector 一项还是两项）
        - 分数是否拉开差距？（若 top1 与 top8 的 rrf_score 几乎相同，说明两路排序高度一致，融合没起作用）
    """
    meta = {
        "retrieval.stage": "rrf_fusion",
        "retrieval.input_sparse": len(sparse_results),
        "retrieval.input_vector": len(vector_results),
        "retrieval.fused": len(fused),
    }
    if not settings.langfuse_retrieval_capture:
        mark_current_span(metadata=meta)
        return

    limit = settings.langfuse_retrieval_capture_docs
    chars = settings.langfuse_retrieval_capture_chars
    budget = settings.langfuse_retrieval_capture_budget
    # 入参属性里是**两路并列**，需在同一个属性预算内平分（这一点与 rerank 不同：
    # rerank 的入参/出参是两个独立属性，可各用满预算）。
    share = max(800, budget // 2)

    items: List[Dict[str, Any]] = []
    for rank, (doc_id, info) in enumerate(fused, start=1):
        if limit > 0 and rank > limit:
            break
        items.append(
            {
                "rank": rank,
                "id": str(doc_id)[:16],
                "rrf_score": round(float(info["score"]), 6),
                "sources": sorted(info.get("sources") or []),
                "text": _preview(info["doc"].page_content, chars),
            }
        )

    payload_in = _stage_input(
        stage="rrf_fusion",
        rrf_k=rrf_k,
        weights=weights,
        sparse=_trace_docs_payload(sparse_results, budget=share),
        vector=_trace_docs_payload(vector_results, budget=share),
    )
    payload_out = _fit_budget(
        {
            "count": len(fused),
            "shown": len(items),
            "truncated": len(items) < len(fused),
            "docs": items,
        },
        budget,
    )
    mark_current_span(
        input=_fit_budget(payload_in, budget),
        output=payload_out,
        metadata=meta,
    )


def _annotate_rerank(
    query: str, documents: Sequence[Document], ranked: Sequence[Tuple[Document, float]]
) -> None:
    """
    上报 Cross-Encoder 重排的明文入参与出参（出参含重排分数）。

    为什么必须单独留存分数：`rerank()` 的返回值是 `List[Document]`，
    **分数在返回时被丢弃**。若观测也只记文档，「重排是否真的起了作用」
    （例如分数全挤在 0.01~0.02、或 top1 与 top5 无区分度）就完全无从判断。
    """
    meta = {"retrieval.stage": "rerank", "retrieval.candidates": len(documents)}
    if not settings.langfuse_retrieval_capture:
        mark_current_span(metadata=meta)
        return
    budget = _attr_budget()
    mark_current_span(
        input=_stage_input(
            stage="rerank",
            query=query,
            candidates=_trace_docs_payload(documents, budget=budget),
        ),
        output=_trace_docs_payload(
            [doc for doc, _ in ranked],
            scores=[score for _, score in ranked],
            budget=budget,
        ),
        metadata=meta,
    )


def _annotate_final(
    query: str, docs: Sequence[Document], *, top_k: int, reranked: bool
) -> None:
    """
    在父 span（`retrieval.hybrid_retrieve*`）上记录**最终**结果。

    用途：把「最终给到下游的上下文」与各中间层放在同一条瀑布里逐级对照，
    一眼能看出结果是在哪一层被改写的（融合重排、截断、还是本来就没召回）。
    """
    meta = {
        "retrieval.stage": "hybrid_retrieve",
        "retrieval.count": len(docs),
        "retrieval.top_k": top_k,
        "retrieval.reranked": reranked,
    }
    if not settings.langfuse_retrieval_capture:
        mark_current_span(metadata=meta)
        return
    mark_current_span(
        input=_stage_input(
            stage="hybrid_retrieve", query=query, top_k=top_k, reranked=reranked
        ),
        output=_trace_docs_payload(docs),
        metadata=meta,
    )


# =============================================================================
# Cross-Encoder 重排序器
# =============================================================================

class CrossEncoderReranker:
    """
    基于 Cross-Encoder 的重排序器（使用 sentence-transformers）。

    设计目标：
        在 稀疏 + 稠密 混合检索完成初筛后，使用精度更高的 Cross-Encoder 模型
        对候选文档进行精细重排，显著提升 Top-K 结果的相关性。

    为什么需要重排序？
        - 稀疏向量和稠密向量都是"双塔"架构：查询和文档分别编码，相似度计算
          发生在向量空间，会损失细粒度交互信息；
        - Cross-Encoder 将查询和文档拼接后一起输入 Transformer，通过
          self-attention 捕捉词级别交互，相关性判断更精准；
        - 业界实践（如 Bing、Google）普遍采用"召回 + 重排"的两阶段架构。

    模型推荐：
        - BAAI/bge-reranker-large（默认）：中文英文均衡，企业知识库场景表现优秀
        - BAAI/bge-reranker-base：速度更快，精度略低，适合延迟敏感场景

    性能边界：
        - 重排序是计算密集型操作，耗时与候选文档数成正比；
        - 建议在 RRF 融合后只对 top 50~100 个候选做重排，而非全量；
        - 首次加载模型时会有显存/内存占用（bge-reranker-large 约 1.3GB）。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 16,
    ):
        """
        初始化 Cross-Encoder 重排序器。

        Args:
            model_name: HuggingFace 模型名称或本地路径。
                        默认 "BAAI/bge-reranker-base"。
            device: 运行设备，None 时自动选择（cuda > mps > cpu）。
            max_length: 输入最大 token 长度，超过会被截断。
            batch_size: 推理批大小，根据 GPU 显存调整。
        """
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size

        self._model = None

    def _lazy_load(self) -> None:
        """惰性加载 CrossEncoder 模型（首次调用 rerank 时触发）。"""
        if self._model is not None:
            return

        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                f"CrossEncoderReranker 导入 sentence_transformers 失败。"
                f"原始错误: {exc}"
            ) from exc

        logger.info(
            f"正在加载 Cross-Encoder 重排序模型: {self.model_name}"
        )
        start_time = time.time()

        # device 为空字符串/None 时，让 CrossEncoder 自动选择
        kwargs = {"max_length": self.max_length}
        if self.device:
            kwargs["device"] = self.device

        self._model = CrossEncoder(
            self.model_name,
            **kwargs,
        )

        elapsed = time.time() - start_time
        logger.info(f"Cross-Encoder 模型加载完成，耗时: {elapsed:.2f}s")

    @traced(
        "rerank.cross_encoder",
        as_type="span",
        tags=["rerank", "cross-encoder"],
        # 关掉自动采集：documents 含全文且最多可达 rerank_top_k(30) 条，
        # 交给下面的 _trace_docs_payload 做定量截取。
        capture_input=False,
        capture_output=False,
    )
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """
        对候选文档执行 Cross-Encoder 重排序。

        Args:
            query: 用户查询字符串。
            documents: 候选 Document 列表。
            top_k: 重排序后返回的文档数量。None 表示返回全部。

        Returns:
            按 Cross-Encoder 相关性分数降序排列的 Document 列表。
        """
        if not documents:
            return []

        self._lazy_load()
        top_k = top_k or len(documents)

        start_time = time.time()
        logger.info(
            f"Cross-Encoder 重排序开始，候选文档: {len(documents)}, "
            f"batch_size={self.batch_size}"
        )

        # 构建 (query, doc) 对并批量推理
        # 截断文档内容至 128 字符，大幅减少 tokenization 开销（原 256）
        pairs = [[query, doc.page_content[:256]] for doc in documents]
        scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        # 按分数降序排列
        scored = list(zip(documents, scores))
        scored.sort(key=lambda x: x[1], reverse=True)

        elapsed = time.time() - start_time
        if scored:
            logger.info(
                f"Cross-Encoder 重排序完成，耗时: {elapsed:.3f}s, "
                f"top1_score={scored[0][1]:.4f}"
            )
        else:
            logger.info(f"Cross-Encoder 重排序完成，耗时: {elapsed:.3f}s")

        # 记录前几条结果的分数（方便调试）
        for idx, (doc, score) in enumerate(scored[:5], 1):
            preview = doc.page_content[:60].replace("\n", " ")
            logger.debug(f"  [重排结果 {idx}] score={score:.4f}, text={preview}...")

        # §31：上报重排的明文入参/出参。
        # 出参带 cross-encoder 分数 —— 这是判断「重排到底有没有起作用」的唯一依据，
        # 而该分数在返回值里是被丢弃的（返回 List[Document]），故必须在观测里单独留存。
        _annotate_rerank(query, documents, scored[:top_k])

        return [doc for doc, _ in scored[:top_k]]

    async def arerank(
        self,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """
        异步版本的 Cross-Encoder 重排序。

        将同步推理放入线程池执行，避免阻塞事件循环。
        """
        import asyncio
        return await asyncio.to_thread(self.rerank, query, documents, top_k)


# =============================================================================
# 混合检索器 (Hybrid Retriever)
# =============================================================================

class HybridRetriever:
    """
    企业级混合检索器。

    工作流程：
        1. 【并行召回】同时执行 Qdrant 稀疏向量（text-embedding-v4）检索和稠密向量语义检索；
        2. 【RRF 融合】将两路结果按排名位置融合为一个统一排序；
        3. 【去重截断】去除重复文档，截取 top_k 返回。

    RRF 算法原理（Reciprocal Rank Fusion）：
        对于某篇文档 d，它在第 i 路检索中的排名为 r_i(d)（从 1 开始），
        则其 RRF 得分为：

            Score(d) = Σ_i [ 1 / (k + r_i(d)) ]

        其中 k 为平滑常数（默认 60）。

        为什么 RRF 比直接加权求和更好？
            - 不同检索方式的分数尺度完全不同（稀疏向量与稠密向量相似度范围不同），
              直接加权相当于让分数尺度大的一路主导结果；
            - RRF 只关心"排名第几"，天然消除了分数尺度的差异；
            - 实现简单，无需训练，零超参（k=60 是论文通用值）。

    适用场景：
        - 用户查询中包含明确的关键词（如"退款政策"、"2026年预算"），稀疏向量能精准命中；
        - 用户使用口语化、近义词表达（如"怎么退钱"、"今年的花费计划"），稠密向量能捕捉语义；
        - 混合检索在绝大多数真实场景下 Recall@K 显著优于单路检索。
    """

    def __init__(
        self,
        vectorstore: QdrantVectorStore,
        rrf_k: int = DEFAULT_RRF_K,
        sparse_weight: float = 1.0,
        vector_weight: float = 1.0,
        reranker: Optional[CrossEncoderReranker] = None,
        rerank_top_k: Optional[int] = None
    ):
        """
        初始化混合检索器。

        Args:
            vectorstore: LangChain 的 QdrantVectorStore 实例，负责稠密向量语义检索，
                         其内部的 QdrantClient 同时承担稀疏向量检索。
            rrf_k: RRF 平滑常数，默认 60。
            sparse_weight: 稀疏路得分的权重乘数（默认 1.0）。
                         如果你发现业务中关键词匹配更重要，可提高到 1.2~1.5；
                         如果语义理解更重要，可降低到 0.8。
            vector_weight: 稠密路得分的权重乘数（默认 1.0）。与 sparse_weight 配合使用。
            reranker: Cross-Encoder 重排序器实例。为 None 时不启用重排序。
            rerank_top_k: 送入重排序器的候选文档数量。
                          默认为 None（取最终 top_k 的 5 倍，或至少 50）。
            embedder: 查询稀疏向量编码器（需提供 embed_query_with_sparse 方法）。
                      为 None 时从 vectorstore.embeddings 兜底获取。
        """
        self._vectorstore: QdrantVectorStore = vectorstore
        self._rrf_k: int = rrf_k
        self._sparse_weight: float = sparse_weight
        self._vector_weight: float = vector_weight
        self._reranker: Optional[CrossEncoderReranker] = reranker
        self._rerank_top_k: Optional[int] = rerank_top_k
        # self._embedder: Optional[Any] = embedder or getattr(
        #     getattr(vectorstore, "embeddings", None), None
        # )

    # -------------------------------------------------------------------------
    # 稀疏向量（关键词）检索
    # -------------------------------------------------------------------------

    @traced(
        "retrieval.keyword_sparse",
        as_type="retriever",
        capture_input=False,
        capture_output=False,
    )
    def _sparse_retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_SPARSE_TOPK,
        filter_obj: Optional[Filter] = None,
        precomputed_sparse: Optional[SparseVector] = None,
    ) -> List[Document]:
        """
        使用 Qdrant 稀疏向量执行关键词召回。

        查询稀疏向量由 text-embedding-v4 生成（与写入侧算法一致），
        交由 Qdrant 原生稀疏索引检索，无需维护任何内存索引。

        Args:
            query: 用户查询字符串。
            top_k: 返回文档数量。建议取最终需求 top_k 的 3~5 倍，为 RRF 融合留出候选空间。
            filter_obj: Qdrant 过滤条件（权限等），与稠密路共用，保证过滤逻辑一致。
            precomputed_sparse: 预计算的查询稀疏向量（由上层一次性生成，避免重复 API 调用）。
                                为 None 时通过 embedder 兜底计算。

        Returns:
            按稀疏向量得分降序排列的 Document 列表。
        """
        query_sparse = precomputed_sparse
        # if query_sparse is None:
        #     # 兜底：未预计算时由 embedder 一次调用生成查询稀疏向量
        #     if self._embedder is None or not hasattr(self._embedder, "embed_query_with_sparse"):
        #         logger.warning("无可用稀疏编码器且未提供预计算稀疏向量，跳过稀疏召回")
        #         return []
        #     _, query_sparse = self._embedder.embed_query_with_sparse(query)
        #
        # if not query_sparse.indices:
        #     logger.info("稀疏查询为空（无有效 token），跳过稀疏召回")
        #     return []

        client: QdrantClient = self._vectorstore.client
        response = client.query_points(
            collection_name=self._vectorstore.collection_name,
            query=query_sparse,
            using=SPARSE_VECTOR_NAME,
            query_filter=filter_obj,
            limit=top_k,
            with_payload=True,
        )

        docs = []
        # 同时收集稀疏路得分：Qdrant 稀疏检索的 score 是有意义的（关键词匹配强度），
        # 但原实现直接丢弃 → 观测里无法判断「某篇是靠关键词命中还是靠语义命中」。
        scores: List[Optional[float]] = []
        for point in response.points:
            payload = point.payload or {}
            page_content = payload.get("page_content", "")
            # 与 langchain_qdrant 的 Document 构造保持一致：
            # payload 除 page_content 外整体作为 metadata（含嵌套 metadata 字段）
            metadata = {k: v for k, v in payload.items() if k != "page_content"}
            docs.append(Document(page_content=page_content, metadata=metadata))
            scores.append(getattr(point, "score", None))

        logger.info(
            f"稀疏向量召回完成，查询='{query[:50]}...', 召回 {len(docs)} 个"
        )

        # §31：上报关键词路的明文入参/出参（入参=用户原始 query，出参=召回文档正文+分数）
        meta = {"retrieval.stage": "keyword_sparse", "retrieval.count": len(docs)}
        if settings.langfuse_retrieval_capture:
            mark_current_span(
                input=_stage_input(
                    stage="keyword_sparse", query=query, top_k=top_k, route="qdrant-sparse"
                ),
                output=_trace_docs_payload(docs, scores=scores),
                metadata=meta,
            )
        else:
            mark_current_span(input=_stage_input(stage="keyword_sparse", query=query), metadata=meta)

        return docs

    @traced(
        "retrieval.semantic_dense",
        as_type="retriever",
        capture_input=False,
        capture_output=False,
    )
    def _dense_retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_VECTOR_TOPK,
        filter_obj: Optional[Filter] = None,
        precomputed_embedding: Optional[List[float]] = None,
    ) -> List[Document]:
        """
        使用 Qdrant 稠密向量执行语义召回。

        §31 改造两点：

        ① **抽成独立方法并单独开 span**。原先这段内联在 `retrieve` / `aretrieve`
           的方法体里，观测上「语义路」是隐形的 —— 只能看到父 span 的总耗时，
           无法区分「语义路慢」还是「关键词路慢」。

        ② **改用 `similarity_search_with_score*`**。底层是完全相同的一次查询
           （后者正是前者的内部实现），只是把 Qdrant 的余弦相似度一并取出用于观测。
           返回值仍是 `List[Document]`，调用方零改动。

        :param precomputed_embedding: 预计算查询向量；为 None 时按 query 现场编码
        """
        if precomputed_embedding is not None:
            pairs = self._vectorstore.similarity_search_with_score_by_vector(
                precomputed_embedding, k=top_k, filter=filter_obj
            )
        else:
            pairs = self._vectorstore.similarity_search_with_score(
                query, k=top_k, filter=filter_obj
            )

        docs = [doc for doc, _ in pairs]
        scores = [score for _, score in pairs]

        # §31：上报语义路的明文入参/出参（入参=用户原始 query，出参=召回文档正文+相似度）
        meta = {"retrieval.stage": "semantic_dense", "retrieval.count": len(docs)}
        if settings.langfuse_retrieval_capture:
            mark_current_span(
                input=_stage_input(
                    stage="semantic_dense",
                    query=query,
                    top_k=top_k,
                    route="qdrant-dense",
                    # 用预计算向量还是现场编码，直接决定这段耗时该归因到 embedding 还是 Qdrant
                    embedding_source=(
                        "precomputed" if precomputed_embedding is not None else "on_the_fly"
                    ),
                ),
                output=_trace_docs_payload(docs, scores=scores),
                metadata=meta,
            )
        else:
            mark_current_span(
                input=_stage_input(stage="semantic_dense", query=query), metadata=meta
            )

        return docs

    # -------------------------------------------------------------------------
    # 核心检索接口
    # -------------------------------------------------------------------------

    def _expand_parents(self, docs: List[Document]) -> List[Document]:
        """把命中的**子块**替换成它所属的**父块**（§34 子块检索 / 父块生成）。

        §35 起这是**旧数据兼容路径**：新入库的父块只存在于 MySQL
        `document_segment`（向量库里不再有父块点），回填由
        `RAGConversationService._expand_parents_from_store` 走主键查询完成。
        这里保留是因为历史数据（改造前入库的父子块）父块仍在向量库里，
        两条路径通过"找不找得到父块"自然分流，不需要按数据版本分支。

        为什么必须放在 RRF + 重排**之后**：
        - 子块短、聚焦，重排（bge-reranker-base，max_length=512）打分的精度最高；
        - 父块长，直接送重排会被截断，排序反而变差、且浪费算力。

        为什么按 point_id 批量 `retrieve` 而不是 scroll/filter 查询：
        父块 id 是已知的（子块 metadata 里的 parent_id），一次按 id 批量取点
        是最省的路径（不经过向量计算），也不需要额外建 payload 索引。

        降级策略：任何异常（父块点不存在、Qdrant 报错、老数据没有 parent_id）
        都**原样返回子块**。父子检索是增强项，不能击穿主链路。

        :param docs: 重排后的子块列表
        :return: 父块列表（去重 + 预算截断），或原列表
        """
        if not docs:
            return docs
        if not getattr(settings, "parent_child_enabled", False):
            return docs

        # 1. 收集父块 id（保持首次出现顺序 = 相关性顺序）
        parent_ids: List[str] = []
        for doc in docs:
            meta = doc.metadata or {}
            if meta.get("is_parent"):
                continue
            parent_id = meta.get("parent_id")
            if not parent_id:
                continue
            parent_id = str(parent_id)
            if parent_id not in parent_ids:
                parent_ids.append(parent_id)

        if not parent_ids:
            return docs

        # 2. 按 id 批量取父块
        try:
            points = self._vectorstore.client.retrieve(
                collection_name=self._vectorstore.collection_name,
                ids=[point_id_of(pid) for pid in parent_ids],
                with_payload=True,
                with_vectors=False,
            )
        except Exception as e:
            logger.warning(f"父块回填失败（降级为子块原文）: {e}")
            return docs

        parent_payloads: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for point in points:
            payload = point.payload or {}
            meta = payload.get("metadata") or {}
            if not meta.get("is_parent"):
                continue
            pid = meta.get("parent_id") or meta.get("chunk_id")
            if pid:
                parent_payloads[str(pid)] = (payload.get("page_content") or "", meta)

        if not parent_payloads:
            logger.info(
                f"父块回填：{len(parent_ids)} 个 parent_id 均未命中父块点"
                f"（数据可能已改为存分段表），交给上层 SQL 回填"
            )
            return docs

        return assemble_with_parents(
            docs,
            parent_payloads,
            max_chars=int(getattr(settings, "parent_expand_max_chars", 8000) or 0),
            source="vector",
        )


    @traced(
        "retrieval.hybrid_retrieve",
        as_type="retriever",
        tags=["retrieval", "hybrid"],
        capture_input=True,    # query 短且对排查最有用
        capture_output=False,  # 返回 Document 列表（含全文），禁采返回值
    )
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        sparse_top_k: int = DEFAULT_SPARSE_TOPK,
        vector_top_k: int = DEFAULT_VECTOR_TOPK,
        filter_obj: Optional[Filter] = None,
        precomputed_embedding: Optional[List[float]] = None,
        precomputed_sparse: Optional[SparseVector] = None,
    ) -> List[Document]:
        """
        执行混合检索并返回融合后的结果。

        这是本类的主入口，企业级使用时应直接调用此方法。

        Args:
            query: 用户查询字符串。
            top_k: 最终返回的文档数量。
            sparse_top_k: 稀疏向量单路召回数量。建议 >= top_k * 3。
            vector_top_k: 稠密向量单路召回数量。建议 >= top_k * 3。
            filter_obj: Qdrant 过滤条件（权限、状态等），两路共用，
                        使稀疏与稠密检索在过滤逻辑上保持一致。
            precomputed_embedding: 可选的预计算 query embedding，直接传入可跳过
                                   稠密路内部的 embedding 计算。
            precomputed_sparse: 可选的预计算 query 稀疏向量（与稠密向量同一模型同一次
                                调用生成），直接传入可跳过稀疏路的 API 调用。

        Returns:
            按 RRF 得分降序排列的 Document 列表，长度 <= top_k。
        """
        start_time = time.time()
        logger.info(
            f"混合检索开始，查询='{query[:60]}...', top_k={top_k}, "
            f"RRF k={self._rrf_k}"
        )

        # §34：父子模式下先把父块排除出候选集（否则父块会占满 top_k）
        if getattr(settings, "parent_child_enabled", False):
            filter_obj = _exclude_parent_points(filter_obj)

        # §38：被人工禁用的块不参与召回（在过滤阶段排除，不占用 top_k 名额）
        filter_obj = _exclude_disabled_chunks(filter_obj)

        # 步骤 1: 并行执行两路检索
        # 注：稀疏路是查询向量生成 + Qdrant 查询，稠密路涉及 embedding 计算与网络 IO。
        # 若提供了 precomputed_embedding / precomputed_sparse，两路均跳过内部向量生成。
        sparse_results = self._sparse_retrieve(
            query, top_k=sparse_top_k, filter_obj=filter_obj,
            precomputed_sparse=precomputed_sparse,
        )
        vector_results = self._dense_retrieve(
            query, top_k=vector_top_k, filter_obj=filter_obj,
            precomputed_embedding=precomputed_embedding,
        )

        logger.info(
            f"两路召回完成: Sparse={len(sparse_results)}, Vector={len(vector_results)}"
        )

        # 步骤 2: RRF 融合
        fused_results = self._rrf_fusion(sparse_results, vector_results)

        # 步骤 3: Cross-Encoder 重排序（若启用）
        if self._reranker and fused_results:
            rerank_candidates = self._rerank_top_k or max(top_k * 3, 20)
            candidates = fused_results[:rerank_candidates]
            fused_results = self._reranker.rerank(
                query=query,
                documents=candidates,
                top_k=top_k,
            )
            logger.info(f"重排序后返回 {len(fused_results)} 个结果")
        else:
            # 未启用重排序时直接截断
            fused_results = fused_results[:top_k]

        # §38：gold 片段在候选内部小幅上移（默认最多 2 位，不影响召回集合）
        fused_results = _apply_gold_promotion(
            fused_results,
            max_promote=int(getattr(settings, "gold_chunk_max_promote", 2))
            if getattr(settings, "gold_chunk_boost_enabled", True)
            else 0,
        )

        # 步骤 4: 父块回填（§34：子块负责召回与排序，父块负责喂上下文）
        final_results = self._expand_parents(fused_results)

        elapsed = time.time() - start_time
        logger.info(
            f"混合检索完成，最终返回 {len(final_results)} 个结果，"
            f"总耗时: {elapsed:.3f}s"
        )

        # 记录最终结果的 ID，方便调试
        for idx, doc in enumerate(final_results, 1):
            doc_id = _compute_doc_id(doc, "chunk_id")
            preview = doc.page_content[:80].replace("\n", " ")
            logger.debug(f"  [融合结果 {idx}] id={doc_id}, text={preview}...")

        # §31：父 span 记录最终结果（与上面各中间层逐级对照）
        _annotate_final(
            query, final_results, top_k=top_k, reranked=bool(self._reranker)
        )

        return final_results

    # -------------------------------------------------------------------------
    # RRF 融合算法
    # -------------------------------------------------------------------------

    @traced(
        "retrieval.rrf_fusion",
        as_type="span",
        tags=["fusion", "rrf"],
        capture_input=False,
        capture_output=False,
    )
    def _rrf_fusion(
        self,
        sparse_results: List[Document],
        vector_results: List[Document],
    ) -> List[Document]:
        """
        执行 Reciprocal Rank Fusion 融合。

        实现步骤：
            1. 为每路结果中的文档分配排名（从 1 开始）；
            2. 计算每篇文档的 RRF 得分：score = Σ(weight_i / (k + rank_i))；
            3. 按得分降序排列，去重后返回。

        Args:
            sparse_results: 稀疏向量检索结果（已按得分降序排列）。
            vector_results: 稠密向量检索结果（已按相似度降序排列）。

        Returns:
            融合后按 RRF 得分降序排列的 Document 列表（已去重）。
        """
        # 数据结构: {doc_id: {"score": float, "doc": Document, "sources": set}}
        scores: Dict[str, Dict[str, Any]] = {}

        def _register(results: List[Document], weight: float, source_name: str) -> None:
            """将一路检索结果注册到得分表中。"""
            for rank, doc in enumerate(results, start=1):
                doc_id = _compute_doc_id(doc, "chunk_id")
                if doc_id not in scores:
                    scores[doc_id] = {
                        "score": 0.0,
                        "doc": doc,
                        "sources": set(),
                    }
                # RRF 核心公式
                contribution = weight * (1.0 / (self._rrf_k + rank))
                scores[doc_id]["score"] += contribution
                scores[doc_id]["sources"].add(source_name)

        # 注册稀疏路
        if sparse_results:
            _register(sparse_results, self._sparse_weight, "sparse")

        # 注册稠密路
        if vector_results:
            _register(vector_results, self._vector_weight, "vector")

        # 按 RRF 总分降序排列
        sorted_items = sorted(
            scores.items(),
            key=lambda item: item[1]["score"],
            reverse=True,
        )

        # 记录融合详情日志（方便后续调优时分析每篇文档的来源和得分）
        for doc_id, info in sorted_items[:20]:
            logger.debug(
                f"RRF doc_id={doc_id}, score={info['score']:.5f}, "
                f"sources={info['sources']}"
            )

        # §31：上报融合的明文入参/出参
        _annotate_rrf(
            sparse_results,
            vector_results,
            sorted_items,
            rrf_k=self._rrf_k,
            weights={"sparse": self._sparse_weight, "vector": self._vector_weight},
        )

        # 提取去重后的 Document 列表
        return [info["doc"] for _, info in sorted_items]

    # -------------------------------------------------------------------------
    # 异步检索接口（适配 asyncio 环境）
    # -------------------------------------------------------------------------

    @traced(
        "retrieval.hybrid_retrieve_async",
        as_type="retriever",
        tags=["retrieval", "hybrid", "async"],
        capture_input=True,
        capture_output=False,
    )
    async def aretrieve(
        self,
        query: str,
        top_k: int = 10,
        sparse_top_k: int = DEFAULT_SPARSE_TOPK,
        vector_top_k: int = DEFAULT_VECTOR_TOPK,
        filter_obj: Optional[Filter] = None,
        precomputed_embedding: Optional[List[float]] = None,
        precomputed_sparse: Optional[SparseVector] = None,
    ) -> List[Document]:
        """
        异步版本的混合检索。

        与 retrieve 的区别：
            - 两路检索均放入 asyncio.to_thread 避免阻塞事件循环；
            - 支持传入 precomputed_embedding / precomputed_sparse 跳过两路内部的向量生成。

        如果你的服务使用 FastAPI + Uvicorn，建议调用此方法而非同步的 retrieve。
        """
        import asyncio

        start_time = time.time()
        logger.info(f"异步混合检索开始，查询='{query[:60]}...'")

        # §34：父子模式下先把父块排除出候选集
        if getattr(settings, "parent_child_enabled", False):
            filter_obj = _exclude_parent_points(filter_obj)

        # §38：被人工禁用的块不参与召回
        filter_obj = _exclude_disabled_chunks(filter_obj)

        # 稀疏路与稠密路并发执行（均放入线程池，避免阻塞主事件循环）
        sparse_task = asyncio.to_thread(
            self._sparse_retrieve, query, sparse_top_k, filter_obj, precomputed_sparse
        )
        # 稠密路同样走抽出来的 _dense_retrieve（与同步版共用同一份观测逻辑）
        vector_task = asyncio.to_thread(
            self._dense_retrieve,
            query,
            vector_top_k,
            filter_obj,
            precomputed_embedding,
        )

        # 并发等待两路结果
        sparse_results, vector_results = await asyncio.gather(
            sparse_task, vector_task
        )

        logger.info(
            f"异步两路召回完成: Sparse={len(sparse_results)}, Vector={len(vector_results)}"
        )

        fused_results = self._rrf_fusion(sparse_results, vector_results)

        # Cross-Encoder 重排序（若启用）
        if self._reranker and fused_results:
            rerank_candidates = self._rerank_top_k or max(top_k * 3, 20)
            candidates = fused_results[:rerank_candidates]
            fused_results = await self._reranker.arerank(
                query=query,
                documents=candidates,
                top_k=top_k,
            )
            logger.info(f"异步重排序后返回 {len(fused_results)} 个结果")
        else:
            fused_results = fused_results[:top_k]

        # §38：gold 片段在候选内部小幅上移
        fused_results = _apply_gold_promotion(
            fused_results,
            max_promote=int(getattr(settings, "gold_chunk_max_promote", 2))
            if getattr(settings, "gold_chunk_boost_enabled", True)
            else 0,
        )

        # §34：父块回填（Qdrant 同步客户端，放线程池避免阻塞事件循环）
        final_results = await asyncio.to_thread(self._expand_parents, fused_results)

        elapsed = time.time() - start_time
        logger.info(f"异步混合检索完成，返回 {len(final_results)} 个，耗时: {elapsed:.3f}s")

        # §31：父 span 记录最终结果（与各中间层逐级对照）
        _annotate_final(
            query, final_results, top_k=top_k, reranked=bool(self._reranker)
        )

        return final_results
