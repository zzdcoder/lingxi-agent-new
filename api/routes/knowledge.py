"""
知识库文档路由（§37）

前端 `KnowledgeBasePage` 的数据源：列表（搜索 / 排序 / 状态筛选 / 分页）、
文档详情（分块结构）、启用·禁用·归档、批量操作、下载、生成摘要、删除。

路由顺序注意：`/counts`、`/batch/*` 这类**静态路径必须定义在 `/{doc_id}` 之前**，
否则 FastAPI 会把 "counts" 当成 doc_id 去查库，表现为「统计接口返回 404 文档不存在」。
"""

import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status as http_status
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import settings
from core.database import get_db
from ingestion.chunk_store import ChunkStore
from ingestion.document_store import DocumentStore
from ingestion.segment_store import SegmentStore
from models.document_schema import (
    ChunkBatchIds,
    ChunkBatchResult,
    ChunkContentUpdate,
    ChunkEnabledUpdate,
    ChunkGoldUpdate,
    ChunkListOut,
    ChunkOut,
    ChunkStatsOut,
    DocumentBatchDelete,
    DocumentBatchResult,
    DocumentBatchStatusUpdate,
    DocumentChunkOut,
    DocumentCountsOut,
    DocumentDetailOut,
    DocumentDownloadOut,
    DocumentListOut,
    DocumentOut,
    DocumentStatusUpdate,
    DocumentSummaryOut,
)
from models.user_model import User
from utils.auth import get_current_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/knowledge/documents", tags=["知识库文档"])

# 生成摘要的正文上限：摘要只需要判断「这篇讲什么」，
# 喂全文既慢又容易超出上下文，取前 N 字足够。
SUMMARY_SOURCE_MAX_CHARS = settings.document_summary_max_chars


def _to_out(row) -> DocumentOut:
    data = row.to_dict()
    return DocumentOut(**data)


def _require(row, doc_id: str):
    if row is None:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail=f"文档不存在或无权访问: {doc_id}",
        )
    return row


@router.get(
    "/counts",
    response_model=DocumentCountsOut,
    summary="各状态文档数",
    description="用于列表页筛选标签的计数。关键词生效，状态筛选不生效（否则角标恒为当前筛选值）",
)
async def document_counts(
    keyword: Optional[str] = Query(default=None, description="搜索关键词（与列表一致）"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentCountsOut:
    counts = await DocumentStore(db).counts(
        keyword=keyword, username=current_user.username
    )
    return DocumentCountsOut(**counts)


@router.get(
    "",
    response_model=DocumentListOut,
    summary="文档列表",
    description="支持关键词搜索、状态筛选、三种排序（上传时间/名称/召回次数）与分页",
)
async def list_documents(
    page: int = Query(default=1, ge=1, description="页码，从 1 开始"),
    page_size: int = Query(default=10, ge=1, le=200, description="每页条数"),
    keyword: Optional[str] = Query(default=None, description="按文件名模糊搜索"),
    status_filter: Optional[str] = Query(
        default=None,
        alias="status",
        description="状态筛选：active / disabled / archived；不传为全部",
    ),
    sort_by: str = Query(
        default="upload_time", description="排序字段：upload_time / name / recall_count"
    ),
    order: str = Query(default="desc", description="排序方向：asc / desc"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentListOut:
    if sort_by not in ("upload_time", "name", "recall_count"):
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail=f"不支持的排序字段: {sort_by}",
        )
    if order not in ("asc", "desc"):
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail=f"不支持的排序方向: {order}",
        )

    rows, total = await DocumentStore(db).list_documents(
        page=page,
        page_size=page_size,
        keyword=keyword,
        status=status_filter,
        sort_by=sort_by,
        order=order,
        username=current_user.username,
    )
    return DocumentListOut(
        items=[_to_out(r) for r in rows],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.post(
    "/batch/status",
    response_model=DocumentBatchResult,
    summary="批量变更状态",
    description="前端底部操作栏的启用/禁用/归档。逐条返回结果，单个失败不影响其余",
)
async def batch_update_status(
    payload: DocumentBatchStatusUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentBatchResult:
    store = DocumentStore(db)
    result = DocumentBatchResult()

    for doc_id in payload.doc_ids:
        try:
            row = await store.get_document(doc_id, username=current_user.username)
            if row is None:
                result.failed.append({"doc_id": doc_id, "error": "文档不存在或无权访问"})
                continue
            await store.update_status([doc_id], payload.status)
            result.succeeded.append(doc_id)
        except Exception as e:
            logger.error(f"[文档] 批量状态变更失败 doc_id={doc_id}: {e}")
            result.failed.append({"doc_id": doc_id, "error": str(e)})

    return result


@router.post(
    "/batch/delete",
    response_model=DocumentBatchResult,
    summary="批量删除文档",
    description="级联删除向量库点、分段行与文档行。逐条返回结果，单个失败不影响其余",
)
async def batch_delete_documents(
    payload: DocumentBatchDelete,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentBatchResult:
    store = DocumentStore(db)
    result = DocumentBatchResult()

    for doc_id in payload.doc_ids:
        try:
            row = await store.get_document(doc_id, username=current_user.username)
            if row is None:
                result.failed.append({"doc_id": doc_id, "error": "文档不存在或无权访问"})
                continue
            await _delete_one(store, doc_id)
            result.succeeded.append(doc_id)
        except Exception as e:
            logger.error(f"[文档] 批量删除失败 doc_id={doc_id}: {e}")
            result.failed.append({"doc_id": doc_id, "error": str(e)})

    return result


@router.get(
    "/{doc_id}",
    response_model=DocumentDetailOut,
    summary="文档详情",
    description="返回列表字段 + 分块结构（父块在前、块内按序），供行内「预览」使用",
)
async def get_document_detail(
    doc_id: str,
    chunk_limit: int = Query(default=500, ge=1, le=2000, description="最多返回多少个分块"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentDetailOut:
    store = DocumentStore(db)
    row = _require(
        await store.get_document(doc_id, username=current_user.username), doc_id
    )

    segments = await store.list_chunks(doc_id, limit=chunk_limit)
    chunks = [
        DocumentChunkOut(
            id=s.id,
            chunk_id=s.chunk_id,
            is_parent=s.is_parent,
            segment_index=s.segment_index,
            content=s.content,
            char_count=s.char_count,
        )
        for s in segments
    ]

    data = row.to_dict()
    return DocumentDetailOut(**data, chunks=chunks, chunk_total=len(chunks))


@router.get(
    "/{doc_id}/download",
    response_model=DocumentDownloadOut,
    summary="获取下载链接",
    description="返回原始文件的临时下载地址（COS 预签名，有效期 1 小时）",
)
async def download_document(
    doc_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentDownloadOut:
    store = DocumentStore(db)
    row = _require(
        await store.get_document(doc_id, username=current_user.username), doc_id
    )

    url = ""
    if row.cos_key:
        try:
            from ingestion.cos_service import get_cos_service

            url = await asyncio.to_thread(
                get_cos_service().get_file_url, row.cos_key, 3600
            )
        except Exception as e:
            # 预签名失败就退回库里存的静态 URL（可能已过期，但聊胜于无）
            logger.warning(f"[文档] 生成预签名下载链接失败，回退静态 URL: {e}")
            url = row.cos_url or ""

    if not url:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND,
            detail="该文档没有可用的下载地址（可能未记录原始文件）",
        )
    return DocumentDownloadOut(doc_id=doc_id, name=row.original_name, url=url)


@router.patch(
    "/{doc_id}/status",
    response_model=DocumentOut,
    summary="变更单个文档状态",
    description="启用 / 禁用 / 归档。禁用的文档会从检索结果中被后过滤掉",
)
async def update_document_status(
    doc_id: str,
    payload: DocumentStatusUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentOut:
    store = DocumentStore(db)
    _require(await store.get_document(doc_id, username=current_user.username), doc_id)
    await store.update_status([doc_id], payload.status)
    row = _require(await store.get_document(doc_id), doc_id)
    return _to_out(row)


@router.post(
    "/{doc_id}/summary",
    response_model=DocumentSummaryOut,
    summary="生成文档摘要",
    description="基于文档正文生成摘要并落库。调用方需注意这是 LLM 调用，耗时数秒",
)
async def generate_summary(
    doc_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> DocumentSummaryOut:
    store = DocumentStore(db)
    row = _require(
        await store.get_document(doc_id, username=current_user.username), doc_id
    )

    segments = await store.list_chunks(doc_id, limit=200)
    if not segments:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST,
            detail="该文档没有分块内容，无法生成摘要",
        )

    # 优先用父块（正文更完整）；没有父块时退回全部块
    parents = [s.content for s in segments if s.is_parent]
    source = "\n\n".join(parents if parents else [s.content for s in segments])
    source = source[:SUMMARY_SOURCE_MAX_CHARS]

    try:
        from core.llm import get_chat_model

        model = get_chat_model(
            settings.document_summary_model,
            temperature=0.3,
            streaming=False,
            enable_thinking=False,
        )
        message = await model.ainvoke(
            [
                (
                    "system",
                    "你是知识库管理助手。请用中文为给定文档生成一段摘要，"
                    "200 字以内，说明文档主题、适用场景与关键内容，"
                    "只输出摘要正文，不要任何前缀或解释。",
                ),
                ("human", f"文件名：{row.original_name}\n\n正文：\n{source}"),
            ]
        )
        summary = str(getattr(message, "content", "") or "").strip()
    except Exception as e:
        logger.error(f"[文档] 生成摘要失败 doc_id={doc_id}: {e}")
        raise HTTPException(
            status_code=http_status.HTTP_502_BAD_GATEWAY,
            detail=f"生成摘要失败: {e}",
        )

    if not summary:
        raise HTTPException(
            status_code=http_status.HTTP_502_BAD_GATEWAY, detail="模型未返回内容"
        )

    row.summary = summary
    await db.commit()

    return DocumentSummaryOut(doc_id=doc_id, summary=summary)


@router.delete(
    "/{doc_id}",
    status_code=http_status.HTTP_204_NO_CONTENT,
    summary="删除文档",
    description="级联删除向量库点、分段行与文档行",
)
async def delete_document(
    doc_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    store = DocumentStore(db)
    _require(await store.get_document(doc_id, username=current_user.username), doc_id)
    await _delete_one(store, doc_id)


# ----------------------------------------------------------------------
# 内部：删除级联
# ----------------------------------------------------------------------
async def _delete_one(store: DocumentStore, doc_id: str) -> None:
    """删除一篇文档的全部痕迹：向量库 → 分段表 → 文档行。

    **顺序不能反**，两个方向的失败后果不对称：

    - 先删向量：向量删除失败 → 直接抛错、MySQL 一行不动，用户重试即可，
      最坏是「文档还在」；反过来先删 MySQL 再删向量，一旦向量删除失败，
      库里会出现一篇「列表里看不见、却仍被检索命中」的幽灵文档 ——
      用户无法通过任何界面操作清掉它（这正是最难排查的一类脏数据）。
    - 分段表与文档行在同一个事务里提交，避免「文档行没了、分块还在」。
    """
    from embeddings.embedding_deal import EmbeddingHandler

    try:
        handler = EmbeddingHandler(settings.api_key)
        await asyncio.to_thread(handler.delete_by_doc_id, doc_id)
    except Exception as e:
        logger.error(f"[文档] 删除向量库点失败 doc_id={doc_id}: {e}")
        raise HTTPException(
            status_code=http_status.HTTP_502_BAD_GATEWAY,
            detail=f"删除向量库数据失败，文档未删除（可重试）: {e}",
        )

    await store.delete_rows([doc_id])
    logger.info(f"[文档] 已删除 doc_id={doc_id}（向量库 + 分段 + 文档行）")


# ======================================================================
# §38 分块管理
# ======================================================================
#
# 这一组接口的核心风险是**向量库与 MySQL 分叉**。统一遵循：
#
#   1. 写操作先改向量库、成功后再改 MySQL；向量库失败直接抛 502，
#      MySQL 一行不动（用户重试即可）。
#   2. 任何改动之后都失效语义缓存 + 检索缓存 —— 不清的话用户会看到
#      「改了内容但回答还是老的」，并据此判断"功能没生效"。
#   3. 父块在向量库里没有点，所有同步都要容忍 "missing"（那不是错误）。


async def _invalidate_caches() -> None:
    """知识库内容变更后清缓存（best-effort）。

    语义缓存决定"相同问题直接复用旧答案"，检索缓存决定"相同查询复用旧文档集"。
    两者任意一个没清，用户改完分块去提问都还是旧内容。
    """
    try:
        from rag.rag_conversation_service import invalidate_kb_semantic_cache

        await invalidate_kb_semantic_cache()
    except Exception as e:
        logger.warning(f"[§38] 语义缓存失效失败（非致命）: {e}")

    try:
        from rag.retrieval_cache import get_retrieval_cache

        cache = get_retrieval_cache()
        if cache is not None and getattr(cache, "enabled", False):
            await cache.invalidate_all()
            logger.info("[§38] 检索缓存已清空")
    except Exception as e:
        logger.warning(f"[§38] 检索缓存失效失败（非致命）: {e}")


async def _sync_doc_stats(store: DocumentStore, chunk_store: ChunkStore, doc_id: str) -> None:
    """分块变动后回写文档级统计（字符数 / 检索单元数 / 父块数）。"""
    try:
        stats = await chunk_store.stats(doc_id)
        await store.refresh_stats(
            doc_id,
            char_count=stats["char_total"],
            chunk_count=stats["unit_count"],
            parent_count=stats["parent_count"],
        )
    except Exception as e:
        logger.warning(f"[§38] 回写文档统计失败（非致命）: {e}")


@router.get(
    "/{doc_id}/chunks",
    response_model=ChunkListOut,
    summary="分块列表",
    description=(
        "父子模式下**按父块分页**，子块嵌在父块的 children 里；"
        "通用模式下按分块分页。total 是分页单元数，不是分块总数"
    ),
)
async def list_chunks(
    doc_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    keyword: Optional[str] = Query(default=None, description="按正文模糊搜索"),
    status_filter: str = Query(
        default="all", alias="status", description="all / enabled / disabled"
    ),
    gold_only: bool = Query(default=False, description="只看 gold 片段"),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChunkListOut:
    doc_store = DocumentStore(db)
    _require(
        await doc_store.get_document(doc_id, username=current_user.username), doc_id
    )

    items, total, mode = await ChunkStore(db).list_chunks(
        doc_id,
        page=page,
        page_size=page_size,
        keyword=keyword,
        status=status_filter,
        gold_only=gold_only,
    )
    return ChunkListOut(
        items=[ChunkOut(**item) for item in items],
        total=total,
        page=page,
        page_size=page_size,
        segment_mode=mode,
    )


@router.get(
    "/{doc_id}/chunks/stats",
    response_model=ChunkStatsOut,
    summary="分块技术参数",
    description="右栏统计：分块数、父/子数量、平均长度、gold 数、禁用数、召回合计",
)
async def chunk_stats(
    doc_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChunkStatsOut:
    _require(
        await DocumentStore(db).get_document(doc_id, username=current_user.username),
        doc_id,
    )
    return ChunkStatsOut(**await ChunkStore(db).stats(doc_id))


@router.patch(
    "/{doc_id}/chunks/{chunk_id}",
    response_model=ChunkOut,
    summary="编辑分块正文",
    description=(
        "子块会重新 embedding 并覆盖同一个向量点；父块只改 MySQL"
        "（父块不参与召回，改它不影响检索命中）"
    ),
)
async def update_chunk_content(
    doc_id: str,
    chunk_id: str,
    payload: ChunkContentUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChunkOut:
    from embeddings.embedding_deal import EmbeddingHandler

    _require(
        await DocumentStore(db).get_document(doc_id, username=current_user.username),
        doc_id,
    )

    chunk_store = ChunkStore(db)
    row = await chunk_store.get_chunk(chunk_id)
    if row is None or row.doc_id != doc_id:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND, detail=f"分块不存在: {chunk_id}"
        )

    content = payload.content.strip()
    if not content:
        raise HTTPException(
            status_code=http_status.HTTP_400_BAD_REQUEST, detail="正文不能为空"
        )

    # 先写向量库：失败则 MySQL 不动，避免"库里是新文本、检索命中旧文本"的分叉
    meta = dict(row.segment_metadata or {})
    meta.update(
        {
            "chunk_id": row.chunk_id,
            "doc_id": row.doc_id,
            "is_parent": row.is_parent,
            "original_name": row.original_name,
            "auth_option": row.auth_option,
            "is_gold": bool(row.is_gold),
            # 只有被禁用过的块才有这个字段（与检索侧 must_not 口径一致）
            **({} if row.enabled else {"chunk_enabled": False}),
        }
    )
    try:
        handler = EmbeddingHandler(settings.api_key)
        wrote = await asyncio.to_thread(
            handler.upsert_chunk_point, chunk_id, content, meta
        )
    except Exception as e:
        logger.error(f"[§38] 重写向量点失败 chunk_id={chunk_id}: {e}")
        raise HTTPException(
            status_code=http_status.HTTP_502_BAD_GATEWAY,
            detail=f"重新向量化失败，内容未修改: {e}",
        )

    updated = await chunk_store.update_content(chunk_id, content, {})
    if not wrote:
        logger.info(
            f"[§38] {chunk_id} 不在向量库（父块），只更新了 MySQL 正文"
        )

    await _invalidate_caches()
    await _sync_doc_stats(DocumentStore(db), chunk_store, doc_id)

    item = {
        "id": updated.id,
        "chunk_id": updated.chunk_id,
        "doc_id": updated.doc_id,
        "parent_id": updated.parent_id,
        "is_parent": updated.is_parent,
        "segment_index": updated.segment_index,
        "content": updated.content,
        "char_count": updated.char_count,
        "enabled": updated.enabled,
        "is_gold": bool(updated.is_gold),
        "is_edited": bool(updated.is_edited),
        "recall_count": int(updated.chunk_recall_count or 0),
        "updated_at": updated.updated_at,
    }
    return ChunkOut(**item)


@router.patch(
    "/{doc_id}/chunks/{chunk_id}/enabled",
    response_model=ChunkOut,
    summary="启用/禁用分块",
    description="禁用的块会在 Qdrant 过滤阶段被排除，不占用 top_k 名额",
)
async def set_chunk_enabled(
    doc_id: str,
    chunk_id: str,
    payload: ChunkEnabledUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChunkOut:
    result = await _apply_chunk_flags(
        db,
        doc_id,
        current_user.username,
        [chunk_id],
        flags={"chunk_enabled": not payload.enabled} if not payload.enabled else {},
        db_values={"enabled": payload.enabled},
        strict=True,
    )
    return result[0]


@router.patch(
    "/{doc_id}/chunks/{chunk_id}/gold",
    response_model=ChunkOut,
    summary="gold 标注",
    description=(
        "标记/取消 gold 片段。默认仅做候选内有界上移（最多 2 位），"
        "不改变召回集合；可用 gold_chunk_boost_enabled 关闭"
    ),
)
async def set_chunk_gold(
    doc_id: str,
    chunk_id: str,
    payload: ChunkGoldUpdate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChunkOut:
    result = await _apply_chunk_flags(
        db,
        doc_id,
        current_user.username,
        [chunk_id],
        flags={"is_gold": payload.is_gold},
        db_values={"is_gold": payload.is_gold},
        strict=False,
    )
    return result[0]


@router.post(
    "/{doc_id}/chunks/batch/enabled",
    response_model=ChunkBatchResult,
    summary="批量启用/禁用分块",
)
async def batch_set_chunk_enabled(
    doc_id: str,
    payload: ChunkBatchIds,
    enabled: bool = Query(default=False),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChunkBatchResult:
    items = await _apply_chunk_flags(
        db,
        doc_id,
        current_user.username,
        payload.chunk_ids,
        flags={"chunk_enabled": not enabled} if not enabled else {},
        db_values={"enabled": enabled},
        strict=True,
    )
    # 只回报真正改动成功的（不存在/不属于本文档的会被过滤掉）
    return ChunkBatchResult(succeeded=[i.chunk_id for i in items])


@router.post(
    "/{doc_id}/chunks/batch/gold",
    response_model=ChunkBatchResult,
    summary="批量 gold 标注",
)
async def batch_set_chunk_gold(
    doc_id: str,
    payload: ChunkBatchIds,
    is_gold: bool = Query(default=True),
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChunkBatchResult:
    items = await _apply_chunk_flags(
        db,
        doc_id,
        current_user.username,
        payload.chunk_ids,
        flags={"is_gold": is_gold},
        db_values={"is_gold": is_gold},
        strict=False,
    )
    return ChunkBatchResult(succeeded=[i.chunk_id for i in items])


@router.delete(
    "/{doc_id}/chunks/{chunk_id}",
    status_code=http_status.HTTP_204_NO_CONTENT,
    summary="删除分块",
    description="删除父块会级联删除其子块；先删向量点，再删 MySQL 行",
)
async def delete_chunk(
    doc_id: str,
    chunk_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> None:
    await _delete_chunks(db, doc_id, current_user.username, [chunk_id])


@router.post(
    "/{doc_id}/chunks/batch/delete",
    response_model=ChunkBatchResult,
    summary="批量删除分块",
)
async def batch_delete_chunks(
    doc_id: str,
    payload: ChunkBatchIds,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> ChunkBatchResult:
    await _delete_chunks(db, doc_id, current_user.username, payload.chunk_ids)
    return ChunkBatchResult(succeeded=list(payload.chunk_ids))


# ----------------------------------------------------------------------
# 内部：分块状态同步
# ----------------------------------------------------------------------

async def _apply_chunk_flags(
    db: AsyncSession,
    doc_id: str,
    username: str,
    chunk_ids: list,
    flags: dict,
    db_values: dict,
    strict: bool,
) -> list:
    """把块级标记同时写进向量 payload 与 MySQL。

    :param flags: 要合并进向量 metadata 的键（`enabled=False` 时给
                  `{"chunk_enabled": False}`；恢复启用时给 `{}`，
                  表示把该字段覆盖成缺失 —— 这里用 True 更稳，见下）
    :param strict: True=向量库失败即抛错（启用/禁用必须可靠，
                  否则用户以为禁用了其实还在被检索）；
                   False=失败只记日志（gold 只影响排序，不值得阻断用户操作）
    """
    from embeddings.embedding_deal import EmbeddingHandler

    _require(
        await DocumentStore(db).get_document(doc_id, username=username), doc_id
    )

    chunk_store = ChunkStore(db)
    # 校验归属，避免拿别的文档的 doc_id 去改这个 chunk
    valid_ids = []
    for cid in chunk_ids:
        row = await chunk_store.get_chunk(cid)
        if row is not None and row.doc_id == doc_id:
            valid_ids.append(cid)
    if not valid_ids:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND, detail="没有可操作的分块"
        )

    # 启用时显式写 True 而不是删除字段：
    # 删除字段需要 overwrite_payload（会丢掉整块 metadata），
    # 而 `must_not: chunk_enabled == False` 对 True 与「字段缺失」效果相同，
    # 显式 True 的语义更清楚、也更容易排查。
    vector_flags = dict(flags)
    if "chunk_enabled" not in vector_flags and "enabled" in db_values:
        if db_values["enabled"]:
            vector_flags["chunk_enabled"] = True

    try:
        handler = EmbeddingHandler(settings.api_key)
        await asyncio.to_thread(
            handler.update_chunk_metadata, valid_ids, vector_flags
        )
    except Exception as e:
        logger.error(f"[§38] 同步向量 payload 失败: {e}")
        if strict:
            raise HTTPException(
                status_code=http_status.HTTP_502_BAD_GATEWAY,
                detail=f"同步向量库失败，未修改任何数据（可重试）: {e}",
            )

    if "enabled" in db_values:
        await chunk_store.set_enabled(valid_ids, db_values["enabled"])
    if "is_gold" in db_values:
        await chunk_store.set_gold(valid_ids, db_values["is_gold"])

    await _invalidate_caches()

    items = []
    for cid in valid_ids:
        row = await chunk_store.get_chunk(cid)
        if row is None:
            continue
        items.append(
            ChunkOut(
                id=row.id,
                chunk_id=row.chunk_id,
                doc_id=row.doc_id,
                parent_id=row.parent_id,
                is_parent=row.is_parent,
                segment_index=row.segment_index,
                content=row.content,
                char_count=row.char_count,
                enabled=row.enabled,
                is_gold=bool(row.is_gold),
                is_edited=bool(row.is_edited),
                recall_count=int(row.chunk_recall_count or 0),
                updated_at=row.updated_at,
            )
        )
    return items


async def _delete_chunks(
    db: AsyncSession, doc_id: str, username: str, chunk_ids: list
) -> None:
    """删除分块：向量点 → MySQL 行 → 回写文档统计。"""
    from embeddings.embedding_deal import EmbeddingHandler

    _require(
        await DocumentStore(db).get_document(doc_id, username=username), doc_id
    )

    chunk_store = ChunkStore(db)
    targets = await chunk_store.collect_delete_targets(chunk_ids)
    if not targets:
        raise HTTPException(
            status_code=http_status.HTTP_404_NOT_FOUND, detail="没有可删除的分块"
        )

    try:
        handler = EmbeddingHandler(settings.api_key)
        await asyncio.to_thread(handler.delete_chunk_points, targets)
    except Exception as e:
        logger.error(f"[§38] 删除向量点失败: {e}")
        raise HTTPException(
            status_code=http_status.HTTP_502_BAD_GATEWAY,
            detail=f"删除向量库数据失败，分块未删除（可重试）: {e}",
        )

    deleted = await chunk_store.delete_rows(targets)
    logger.info(f"[§38] 删除分块 {deleted} 行（目标 {len(targets)} 个，含级联子块）")

    await _invalidate_caches()
    await _sync_doc_stats(DocumentStore(db), chunk_store, doc_id)


__all__ = ["router"]
