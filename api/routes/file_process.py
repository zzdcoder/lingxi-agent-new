"""
文件处理路由

提供文件清洗和分块预览API
"""

import logging

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from core import get_db, settings
from core.exceptions import FileProcessingException
from core.rate_limit import SCOPE_FILE_PROCESS, rate_limit
from models import User
from models.document_model import (
    VECTOR_FAILED,
    VECTOR_SUCCESS,
)
import os
from models.file_schema import FileDDLAndSplitInput, FileDDLAndSplitOutput
from ingestion.fileddl_service import get_file_ddl_split_service
from embeddings import embedding_deal
from rag.rag_conversation_service import invalidate_kb_semantic_cache
from utils import get_current_user


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/file", tags=["文件处理"])


def _document_stats(chunks: list, vectorized_chunks: list) -> dict:
    """从切分结果统计文档级指标（§37）。

    `char_count` 取**父块正文之和**（有父块时）：父子模式下父块覆盖全文，
    而把所有块相加会把同一段文字重复计入（子块是从父块里切出来的）。
    general 模式没有父块，只能按块相加 —— 重叠部分会被重复计入，
    这是可接受的近似（前端的"字符数"是规模感知，不是审计口径）。

    `chunk_count` 是**真正写进向量库的点数**，不是切分产出的块数：
    §35 之后父块不向量化，用总块数会让页面上的数字大于实际可检索单元。
    """
    parents = [c for c in chunks if (c.metadata or {}).get("is_parent")]
    if parents:
        char_count = sum(len(c.page_content or "") for c in parents)
    else:
        char_count = sum(len(c.page_content or "") for c in chunks)

    first_meta = (chunks[0].metadata or {}) if chunks else {}
    return {
        "char_count": char_count,
        "chunk_count": len(vectorized_chunks),
        "parent_count": len(parents),
        "segment_mode": str(first_meta.get("segment_mode") or "general"),
        "auth_option": str(first_meta.get("auth_option") or "public"),
        "create_username": first_meta.get("create_username"),
        "belong_domain": first_meta.get("belong_domain") or [],
    }


async def _persist_document(
    db: AsyncSession,
    doc_id: str | None,
    input_data: FileDDLAndSplitInput,
    chunks: list,
    vectorized_chunks: list,
) -> None:
    """把「向量化成功的文档」写进 `knowledge_document`（§37）。

    失败**不阻断**入库：文档已经进向量库、可被检索了，
    只是管理台列表里少一行 —— 让整次上传因为「列表元数据写失败」而报错，
    等于用次要功能否决主要功能。
    """
    if not doc_id:
        logger.warning("[§37] 缺少 doc_id，跳过文档表落库（管理台将看不到这篇）")
        return

    try:
        from ingestion.document_store import DocumentStore
        from models.file_model import UploadedFile

        stats = _document_stats(chunks, vectorized_chunks)

        # 原始文件信息（下载链接、体积）；文件记录不存在时留空，不阻断
        uploaded = await db.get(UploadedFile, input_data.file_id)
        merged_metadata: dict = {}
        for meta in input_data.metadata_list or []:
            merged_metadata.update(meta)

        await DocumentStore(db).upsert_document(
            doc_id,
            original_name=(uploaded.original_name if uploaded else "") or "",
            file_type=input_data.file_type,
            segment_mode=stats["segment_mode"],
            char_count=stats["char_count"],
            chunk_count=stats["chunk_count"],
            parent_count=stats["parent_count"],
            auth_option=stats["auth_option"],
            create_username=stats["create_username"],
            file_id=input_data.file_id,
            belong_domain=stats["belong_domain"],
            doc_metadata=merged_metadata,
            cos_key=uploaded.cos_key if uploaded else None,
            cos_url=uploaded.cos_url if uploaded else None,
            size=uploaded.size if uploaded else 0,
            vector_status=VECTOR_SUCCESS,
        )
        logger.info(
            f"[§37] 文档表已更新: doc_id={doc_id}, "
            f"字符 {stats['char_count']}, 检索单元 {stats['chunk_count']}, "
            f"父块 {stats['parent_count']}"
        )
    except Exception as e:
        # 回滚可能被污染的会话，否则后续操作（如清缓存）也会失败
        try:
            await db.rollback()
        except Exception:
            pass
        logger.error(f"[§37] 文档表落库失败（不阻断入库）: {e}")


async def _mark_document_vector_failed(
    db: AsyncSession, doc_id: str | None, error: str
) -> None:
    """向量化失败时把文档标记为 failed（不抛异常）。"""
    if not doc_id:
        return
    try:
        from ingestion.document_store import DocumentStore

        await DocumentStore(db).mark_vector_failed(doc_id, error)
    except Exception as e:
        logger.warning(f"[§37] 标记向量化失败时出错（忽略）: {e}")


async def _persist_segments(db: AsyncSession, doc_id: str | None, chunks: list) -> bool:
    """把分段写入关系库（§35）。

    为什么要先落关系库、再写向量：
    分段表是**事实源**（父块只存在这里），向量库是可重建的检索索引。
    先写事实源的好处是失败方向可控 —— 分段写成功而向量失败，结果是
    「检索不到」，用户无感、重跑即可；反过来则会留下指向不存在父块的子块，
    检索时表现为上下文莫名其妙变短，很难排查。

    :return: True 表示分段已落库，向量库可以只写子块；
             False 表示降级为旧行为（父块也写进向量库）。
    """
    if not getattr(settings, "segment_store_enabled", False):
        return False
    if not doc_id:
        logger.warning("[§35] 缺少 doc_id，跳过分段落库（退回向量库存父块）")
        return False

    try:
        from ingestion.segment_store import SegmentStore

        store = SegmentStore(db)
        count = await store.replace_document(doc_id, chunks)

        # 入库后自检：分段表里的父/子块数必须与切分结果一致。
        # 不一致通常意味着主键冲突（chunk_id 撞了）或事务没提交成功，
        # 而这类问题在检索侧只表现为"偶尔回填不到父块"，线上极难发现。
        expected_parents = sum(1 for c in chunks if (c.metadata or {}).get("is_parent"))
        expected_children = len(chunks) - expected_parents
        parents, children = await store.counts(doc_id)
        if (parents, children) != (expected_parents, expected_children):
            logger.warning(
                f"[§35] 分段表自检不一致: doc_id={doc_id} "
                f"期望 父{expected_parents}/子{expected_children}，"
                f"实际 父{parents}/子{children}"
            )

        logger.info(
            f"[§35] 分段落库完成: doc_id={doc_id}, 写入 {count} 行"
            f"（父 {parents} / 子 {children}）"
        )
        return count > 0
    except Exception as e:
        # 不阻断入库：退回旧行为（父块也写向量），检索仍可工作
        logger.error(f"[§35] 分段落库失败，退回「父块写向量」模式: {e}")
        return False



@router.post("/process", response_model=FileDDLAndSplitOutput)
async def process_file(
    input_data: FileDDLAndSplitInput,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(get_current_user),
    _rate_limited: None = Depends(rate_limit(SCOPE_FILE_PROCESS)),
):
    """
    预览文件清洗和分块结果

    :param input_data: 文件处理参数
    :param db: 数据库会话
    :return: 分块后的文档列表
    """
    try:
        logger.info(f"开始处理文件: {input_data.file_id}, 类型: {input_data.file_type}")

        service = get_file_ddl_split_service()
        result = await service.process(input_data, db,current_user.username)

        logger.info(f"文件处理完成: {input_data.file_id}, 生成 {len(result.deal_result)} 个块")

        if input_data.save_embedding:
            logger.info(f"开始向量存储: file_id={input_data.file_id}, 块数={len(result.deal_result)}")

            # 从 chunk 元数据中提取 doc_id（如果用户传了的话）
            doc_id = None
            if result.deal_result and result.deal_result[0].metadata:
                doc_id = result.deal_result[0].metadata.get("doc_id")
                if doc_id:
                    logger.info(f"检测到 doc_id={doc_id}，将执行覆盖更新（先删后插）")

            # 步骤 1: 分段写入关系库（§35，失败自动降级）
            segments_stored = await _persist_segments(db, doc_id, result.deal_result)

            # 步骤 2: 向量存储
            try:
                handler = embedding_deal.EmbeddingHandler(settings.api_key)

                docs_for_vectors = result.deal_result
                if segments_stored:
                    # §35：父块已在关系库，向量库只保留子块（检索单元）。
                    # 父块不向量化 ≈ 省掉 1/(1+子父比) 的 embedding 与存储开销，
                    # 也免去了"父块必须被 must_not 排除"这条易踩的规则。
                    docs_for_vectors = [
                        chunk
                        for chunk in result.deal_result
                        if not (chunk.metadata or {}).get("is_parent")
                    ]
                    if not docs_for_vectors:
                        logger.warning(
                            f"[§35] file_id={input_data.file_id} 父子模式下没有子块，"
                            f"向量库将不写入任何点"
                        )

                await handler.save_to_vectors(docs_for_vectors, doc_id=doc_id)
                logger.info(
                    f"向量存储成功: file_id={input_data.file_id}, doc_id={doc_id}, "
                    f"写入块数={len(docs_for_vectors)}"
                )
            except Exception as e:
                logger.error(f"向量存储失败: file_id={input_data.file_id}, 错误: {e}")
                # §37：向量化失败也要留痕，否则管理台上这篇文档会凭空消失
                # （列表里看不到、检索也搜不到，用户无从判断是"没上传"还是"传坏了"）
                await _mark_document_vector_failed(db, doc_id, str(e))
                raise FileProcessingException(f"向量存储失败: {str(e)}")

            # 步骤 2.5: 记录「向量化成功的文档」（§37，失败不阻断）
            await _persist_document(
                db, doc_id, input_data, result.deal_result, docs_for_vectors
            )

            # 步骤 3: 知识库变更，清除语义缓存（缓存失效失败不阻断文件处理）
            try:
                await invalidate_kb_semantic_cache()
                logger.info(f"语义缓存已清除: file_id={input_data.file_id}")
            except Exception as e:
                logger.warning(f"语义缓存清除失败（非致命）: file_id={input_data.file_id}, 错误: {e}")

        return result

    except FileProcessingException:
        raise
    except Exception as e:
        logger.error(f"文件处理失败: {e}")
        raise FileProcessingException(f"文件处理失败: {str(e)}")
