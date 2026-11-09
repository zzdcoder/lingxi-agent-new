"""
分段存取层（§35）

`document_segment` 表是父子关系的事实源。本模块只做三件事：
写入（按文档整体替换）、回填查询（含权限过滤）、删除。

设计要点：

1. **替换而非追加**：同一 `doc_id` 的旧分段在同一个事务里删掉再写，
   保证「重新处理一次文件」得到的是覆盖语义，不会新旧两份并存。
2. **主键与向量点同源**：`id = point_id_of(chunk_id)`，因此
   「向量检索命中 → 主键回查」是一步换算，不需要额外的映射表。
3. **父块不再依赖向量库**：父块只在这里，向量库里只有子块，
   回填是一次 `WHERE id IN (...)` 的主键查询（毫秒级）。
4. **失败必须可降级**：任何异常由调用方捕获后退回「向量库回填」旧路径，
   不允许因为分段表不可用导致问答链路整体失败。
"""

import json
import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import delete, func, or_, select, and_
from sqlalchemy.ext.asyncio import AsyncSession

from embeddings.embedding_deal import point_id_of
from models.segment_model import DocumentSegment

logger = logging.getLogger(__name__)

# 上提到独立列的字段，不再重复写进 segment_metadata
_LIFTED_KEYS = {
    "chunk_id",
    "doc_id",
    "file_id",
    "parent_id",
    "is_parent",
    "paragraph",
    "original_name",
    "auth_option",
    "create_username",
    "child_index",
    "parent_index",
    "chunk_index",
    "chunk_size",
    "total_chunks",
    "create_time",
    "file_type",
    "segment_mode",
    "chunk_role",
}


def _json_safe(value: Any) -> Any:
    """保证元数据可被 JSON 序列化。

    分割器写进去的 `create_time` 是字符串，但业务 `metadata_list` 可能是任意结构；
    这里用 `default=str` 兜底，宁可变字符串也不能让整批入库失败。
    """
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _to_row(doc: Any) -> Optional[DocumentSegment]:
    """把一个 Document/ChunkResult 转成分段行。"""
    metadata = dict(getattr(doc, "metadata", None) or {})
    content = str(getattr(doc, "page_content", "") or "")
    chunk_id = str(metadata.get("chunk_id") or "").strip()
    doc_id = str(metadata.get("doc_id") or metadata.get("file_id") or "").strip()

    # 没有 chunk_id 的历史数据不写入分段表：主键无法稳定派生，
    # 强行用正文哈希会和别的文档撞主键（§34.1 已修，但老数据仍可能存在）。
    if not chunk_id or not doc_id:
        return None

    is_parent = bool(metadata.get("is_parent"))
    raw_parent = metadata.get("parent_id")
    parent_row_id = None
    if not is_parent and raw_parent:
        parent_row_id = point_id_of(str(raw_parent))

    segment_metadata = {k: v for k, v in metadata.items() if k not in _LIFTED_KEYS}

    raw_index = metadata.get("parent_index") if is_parent else metadata.get("child_index")
    try:
        segment_index = int(raw_index or 0)
    except (TypeError, ValueError):
        segment_index = 0

    return DocumentSegment(
        id=point_id_of(chunk_id),
        chunk_id=chunk_id,
        doc_id=doc_id,
        file_id=(str(metadata.get("file_id")) if metadata.get("file_id") else None),
        parent_id=parent_row_id,
        is_parent=is_parent,
        segment_index=segment_index,
        content=content,
        char_count=len(content),
        original_name=(
            str(metadata.get("original_name")) if metadata.get("original_name") else None
        ),
        auth_option=str(metadata.get("auth_option") or "public"),
        create_username=(
            str(metadata.get("create_username")) if metadata.get("create_username") else None
        ),
        segment_metadata=_json_safe(segment_metadata) or None,
        enabled=True,
    )


class SegmentStore:
    """`document_segment` 的读写封装（每个请求复用同一个 AsyncSession）。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    async def replace_document(
        self,
        doc_id: str,
        documents: Iterable[Any],
        commit: bool = True,
    ) -> int:
        """按文档整体替换分段（删除旧行 → 写入新行）。

        为什么先删后写而不是逐条 upsert：
        - 重新切分后块的数量和边界都可能变（父块减少、子块重排），
          逐条 upsert 会留下上一版的孤儿行；
        - 单一 `DELETE WHERE doc_id` 是走索引的，成本可以忽略。

        :param doc_id: 文档标识
        :param documents: Document / ChunkResult 列表（父块与子块混排）
        :param commit: 是否立即提交。调用方若需要「分段先落库、再写向量」，
                       用 `commit=True`（默认）；事务内的批处理可传 False。
        :return: 实际写入的行数
        """
        if not doc_id:
            raise ValueError("doc_id 不能为空")

        rows: List[DocumentSegment] = []
        skipped = 0
        for doc in documents:
            row = _to_row(doc)
            if row is None:
                skipped += 1
                continue
            rows.append(row)

        await self.delete_by_doc_id(doc_id, commit=False, keep_count=False)

        if rows:
            self.session.add_all(rows)
        if commit:
            await self.session.commit()

        if skipped:
            logger.warning(
                f"[分段表] doc_id={doc_id} 有 {skipped} 个块缺少 chunk_id/doc_id，未写入"
            )
        logger.info(f"[分段表] doc_id={doc_id} 写入 {len(rows)} 行（父块 "
                    f"{sum(1 for r in rows if r.is_parent)}）")
        return len(rows)

    # ------------------------------------------------------------------
    # 回填
    # ------------------------------------------------------------------

    async def load_parents(
        self,
        parent_chunk_ids: List[str],
        username: Optional[str] = None,
        budget_chars: Optional[int] = None,
    ) -> Dict[str, Tuple[str, dict]]:
        """按父块 chunk_id 批量取回父块正文。

        :param parent_chunk_ids: 子块 metadata 里的 `parent_id`（形如 `doc::p3`）
        :param username: 当前用户；提供时做**权限二次校验**
                         （缺省不校验，与向量检索路径「未登录不过滤」保持一致）
        :param budget_chars: 可选的正文字数上限，超出部分不再取（减少传输）
        :return: `{parent_chunk_id: (content, metadata)}`；查不到的不出现在结果里
        """
        if not parent_chunk_ids:
            return {}

        row_ids = [point_id_of(pid) for pid in parent_chunk_ids]
        stmt = select(DocumentSegment).where(
            DocumentSegment.id.in_(row_ids),
            DocumentSegment.is_parent.is_(True),
            DocumentSegment.enabled.is_(True),
        )
        if username:
            # 二次校验：子块通过权限不代表父块一定同权限
            # （文档权限被改过、或跨用户共享过时，两者的 auth_option 可能不一致）
            stmt = stmt.where(
                or_(
                    DocumentSegment.auth_option == "public",
                    and_(
                        DocumentSegment.auth_option == "private",
                        DocumentSegment.create_username == username,
                    ),
                )
            )

        result = await self.session.execute(stmt)
        rows = result.scalars().all()

        parent_map: Dict[str, Tuple[str, dict]] = {}
        used = 0
        for row in rows:
            if budget_chars and used + row.char_count > budget_chars:
                continue
            parent_map[row.chunk_id] = (row.content, row.to_meta())
            used += row.char_count

        logger.info(
            f"[分段表] 回填查询: 请求 {len(parent_chunk_ids)} 个父块，命中 {len(parent_map)} 个"
        )
        return parent_map

    # ------------------------------------------------------------------
    # 删除 / 统计
    # ------------------------------------------------------------------

    async def delete_by_doc_id(
        self,
        doc_id: str,
        commit: bool = True,
        keep_count: bool = True,
    ) -> int:
        """删除某文档的全部分段（父块与子块）。"""
        result = await self.session.execute(
            delete(DocumentSegment).where(DocumentSegment.doc_id == doc_id)
        )
        if commit:
            await self.session.commit()
        count = int(result.rowcount or 0)
        if keep_count and count:
            logger.info(f"[分段表] doc_id={doc_id} 删除 {count} 行")
        return count

    async def counts(self, doc_id: str) -> Tuple[int, int]:
        """返回 (父块数, 子块数)，用于入库后的自检与诊断。"""
        result = await self.session.execute(
            select(DocumentSegment.is_parent, func.count())
            .where(DocumentSegment.doc_id == doc_id)
            .group_by(DocumentSegment.is_parent)
        )
        parents = children = 0
        for is_parent, count in result.all():
            if is_parent:
                parents = int(count)
            else:
                children = int(count)
        return parents, children

    # ------------------------------------------------------------------
    # 按文档列出全部分段
    # ------------------------------------------------------------------

    async def list_document(
        self,
        doc_id: str,
        username: Optional[str] = None,
        include_parents: bool = True,
        include_disabled: bool = False,
    ) -> List[Dict[str, Any]]:
        """列出某文档的**全部分段**（父块 + 子块），按顺序返回。

        这是「按文档 id 查出所有 chunk」在**关系库**侧的完整实现。
        与向量库侧的 `EmbeddingHandler.list_chunks_by_doc_id` 的分工：

        - 本方法：父块 + 子块全都有（含 §35 之后只落 MySQL 的父块），
          有 `enabled` 开关、有权限列、有 `segment_index` 顺序 —— 是**事实源**；
        - 向量库侧：只有子块（新数据），是**可重建的检索索引**。

        要「这篇文档到底切成了什么」，用本方法；要「这些块里哪些能被检索到」，
        用向量库侧。

        :param doc_id: 文档标识
        :param username: 提供时做权限过滤（public 或本人 private）
        :param include_parents: 是否包含父块
        :param include_disabled: 是否包含 `enabled=False` 的行
        :return: 分段 dict 列表（含 chunk_id / content / is_parent / order 等）
        """
        if not doc_id:
            return []

        stmt = select(DocumentSegment).where(DocumentSegment.doc_id == doc_id)
        if not include_parents:
            stmt = stmt.where(DocumentSegment.is_parent.is_(False))
        if not include_disabled:
            stmt = stmt.where(DocumentSegment.enabled.is_(True))
        if username:
            stmt = stmt.where(
                or_(
                    DocumentSegment.auth_option == "public",
                    and_(
                        DocumentSegment.auth_option == "private",
                        DocumentSegment.create_username == username,
                    ),
                )
            )

        result = await self.session.execute(stmt)
        rows = result.scalars().all()

        # 排序口径：父块在前、块内按 segment_index；子块挂到父块下。
        # 不能只按 segment_index 排 —— 父块与子块的 index 来自不同来源，
        # 直接混排会得到「父0 子0 父1 子1」这种交错顺序。
        def _sort_key(row: DocumentSegment) -> tuple:
            if row.is_parent:
                return (0, row.segment_index, 0)
            return (1, row.segment_index, row.id)

        items: List[Dict[str, Any]] = []
        for row in sorted(rows, key=_sort_key):
            items.append(
                {
                    "id": row.id,
                    "chunk_id": row.chunk_id,
                    "doc_id": row.doc_id,
                    "file_id": row.file_id,
                    "is_parent": row.is_parent,
                    "segment_index": row.segment_index,
                    "content": row.content,
                    "char_count": row.char_count,
                    "original_name": row.original_name,
                    "auth_option": row.auth_option,
                    "create_username": row.create_username,
                    "metadata": row.to_meta(),
                }
            )

        logger.info(
            f"[分段表] list_document: doc_id={doc_id} 返回 {len(items)} 行"
            f"（父 {sum(1 for i in items if i['is_parent'])}）"
        )
        return items
