"""分块管理存取层（§38）

管理台「文档详情 / 分块管理」页（`KnowledgeChunksPage`）的数据层：
列出、编辑、删除、启用/禁用、gold 标注。

## 数据源分工（与 §35/§37 一致）

- **MySQL `document_segment` 是事实源**：分块正文、层级、状态、gold 标记都在这里。
- **Qdrant 是检索索引**：只有子块有点位（§35 之后父块不向量化）。
  所以「改正文」对子块要重新 embedding，对父块只改 MySQL；
  「启用/禁用」「gold」只改 payload，不重算向量。

## 三条不能破的规则

1. **点 ID 永远是 `point_id_of(chunk_id)`**：改正文只能 upsert 同一个 id，
   换 id 会让同一段内容被召回两次，且按 chunk_id 的删除全部失配。
2. **父块不进向量库**：编辑父块正文时若向量库里没有它的点，
   只改 MySQL，**绝不新建点** —— 否则父块开始参与召回，父子检索语义当场混乱。
3. **任何向量库写失败都不许让两边分叉**：先写向量、成功后再写 MySQL；
   向量写失败就直接抛错（MySQL 一行不动，用户重试即可）。
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import and_, delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from models.segment_model import DocumentSegment

logger = logging.getLogger(__name__)

# 列表的状态筛选
STATUS_ALL = "all"
STATUS_ENABLED = "enabled"
STATUS_DISABLED = "disabled"
VALID_CHUNK_STATUSES = (STATUS_ALL, STATUS_ENABLED, STATUS_DISABLED)

# 单页子块上限：父子模式下取一页父块后要把它们的子块一并带出来，
# 极端配置（一个父块几百个子块）不能把响应撑爆。
MAX_CHILDREN_PER_PAGE = 500


def _escape_like(value: str) -> str:
    """转义 LIKE 通配符：用户搜 `100%` 不该变成"前缀匹配任意"。"""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _row_to_item(row: DocumentSegment, include_content: bool = True) -> Dict[str, Any]:
    """把分段行转成前端分块项（字段名与页面一一对应）。

    ⚠️ `parent_id` 这里是**父块行 UUID**（列值），不是父块的 `chunk_id`。
    前端不需要自己拼父子关系 —— 父子模式下 `list_chunks` 已经把子块
    直接挂在父块条目的 `children` 里，页面上是嵌套渲染的。
    """
    return {
        "id": row.id,
        "chunk_id": row.chunk_id,
        "doc_id": row.doc_id,
        "parent_id": row.parent_id,
        "is_parent": row.is_parent,
        "segment_index": row.segment_index,
        "content": row.content if include_content else row.content[:200],
        "char_count": row.char_count,
        "enabled": row.enabled,
        "is_gold": bool(row.is_gold),
        "is_edited": bool(row.is_edited),
        "recall_count": int(row.chunk_recall_count or 0),
        "updated_at": row.updated_at,
    }


class ChunkStore:
    """`document_segment` 的管理侧读写封装。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    # ------------------------------------------------------------------
    # 列表
    # ------------------------------------------------------------------

    async def document_mode(self, doc_id: str) -> str:
        """返回 `parent_child` / `general`。

        分段表里**没有 segment_mode 列**（`_LIFTED_KEYS` 把它从 JSON 剔除了却没落列），
        只能按「有没有父块」反推。这也是回填脚本用的同一判据，两处必须一致。
        """
        result = await self.session.execute(
            select(func.count())
            .select_from(DocumentSegment)
            .where(DocumentSegment.doc_id == doc_id, DocumentSegment.is_parent.is_(True))
        )
        return "parent_child" if int(result.scalar() or 0) > 0 else "general"

    async def list_chunks(
        self,
        doc_id: str,
        *,
        page: int = 1,
        page_size: int = 10,
        keyword: Optional[str] = None,
        status: str = STATUS_ALL,
        gold_only: bool = False,
        include_children: bool = True,
    ) -> Tuple[List[Dict[str, Any]], int, str]:
        """分页列出分块。

        ## 父子模式的分页单位是「父块」，不是「块」

        这是本方法最关键的设计。父子模式下如果按扁平分块分页，
        第 1 页可能只有父块、第 2 页只剩零散子块，用户看到的是
        「一堆没有上下文的碎片」。所以：

        - 父子模式：先对**父块**分页，再把这一页父块的子块全部带出来；
        - 通用模式：直接对分块分页。

        ## 关键词在两个层级都生效

        搜索命中的是子块时，它的父块也必须出现（否则命中内容无处安放）。
        实现上把「父块自身匹配」与「存在匹配的子块」取并集。

        :return: (当页条目, 单元总数, 分段模式)
        """
        page = max(1, int(page or 1))
        page_size = max(1, min(int(page_size or 10), 100))
        mode = await self.document_mode(doc_id)

        if mode != "parent_child":
            return await self._list_flat(
                doc_id, page, page_size, keyword, status, gold_only
            )
        return await self._list_parent_child(
            doc_id, page, page_size, keyword, status, gold_only, include_children
        )

    def _common_filters(
        self, keyword: Optional[str], status: str, gold_only: bool
    ) -> list:
        conds = []
        if status == STATUS_ENABLED:
            conds.append(DocumentSegment.enabled.is_(True))
        elif status == STATUS_DISABLED:
            conds.append(DocumentSegment.enabled.is_(False))
        if gold_only:
            conds.append(DocumentSegment.is_gold.is_(True))
        if keyword:
            conds.append(
                DocumentSegment.content.like(
                    f"%{_escape_like(keyword)}%", escape="\\"
                )
            )
        return conds

    async def _list_flat(
        self,
        doc_id: str,
        page: int,
        page_size: int,
        keyword: Optional[str],
        status: str,
        gold_only: bool,
    ) -> Tuple[List[Dict[str, Any]], int, str]:
        conds = [DocumentSegment.doc_id == doc_id, *self._common_filters(keyword, status, gold_only)]

        total = int(
            (
                await self.session.execute(
                    select(func.count()).select_from(DocumentSegment).where(*conds)
                )
            ).scalar()
            or 0
        )

        rows = (
            await self.session.execute(
                select(DocumentSegment)
                .where(*conds)
                .order_by(
                    DocumentSegment.segment_index.asc(),
                    DocumentSegment.chunk_id.asc(),
                )
                .offset((page - 1) * page_size)
                .limit(page_size)
            )
        ).scalars().all()

        return [_row_to_item(r) for r in rows], total, "general"

    async def _list_parent_child(
        self,
        doc_id: str,
        page: int,
        page_size: int,
        keyword: Optional[str],
        status: str,
        gold_only: bool,
        include_children: bool,
    ) -> Tuple[List[Dict[str, Any]], int, str]:
        """父子模式：按父块分页，子块嵌在父块下。

        ## 筛选必须同时看两个层级

        用户点「已禁用」，想看到的是**被禁用的块** —— 而在父子模式下，
        被禁用的往往是个子块，父块自身仍是启用的。
        如果只拿筛选条件去匹配父块，结果是「筛已禁用 → 列表空空」，
        用户会以为数据丢了。

        所以父块的准入条件是**并集**：
        「父块自身命中」 或 「它的某个子块命中」。
        这正是关键词搜索需要的逻辑，状态与 gold 筛选同理，统一复用。
        """
        any_filter = bool(keyword) or status != STATUS_ALL or gold_only

        parent_base = [
            DocumentSegment.doc_id == doc_id,
            DocumentSegment.is_parent.is_(True),
        ]
        parent_self = parent_base + self._common_filters(keyword, status, gold_only)

        # 子块命中 → 父块也要出现
        child_conds = [
            DocumentSegment.doc_id == doc_id,
            DocumentSegment.is_parent.is_(False),
            *self._common_filters(keyword, status, gold_only),
        ]
        child_hit_parents = (
            select(DocumentSegment.parent_id).where(*child_conds).scalar_subquery()
        )
        parent_via_child = parent_base + [DocumentSegment.id.in_(child_hit_parents)]

        base_where = [or_(and_(*parent_self), and_(*parent_via_child))]

        total = int(
            (
                await self.session.execute(
                    select(func.count()).select_from(DocumentSegment).where(*base_where)
                )
            ).scalar()
            or 0
        )

        parents = (
            await self.session.execute(
                select(DocumentSegment)
                .where(*base_where)
                .order_by(
                    DocumentSegment.segment_index.asc(),
                    DocumentSegment.chunk_id.asc(),
                )
                .offset((page - 1) * page_size)
                .limit(page_size)
            )
        ).scalars().all()

        items = [_row_to_item(p) for p in parents]
        if not include_children or not parents:
            return items, total, "parent_child"

        parent_row_ids = [p.id for p in parents]
        # 子块的 parent_id 指向父块**行 UUID**
        child_query = [
            DocumentSegment.doc_id == doc_id,
            DocumentSegment.is_parent.is_(False),
            DocumentSegment.parent_id.in_(parent_row_ids),
        ]
        # 有筛选时，子块也按同样条件过一遍：
        # 「筛已禁用」却把启用的子块一起列出来，等于筛选没生效。
        if any_filter:
            child_query += self._common_filters(keyword, status, gold_only)

        children = (
            await self.session.execute(
                select(DocumentSegment)
                .where(*child_query)
                .order_by(DocumentSegment.segment_index.asc())
                .limit(MAX_CHILDREN_PER_PAGE)
            )
        ).scalars().all()

        by_parent: Dict[str, List[Dict[str, Any]]] = {}
        for child in children:
            by_parent.setdefault(str(child.parent_id), []).append(_row_to_item(child))

        for item in items:
            item["children"] = by_parent.get(str(item["id"]), [])

        return items, total, "parent_child"

    # ------------------------------------------------------------------
    # 单块读取 / 统计
    # ------------------------------------------------------------------

    async def get_chunk(self, chunk_id: str) -> Optional[DocumentSegment]:
        result = await self.session.execute(
            select(DocumentSegment).where(DocumentSegment.chunk_id == chunk_id)
        )
        return result.scalar_one_or_none()

    async def stats(self, doc_id: str) -> Dict[str, Any]:
        """文档的技术参数面板（右栏）。"""
        rows = (
            await self.session.execute(
                select(
                    func.count(),
                    func.sum(DocumentSegment.char_count),
                    func.max(DocumentSegment.char_count),
                    func.sum(DocumentSegment.chunk_recall_count),
                ).where(DocumentSegment.doc_id == doc_id)
            )
        ).first()

        total = int(rows[0] or 0)
        char_sum = int(rows[1] or 0)
        max_chars = int(rows[2] or 0)
        recall_sum = int(rows[3] or 0)

        parents = int(
            (
                await self.session.execute(
                    select(func.count())
                    .select_from(DocumentSegment)
                    .where(
                        DocumentSegment.doc_id == doc_id,
                        DocumentSegment.is_parent.is_(True),
                    )
                )
            ).scalar()
            or 0
        )
        children = total - parents
        gold = int(
            (
                await self.session.execute(
                    select(func.count())
                    .select_from(DocumentSegment)
                    .where(
                        DocumentSegment.doc_id == doc_id,
                        DocumentSegment.is_gold.is_(True),
                    )
                )
            ).scalar()
            or 0
        )
        disabled = int(
            (
                await self.session.execute(
                    select(func.count())
                    .select_from(DocumentSegment)
                    .where(
                        DocumentSegment.doc_id == doc_id,
                        DocumentSegment.enabled.is_(False),
                    )
                )
            ).scalar()
            or 0
        )

        # 平均长度按**检索单元**算：父子模式下把父块也算进来会让平均值虚高，
        # 因为父块本身不是检索单元。
        unit_count = children if children else total
        avg_len = int(char_sum / total) if total else 0

        return {
            "chunk_total": total,
            "parent_count": parents,
            "child_count": children,
            "segment_mode": "parent_child" if parents else "general",
            "char_total": char_sum,
            "max_chunk_chars": max_chars,
            "avg_chunk_chars": avg_len,
            "gold_count": gold,
            "disabled_count": disabled,
            "chunk_recall_total": recall_sum,
            "unit_count": unit_count,
        }

    # ------------------------------------------------------------------
    # 正文编辑
    # ------------------------------------------------------------------

    async def update_content(
        self, chunk_id: str, content: str, metadata: dict
    ) -> DocumentSegment:
        """更新分块正文（向量库写成功后才允许调用）。

        ⚠️ 调用顺序由上层保证：**先写向量库，再改 MySQL**。
        反过来的话，向量写失败会留下「MySQL 是新文本、检索命中旧文本」的分叉，
        症状是"改了没用"，而且没有任何报错。

        父块改正文**不会重建子块**：子块是从父块切出来的，语义上应该重切，
        但自动重切会改变 chunk_id 体系（子块 id 会重排），
        进而影响引用溯源和已有标注（gold）。所以这里只改父块正文并打 `is_edited`，
        由使用者决定是否重新上传。
        """
        row = await self.get_chunk(chunk_id)
        if row is None:
            raise ValueError(f"分块不存在: {chunk_id}")

        row.content = content
        row.char_count = len(content)
        row.is_edited = True
        row.updated_at = datetime.utcnow()
        if metadata:
            # 只合并调用方明确要更新的键，其余保持原样
            row.segment_metadata = {**(row.segment_metadata or {}), **metadata}
        await self.session.commit()
        await self.session.refresh(row)
        logger.info(f"[§38] 分块正文已更新: {chunk_id}（{row.char_count} 字）")
        return row

    # ------------------------------------------------------------------
    # 状态与标注
    # ------------------------------------------------------------------

    async def set_enabled(self, chunk_ids: Sequence[str], enabled: bool) -> int:
        ids = [c for c in chunk_ids if c]
        if not ids:
            return 0
        result = await self.session.execute(
            update(DocumentSegment)
            .where(DocumentSegment.chunk_id.in_(ids))
            .values(enabled=enabled, updated_at=datetime.utcnow())
        )
        await self.session.commit()
        count = int(result.rowcount or 0)
        logger.info(f"[§38] 分块启用状态 -> {enabled}: {count}/{len(ids)} 行")
        return count

    async def set_gold(self, chunk_ids: Sequence[str], is_gold: bool) -> int:
        ids = [c for c in chunk_ids if c]
        if not ids:
            return 0
        result = await self.session.execute(
            update(DocumentSegment)
            .where(DocumentSegment.chunk_id.in_(ids))
            .values(is_gold=is_gold, updated_at=datetime.utcnow())
        )
        await self.session.commit()
        count = int(result.rowcount or 0)
        logger.info(f"[§38] gold 标记 -> {is_gold}: {count}/{len(ids)} 行")
        return count

    async def bump_chunk_recall_counts(self, chunk_ids: Sequence[str]) -> None:
        """块级召回累加（best-effort，绝不抛异常）。"""
        ids = sorted({c for c in chunk_ids if c})
        if not ids:
            return
        try:
            await self.session.execute(
                update(DocumentSegment)
                .where(DocumentSegment.chunk_id.in_(ids))
                .values(chunk_recall_count=DocumentSegment.chunk_recall_count + 1)
            )
            await self.session.commit()
        except Exception as e:
            logger.warning(f"[§38] 块级召回累加失败（忽略）: {e}")
            try:
                await self.session.rollback()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 删除
    # ------------------------------------------------------------------

    async def collect_delete_targets(self, chunk_ids: Sequence[str]) -> List[str]:
        """把要删的 chunk_id 展开成「含级联子块」的完整列表。

        删父块必须连子块一起删：否则子块会变成 `parent_id` 指向不存在行的孤儿 ——
        检索命中后回填父块为空，用户拿到的是没有上下文的碎片，
        而管理台上又看不到它们（列表按父块分页）。
        """
        ids = [c for c in chunk_ids if c]
        if not ids:
            return []

        rows = (
            await self.session.execute(
                select(DocumentSegment).where(DocumentSegment.chunk_id.in_(ids))
            )
        ).scalars().all()

        targets = {r.chunk_id for r in rows}
        parent_row_ids = [r.id for r in rows if r.is_parent]
        if parent_row_ids:
            children = (
                await self.session.execute(
                    select(DocumentSegment.chunk_id).where(
                        DocumentSegment.parent_id.in_(parent_row_ids)
                    )
                )
            ).scalars().all()
            targets.update(str(c) for c in children)

        return sorted(targets)

    async def delete_rows(self, chunk_ids: Sequence[str]) -> int:
        ids = [c for c in chunk_ids if c]
        if not ids:
            return 0
        result = await self.session.execute(
            delete(DocumentSegment).where(DocumentSegment.chunk_id.in_(ids))
        )
        await self.session.commit()
        count = int(result.rowcount or 0)
        logger.info(f"[§38] 已删除 {count} 行分块")
        return count


async def bump_chunk_recall_isolated(chunk_ids: Sequence[str]) -> None:
    """独立会话累加块级召回次数（best-effort，绝不抛异常）。

    与文档级（`document_store.bump_recall_counts_isolated`）分开会话：
    检索在主链路中间，复用调用方会话 commit 会把不该提交的中间状态一起提交。
    """
    ids = sorted({c for c in chunk_ids if c})
    if not ids:
        return
    try:
        from core.database import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            await ChunkStore(session).bump_chunk_recall_counts(ids)
    except Exception as e:
        logger.warning(f"[§38] 块级召回累加失败（忽略）: {e}")
