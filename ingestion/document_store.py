"""
知识库文档存取层（§37）

`knowledge_document` 是「一篇文档一行」的实体，前端文档列表（含搜索/排序/筛选/
状态切换/删除/召回统计）都走这里。

三条设计原则，与 `ingestion/segment_store.py` 一致：

1. **一行 = 一篇文档**：按 `doc_id` 唯一，重灌是 upsert（`status` / `recall_count`
   这类业务状态不能被重灌覆盖 —— 用户禁用了就是禁用，重新向量化不该悄悄启用）。
2. **删除是级联的**：向量库 → 分段表 → 文档行，顺序不能反（见 `delete_document`）。
3. **统计与状态分离**：`recall_count` 是统计量，任何失败都必须吞掉；
   `status` / `vector_status` 是业务状态，变了要能被前端看见。
"""

import logging
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from sqlalchemy import and_, delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from models.document_model import (
    STATUS_ACTIVE,
    STATUS_ARCHIVED,
    STATUS_DISABLED,
    VECTOR_FAILED,
    VECTOR_SUCCESS,
    VALID_STATUSES,
    KnowledgeDocument,
)
from models.segment_model import DocumentSegment

logger = logging.getLogger(__name__)


class DocumentStore:
    """`knowledge_document` 的读写封装（每个请求复用同一个 AsyncSession）。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    async def upsert_document(
        self,
        doc_id: str,
        *,
        original_name: str = "",
        file_type: Optional[str] = None,
        segment_mode: str = "general",
        char_count: int = 0,
        chunk_count: int = 0,
        parent_count: int = 0,
        auth_option: str = "public",
        create_username: Optional[str] = None,
        file_id: Optional[str] = None,
        belong_domain: Optional[list] = None,
        doc_metadata: Optional[dict] = None,
        cos_key: Optional[str] = None,
        cos_url: Optional[str] = None,
        size: int = 0,
        summary: Optional[str] = None,
        vector_status: str = VECTOR_SUCCESS,
        vector_error: Optional[str] = None,
        commit: bool = True,
    ) -> KnowledgeDocument:
        """写入/更新一篇已向量化文档。

        **不覆盖业务状态**：已存在的行只更新「描述事实」的字段
        （字符数、块数、文件名、COS 信息、向量化状态），
        `status` 与 `recall_count` 保持原值。

        为什么：重新处理同一份文件是常规操作（换了切分参数、修了正文）。
        如果 upsert 顺手把 `status` 重置成 `active`，用户之前显式禁用的文档
        会在一次「重新上传」后悄悄复活并参与检索 —— 属于静默的权限/行为变化。
        召回次数是历史累计，重置没有意义。

        :param doc_id: 文档标识（与 `document_segment.doc_id` 同口径）
        :return: 落库后的行
        """
        if not doc_id:
            raise ValueError("doc_id 不能为空")

        existing = await self._get_row(doc_id)
        now = datetime.utcnow()

        if existing is None:
            row = KnowledgeDocument(
                doc_id=doc_id,
                file_id=file_id,
                original_name=original_name or "",
                file_type=file_type,
                segment_mode=segment_mode or "general",
                char_count=int(char_count or 0),
                chunk_count=int(chunk_count or 0),
                parent_count=int(parent_count or 0),
                status=STATUS_ACTIVE,
                vector_status=vector_status,
                vector_error=vector_error,
                summary=summary,
                auth_option=auth_option or "public",
                create_username=create_username,
                belong_domain=belong_domain or [],
                doc_metadata=doc_metadata or {},
                cos_key=cos_key,
                cos_url=cos_url,
                size=int(size or 0),
                recall_count=0,
                vectorized_at=now if vector_status == VECTOR_SUCCESS else None,
            )
            self.session.add(row)
            logger.info(
                f"[文档表] 新建: doc_id={doc_id}, name={original_name}, "
                f"mode={segment_mode}, chunks={chunk_count}"
            )
        else:
            row = existing
            # 只更新「事实」，不动 status / recall_count（见 docstring）
            row.file_id = file_id or row.file_id
            row.original_name = original_name or row.original_name
            row.file_type = file_type or row.file_type
            row.segment_mode = segment_mode or row.segment_mode
            row.char_count = int(char_count or 0)
            row.chunk_count = int(chunk_count or 0)
            row.parent_count = int(parent_count or 0)
            row.vector_status = vector_status
            row.vector_error = vector_error
            row.auth_option = auth_option or row.auth_option
            row.create_username = create_username or row.create_username
            if belong_domain is not None:
                row.belong_domain = belong_domain
            if doc_metadata is not None:
                row.doc_metadata = doc_metadata
            row.cos_key = cos_key or row.cos_key
            row.cos_url = cos_url or row.cos_url
            row.size = int(size or 0) or row.size
            if summary is not None:
                row.summary = summary
            if vector_status == VECTOR_SUCCESS:
                row.vectorized_at = now
            logger.info(
                f"[文档表] 更新: doc_id={doc_id}, name={row.original_name}, "
                f"chunks={chunk_count}, status 保持 {row.status}"
            )

        if commit:
            await self.session.commit()
            await self.session.refresh(row)
        return row

    async def refresh_stats(
        self,
        doc_id: str,
        *,
        char_count: int,
        chunk_count: int,
        parent_count: int,
    ) -> None:
        """分块被改/删之后，同步文档级统计（§38）。

        为什么必须同步：列表页的「字符数」和详情页的「段落数量」都来自
        `knowledge_document`。分块增删后不刷新的话，两个页面会互相矛盾 ——
        用户删了一半分块，列表还显示原来的字符数，会以为是删除没生效。
        """
        if not doc_id:
            return
        try:
            await self.session.execute(
                update(KnowledgeDocument)
                .where(KnowledgeDocument.doc_id == doc_id)
                .values(
                    char_count=int(char_count or 0),
                    chunk_count=int(chunk_count or 0),
                    parent_count=int(parent_count or 0),
                    updated_at=datetime.utcnow(),
                )
            )
            await self.session.commit()
        except Exception as e:
            logger.warning(f"[文档表] 刷新文档统计失败（忽略）: {e}")
            try:
                await self.session.rollback()
            except Exception:
                pass

    async def mark_vector_failed(self, doc_id: str, error: str) -> None:
        """把文档标记为向量化失败（best-effort，不抛异常）。

        失败时**不删除**已有记录：用户至少要能在列表里看到「这篇坏了」，
        而不是凭空消失（消失会让人以为是列表分页出了问题）。
        """
        if not doc_id:
            return
        try:
            await self.session.execute(
                update(KnowledgeDocument)
                .where(KnowledgeDocument.doc_id == doc_id)
                .values(
                    vector_status=VECTOR_FAILED,
                    vector_error=(error or "")[:2000],
                    updated_at=datetime.utcnow(),
                )
            )
            await self.session.commit()
        except Exception as e:
            logger.warning(f"[文档表] 标记向量化失败时出错（忽略）: {e}")
            try:
                await self.session.rollback()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # 读取
    # ------------------------------------------------------------------

    async def _get_row(self, doc_id: str) -> Optional[KnowledgeDocument]:
        result = await self.session.execute(
            select(KnowledgeDocument).where(KnowledgeDocument.doc_id == doc_id)
        )
        return result.scalar_one_or_none()

    @staticmethod
    def _permission_clause(username: Optional[str]):
        """权限条件：public 或本人 private。

        与检索链路（`rag_conversation_service`）和分段表（`load_parents`）
        完全一致 —— 三处口径不同会让同一份文档在「列表里看不见、检索却命中」
        或反过来，用户无法理解。
        """
        if not username:
            return None
        return or_(
            KnowledgeDocument.auth_option == "public",
            and_(
                KnowledgeDocument.auth_option == "private",
                KnowledgeDocument.create_username == username,
            ),
        )

    def _filtered_query(
        self,
        *,
        keyword: Optional[str] = None,
        status: Optional[str] = None,
        username: Optional[str] = None,
        vector_status: Optional[str] = None,
    ):
        """构造带筛选条件的 select（列表与计数共用，避免两处条件分叉）。"""
        stmt = select(KnowledgeDocument)

        if keyword:
            # 转义 LIKE 通配符：用户搜 "100%" 时不该变成"前缀匹配任意"
            escaped = (
                keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            )
            stmt = stmt.where(
                KnowledgeDocument.original_name.like(f"%{escaped}%", escape="\\")
            )
        if status and status in VALID_STATUSES:
            stmt = stmt.where(KnowledgeDocument.status == status)
        if vector_status:
            stmt = stmt.where(KnowledgeDocument.vector_status == vector_status)
        perm = self._permission_clause(username)
        if perm is not None:
            stmt = stmt.where(perm)
        return stmt

    async def list_documents(
        self,
        *,
        page: int = 1,
        page_size: int = 10,
        keyword: Optional[str] = None,
        status: Optional[str] = None,
        sort_by: str = "upload_time",
        order: str = "desc",
        username: Optional[str] = None,
        vector_status: Optional[str] = None,
    ) -> Tuple[List[KnowledgeDocument], int]:
        """分页列出文档。

        :param sort_by: upload_time / name / recall_count
        :param order: asc / desc
        :return: (当页行, 符合条件的总数)
        """
        page = max(1, int(page or 1))
        page_size = max(1, min(int(page_size or 10), 200))

        base = self._filtered_query(
            keyword=keyword, status=status, username=username,
            vector_status=vector_status,
        )

        count_stmt = select(func.count()).select_from(base.subquery())
        total = int((await self.session.execute(count_stmt)).scalar() or 0)

        sort_column = {
            "name": KnowledgeDocument.original_name,
            "recall_count": KnowledgeDocument.recall_count,
            "upload_time": KnowledgeDocument.created_at,
        }.get(sort_by, KnowledgeDocument.created_at)

        ordering = sort_column.asc() if order == "asc" else sort_column.desc()
        # 次级排序固定用 created_at + id：主排序键相同时（例如召回次数都是 0）
        # 没有稳定的次级键会导致翻页时同一条记录在相邻两页重复出现
        secondary = (
            KnowledgeDocument.created_at.desc()
            if sort_by != "upload_time"
            else KnowledgeDocument.id.desc()
        )

        stmt = (
            base
            .order_by(ordering, secondary)
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        rows = list((await self.session.execute(stmt)).scalars().all())
        return rows, total

    async def counts(
        self,
        *,
        keyword: Optional[str] = None,
        username: Optional[str] = None,
    ) -> Dict[str, int]:
        """各状态计数（前端筛选标签）。

        ⚠️ 计数**忽略状态筛选**但沿用关键词与权限 —— 否则「已启用 3」在下拉筛选后
        会变成「已启用 0」，用户以为是数据丢了。
        """
        base = self._filtered_query(keyword=keyword, username=username)
        # 从子查询按 status 分组。不能直接对 base 加 group_by ——
        # base 是 `select(KnowledgeDocument)`，分组维度不在选择列里会报错。
        sub = base.subquery()
        stmt = select(sub.c.status, func.count()).group_by(sub.c.status)

        result = await self.session.execute(stmt)
        counts = {"all": 0, STATUS_ACTIVE: 0, STATUS_DISABLED: 0, STATUS_ARCHIVED: 0}
        for status_value, count in result.all():
            counts[str(status_value)] = int(count)
            counts["all"] += int(count)
        return counts

    async def get_document(
        self, doc_id: str, username: Optional[str] = None
    ) -> Optional[KnowledgeDocument]:
        """按 doc_id 取一行（含权限校验）。"""
        stmt = select(KnowledgeDocument).where(KnowledgeDocument.doc_id == doc_id)
        perm = self._permission_clause(username)
        if perm is not None:
            stmt = stmt.where(perm)
        return (await self.session.execute(stmt)).scalar_one_or_none()

    async def list_chunks(
        self, doc_id: str, *, limit: int = 500
    ) -> List[DocumentSegment]:
        """取该文档的分块（父块在前、父块内按 segment_index）。

        直接读 `document_segment`：它是分块的事实源，
        向量库只有子块（§35），拿不到父块。
        """
        stmt = (
            select(DocumentSegment)
            .where(
                DocumentSegment.doc_id == doc_id,
                DocumentSegment.enabled.is_(True),
            )
            .order_by(
                DocumentSegment.is_parent.desc(),
                DocumentSegment.segment_index.asc(),
            )
            .limit(limit)
        )
        return list((await self.session.execute(stmt)).scalars().all())

    # ------------------------------------------------------------------
    # 状态变更
    # ------------------------------------------------------------------

    async def update_status(
        self, doc_ids: Sequence[str], status: str
    ) -> int:
        """批量变更业务状态，返回实际更新行数。

        已归档的文档允许直接改回 active（用户误点归档要能恢复）。
        """
        if status not in VALID_STATUSES:
            raise ValueError(f"非法状态: {status}")
        ids = [d for d in doc_ids if d]
        if not ids:
            return 0

        result = await self.session.execute(
            update(KnowledgeDocument)
            .where(KnowledgeDocument.doc_id.in_(ids))
            .values(status=status, updated_at=datetime.utcnow())
        )
        await self.session.commit()
        count = int(result.rowcount or 0)
        logger.info(f"[文档表] 状态变更 -> {status}: 期望 {len(ids)} 行，实际 {count} 行")
        return count

    # ------------------------------------------------------------------
    # 删除
    # ------------------------------------------------------------------

    async def delete_rows(self, doc_ids: Sequence[str]) -> int:
        """只删文档行 + 分段行，**不碰向量库**。

        向量库的清理由调用方（`api/routes/knowledge.py`）先做 —— 顺序见
        `delete_document` 的说明。
        """
        ids = [d for d in doc_ids if d]
        if not ids:
            return 0

        await self.session.execute(
            delete(DocumentSegment).where(DocumentSegment.doc_id.in_(ids))
        )
        result = await self.session.execute(
            delete(KnowledgeDocument).where(KnowledgeDocument.doc_id.in_(ids))
        )
        await self.session.commit()
        return int(result.rowcount or 0)

    # ------------------------------------------------------------------
    # 召回统计
    # ------------------------------------------------------------------

    async def bump_recall_counts(self, doc_ids: Iterable[str]) -> None:
        """给命中的文档累加召回次数（best-effort）。

        为什么是「累加」而不是「写入本次命中次数」：召回次数是**累计指标**，
        用来回答「这篇文档到底有没有被用上」，覆盖写会让它永远等于最近一次的
        命中数，等于没有统计价值。

        ⚠️ 本方法**绝不抛异常**：它是统计，挂在问答主链路上。
        统计失败最多让页面上的数字不动，不能让用户的问题报错。
        """
        ids = sorted({d for d in doc_ids if d})
        if not ids:
            return
        try:
            await self.session.execute(
                update(KnowledgeDocument)
                .where(KnowledgeDocument.doc_id.in_(ids))
                .values(recall_count=KnowledgeDocument.recall_count + 1)
            )
            await self.session.commit()
        except Exception as e:
            logger.warning(f"[文档表] 召回次数累加失败（忽略）: {e}")
            try:
                await self.session.rollback()
            except Exception:
                pass


# ----------------------------------------------------------------------
# 独立函数：检索侧需要一批「已禁用/已归档」的 doc_id 做后过滤
# ----------------------------------------------------------------------

async def load_inactive_doc_ids(session: AsyncSession) -> set:
    """返回所有**不参与检索**的 doc_id（disabled + archived）。

    为什么需要它：向量库里的点没有任何「文档状态」字段，
    `status=disabled` 只改了 MySQL —— 不后过滤的话，
    用户点了「禁用」，这篇文档仍然会被检索命中并出现在答案里。
    禁用必须是**真的不参与检索**，否则这个按钮就是装饰品。
    """
    try:
        result = await session.execute(
            select(KnowledgeDocument.doc_id).where(
                KnowledgeDocument.status.in_([STATUS_DISABLED, STATUS_ARCHIVED])
            )
        )
        return {str(row) for row in result.scalars().all()}
    except Exception as e:
        # 读不出来就当作「没有禁用文档」：检索多召回几篇
        # 比整条问答链路失败要好得多。
        logger.warning(f"[文档表] 读取禁用文档列表失败（按空处理）: {e}")
        return set()


# ----------------------------------------------------------------------
# 检索链路专用：进程内缓存 + 独立会话
# ----------------------------------------------------------------------
# 为什么需要缓存：检索是每个问题都要走的路径，禁用的文档列表却很少变。
# 每次问答都查一次 MySQL 等于给主链路加一次 DB 往返，收益（几乎不变的集合）
# 远小于成本。
#
# 为什么 TTL 取 30 秒而不是"改了就立即失效"：
# 多 worker 部署下，进程内失效通知只能覆盖当前进程 —— 依赖它会让行为
# 取决于请求落到哪个 worker，反而更难预期。30 秒的延迟对"点禁用"这种
# 低频人工操作完全可接受，而且**所有 worker 行为一致**。

_INACTIVE_CACHE: dict = {"value": set(), "expires_at": 0.0}
INACTIVE_CACHE_TTL_SECONDS = 30.0


def reset_inactive_cache() -> None:
    """清空禁用文档缓存（测试与「改了状态想立刻生效」的场景用）。"""
    _INACTIVE_CACHE["value"] = set()
    _INACTIVE_CACHE["expires_at"] = 0.0


async def load_inactive_doc_ids_cached() -> set:
    """带 TTL 缓存的 `load_inactive_doc_ids`（独立会话，不污染调用方事务）。"""
    import time

    now = time.time()
    if now < _INACTIVE_CACHE["expires_at"]:
        return set(_INACTIVE_CACHE["value"])

    try:
        from core.database import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            value = await load_inactive_doc_ids(session)
    except Exception as e:
        logger.warning(f"[文档表] 读取禁用文档列表失败（沿用旧缓存）: {e}")
        return set(_INACTIVE_CACHE["value"])

    _INACTIVE_CACHE["value"] = value
    _INACTIVE_CACHE["expires_at"] = now + INACTIVE_CACHE_TTL_SECONDS
    return set(value)


async def bump_recall_counts_isolated(doc_ids: Iterable[str]) -> None:
    """独立会话累加召回次数（best-effort，绝不抛异常）。

    为什么用**独立会话**而不是复用调用方的 `db`：
    检索发生在问答主链路中间，此时调用方的会话里可能还有未提交的写入
    （例如消息落库前的准备工作）。在别人的事务里 commit 会把不该提交的
    中间状态一起提交掉 —— 统计不该有这种副作用。
    """
    ids = sorted({d for d in doc_ids if d})
    if not ids:
        return
    try:
        from core.database import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            await DocumentStore(session).bump_recall_counts(ids)
    except Exception as e:
        logger.warning(f"[文档表] 召回次数累加失败（忽略）: {e}")

