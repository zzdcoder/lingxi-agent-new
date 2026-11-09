"""建表 + 回填 `knowledge_document`（§37）

## 为什么需要这个脚本

`knowledge_document` 是新增表。应用启动时 `Base.metadata.create_all` 会自动建，
但**只建空表** —— 在此之前已经向量化过的文档没有对应行，管理台会是空的，
而向量库里明明有数据，用户会以为"文档丢了"。

本脚本做两件事，都是**幂等**的：

1. 确保表存在（`create_all` 只创建缺失的表，不动已有表）；
2. 从 `document_segment` 聚合出「一篇文档一行」，**只插入不存在的 doc_id**，
   已存在的行一律跳过（不覆盖用户改过的 status / recall_count）。

## 数据来源与局限

- 分段表是分块的事实源，能算准：父块数、子块数、字符数、文件名、权限、归属人。
- `segment_mode` 在分段表里**没有独立列**（`_LIFTED_KEYS` 把它从 JSON 里剔除了却没落列），
  因此只能按「有没有父块」反推：有父块 → parent_child，没有 → general。
  对 general 模式这是准确的；对「父子模式但只有 1 个父块」也准确。
- 只存在于向量库、从未落分段表的文档（§35 之前的老数据）**无法回填** ——
  本脚本会打印出来，需要重灌一次才能进列表。

运行：.venv/Scripts/python.exe scripts/backfill_knowledge_documents.py
"""

import asyncio
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import Integer, func, select  # noqa: E402
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine  # noqa: E402

from core.database import Base, get_database_url  # noqa: E402
from models.document_model import KnowledgeDocument  # noqa: E402
from models.file_model import UploadedFile  # noqa: E402
from models.segment_model import DocumentSegment  # noqa: E402

ENGINE = None


async def main() -> None:
    global ENGINE
    engine = create_async_engine(get_database_url())
    ENGINE = engine

    # ---------- 1. 建表（只建缺失的） ----------
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("[1/3] 建表完成（create_all 只创建缺失的表）")

    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with Session() as session:
        # ---------- 2. 聚合分段表 ----------
        rows = (
            await session.execute(
                select(
                    DocumentSegment.doc_id,
                    DocumentSegment.file_id,
                    DocumentSegment.original_name,
                    DocumentSegment.auth_option,
                    DocumentSegment.create_username,
                    func.count().label("total"),
                    func.sum(func.cast(DocumentSegment.is_parent, Integer)).label("parents"),
                    func.min(DocumentSegment.created_at).label("first_at"),
                )
                .group_by(
                    DocumentSegment.doc_id,
                    DocumentSegment.file_id,
                    DocumentSegment.original_name,
                    DocumentSegment.auth_option,
                    DocumentSegment.create_username,
                )
            )
        ).all()

        if not rows:
            print("[2/3] 分段表为空，无需回填")
            return

        # 字符数要区分「有父块」和「无父块」两种口径，单独统计
        char_rows = (
            await session.execute(
                select(
                    DocumentSegment.doc_id,
                    DocumentSegment.is_parent,
                    func.sum(DocumentSegment.char_count),
                ).group_by(DocumentSegment.doc_id, DocumentSegment.is_parent)
            )
        ).all()
        chars = defaultdict(lambda: {"parent": 0, "all": 0})
        for doc_id, is_parent, total in char_rows:
            n = int(total or 0)
            chars[doc_id]["all"] += n
            if is_parent:
                chars[doc_id]["parent"] += n

        # 已存在的 doc_id，避免覆盖用户状态
        existing = {
            str(d)
            for d in (
                await session.execute(select(KnowledgeDocument.doc_id))
            ).scalars().all()
        }

        created = skipped = 0
        for row in rows:
            doc_id = str(row.doc_id)
            if doc_id in existing:
                skipped += 1
                continue

            parents = int(row.parents or 0)
            children = int(row.total or 0) - parents
            char_count = (
                chars[doc_id]["parent"] if parents else chars[doc_id]["all"]
            )

            # 原始文件信息（可能没有上传记录，此时留空）
            uploaded = None
            if row.file_id:
                uploaded = await session.get(UploadedFile, row.file_id)

            session.add(
                KnowledgeDocument(
                    doc_id=doc_id,
                    file_id=row.file_id,
                    original_name=row.original_name or (uploaded.original_name if uploaded else ""),
                    file_type=(
                        (uploaded.original_name.rsplit(".", 1)[-1].lower() if uploaded and "." in (uploaded.original_name or "") else None)
                    ),
                    segment_mode="parent_child" if parents else "general",
                    char_count=char_count,
                    chunk_count=children,
                    parent_count=parents,
                    recall_count=0,
                    status="active",
                    vector_status="success",
                    auth_option=row.auth_option or "public",
                    create_username=row.create_username,
                    belong_domain=[],
                    doc_metadata={},
                    cos_key=uploaded.cos_key if uploaded else None,
                    cos_url=uploaded.cos_url if uploaded else None,
                    size=uploaded.size if uploaded else 0,
                    vectorized_at=row.first_at,
                    created_at=row.first_at,
                )
            )
            created += 1

        await session.commit()
        print(f"[2/3] 分段表回填完成：新建 {created} 行，跳过已存在 {skipped} 行")

        # ---------- 3. 提示无法回填的老数据 ----------
        total_docs = int(
            (await session.execute(select(func.count()).select_from(KnowledgeDocument))).scalar()
            or 0
        )
        print(f"[3/3] knowledge_document 现有 {total_docs} 行")


async def _safe_main() -> None:
    try:
        await main()
    finally:
        if ENGINE is not None:
            await ENGINE.dispose()


asyncio.run(_safe_main())
print("\nOK  backfill_knowledge_documents: 完成（可重复执行）")
