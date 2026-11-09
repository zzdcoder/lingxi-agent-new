"""
文档分段 ORM 模型（§35）

父子检索的**事实源**：父块与子块同表，用 `parent_id` 自引用。

为什么要把"块"落到关系库，而不是只塞在向量 payload 里：

1. 块要能被**单独管理**：禁用某一段、只重切某一节、审计命中次数，
   这些都是行级操作；向量库里改一个字段要重写整个点，没有 join、没有事务。
2. 回填父块本质是**按主键查一条记录**，SQL 比"按 id 去向量库取点"更可控，
   还能顺带做权限二次校验、`enabled` 过滤。
3. 向量库必须能**整体重建**（换 embedding 模型、换维度、换分片都是常态）。
   关系数据留在 MySQL，重建索引只是重新 embedding，关系与权限不丢。

主键口径：`id = uuid5(chunk_id)`，与向量点 ID **同一个算法**
（`embeddings/embedding_deal.py::point_id_of`），因此
「向量点 ↔ 分段行」双向可直接换算，排查问题时不用再猜映射。
"""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import Boolean, DateTime, Index, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from core.database import Base


def _generate_uuid() -> str:
    return str(uuid.uuid4())


class DocumentSegment(Base):
    """文档分段（父块与子块同表）。"""

    __tablename__ = "document_segment"

    # 主键 = uuid5(chunk_id)，与 Qdrant 点 ID 同源
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_generate_uuid)
    # 业务块标识（父子模式下形如 `doc::p3` / `doc::p3::c1`）
    chunk_id: Mapped[str] = mapped_column(String(160), nullable=False)
    # 文档标识（父子模式下由 file_id 兜底）
    doc_id: Mapped[str] = mapped_column(String(64), nullable=False)
    file_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    # 父块行 id（自引用）；父块自身为 NULL
    parent_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)

    is_parent: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # 父块内子块序号；父块自身为父块序号
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    content: Mapped[str] = mapped_column(Text, nullable=False)
    char_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    original_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    # 权限列**上提到独立字段**：回填时的二次校验要能走索引，
    # 埋在 JSON 里只能全表扫（且 MySQL JSON 条件不走普通索引）。
    auth_option: Mapped[str] = mapped_column(String(16), nullable=False, default="public")
    create_username: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    # 业务元数据（领域、自定义 metadata_list 等），不参与检索过滤
    segment_metadata: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    # 块级开关：禁用后不参与回填（向量侧仍需在检索时过滤或重建索引）
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    # ------------------------------------------------------------------
    # §38 块级管理与标注
    # ------------------------------------------------------------------
    # Gold chunk：用户人工认可的高质量片段。
    # 用途有两层：① 检索时小幅加权（不改变相关性主导地位）；
    # ② 作为评估/导出的"标准样本集"（这是它更重要的用途 ——
    #    能做人工标注的样本，说明知识库已经进入可治理阶段）。
    is_gold: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # 块级召回次数：与文档级 recall_count 分开统计。
    # 文档级只回答"这篇有没有被用上"，回答不了"这篇里哪一段真正有用"。
    chunk_recall_count: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0
    )
    # 是否被人工编辑过（前端"已编辑"角标）。
    # 用独立布尔而不是比较 updated_at：入库时 created_at/updated_at 本身就有毫秒差，
    # 拿时间比会导致刚入库的块就显示"已编辑"。
    is_edited: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    __table_args__ = (
        # chunk_id 全局唯一：重复处理同一文件时按此做 upsert 判定
        Index("uk_seg_chunk_id", "chunk_id", unique=True),
        # 回填路径：按 doc 找父块
        Index("idx_seg_doc_parent", "doc_id", "parent_id"),
        # 管理台：按文档列出父/子块
        Index("idx_seg_doc_flag", "doc_id", "is_parent"),
        # 管理台：按文档筛 gold 片段
        Index("idx_seg_doc_gold", "doc_id", "is_gold"),
    )

    def to_meta(self) -> dict:
        """转成检索侧使用的 metadata（与向量 payload 的 metadata 口径一致）。

        ⚠️ `parent_id` 这里给的是**父块自己的 chunk_id**，不是 `parent_id` 列
        （那一列存的是父块行 UUID）。原因：检索侧的所有判断（去重、引用、预算）
        都以 `chunk_id` 为业务口径，父块在 Qdrant 里的点也满足 `chunk_id == parent_id`。
        两种实现返回的 Document 必须长得一样，否则回填一次就得在消费端分两套逻辑。
        """
        meta = dict(self.segment_metadata or {})
        meta.update(
            {
                "chunk_id": self.chunk_id,
                "doc_id": self.doc_id,
                "is_parent": self.is_parent,
                "original_name": self.original_name,
                "auth_option": self.auth_option,
                # §38：gold 标记要一路带到检索侧 —— 否则回填出来的父块
                # 会丢掉「这段是人工认可的高质量片段」这个信息，
                # 下游（加权 / 引用展示 / 评估导出）就得再查一次库。
                "is_gold": bool(self.is_gold),
            }
        )
        if self.file_id:
            meta["file_id"] = self.file_id
        if self.is_parent:
            meta["parent_id"] = self.chunk_id
        return meta
