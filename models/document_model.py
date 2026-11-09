"""
知识库文档 ORM 模型（§37）

「向量化成功文档表」—— 前端知识库文档列表（`KnowledgeBasePage`）的数据源。

## 为什么需要这张表

在它之前，系统里没有任何「一篇文档」这一层的实体：

- `uploaded_files` 只是**上传记录**（文件在哪、多大），没有分段模式、字符数、状态；
- `document_segment` 是**块级别**（父块/子块），一篇文章有几十上百行；
- `metadata_definitions` 是**字段定义**，不是文档。

所以前端的文档列表只能硬编码 mock（`KnowledgeBasePage.tsx::MOCK_DOCS`），
「已启用 / 已禁用 / 已归档」「召回次数」这些状态无处可存。

这张表补的正是这一层：**一行 = 一篇已向量化的文档**（按 `doc_id` 唯一）。

## 与 `document_segment` 的关系

`doc_id` 与 `document_segment.doc_id` **同一口径**（新数据即 `file_id`），
因此「文档 → 它的全部分块」是一次 `WHERE doc_id = ?` 的查询，
不需要额外的映射表。删除文档时两边都按同一个 `doc_id` 清理。

## 为什么状态分两个字段

`vector_status` 与 `status` 是**正交**的两件事，混成一个字段会互相污染：

- `vector_status`：向量化是否成功（`success` / `failed` / `pending`）。
  失败时前端要能提示「这篇没进检索」，而不是假装它是「已禁用」。
- `status`：业务状态（`active` 已启用 / `disabled` 已禁用 / `archived` 已归档）。
  禁用是用户的主动选择，与「处理失败」完全不同 —— 前者可随时启用，
  后者需要重新处理。

## 关于 `recall_count`

召回次数是**统计量**，不是业务状态。它由检索链路在命中后累加
（`bump_recall_counts`），必须 best-effort：统计失败绝不能让问答报错。
"""

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from core.database import Base

# 业务状态
STATUS_ACTIVE = "active"
STATUS_DISABLED = "disabled"
STATUS_ARCHIVED = "archived"
VALID_STATUSES = (STATUS_ACTIVE, STATUS_DISABLED, STATUS_ARCHIVED)

# 向量化状态
VECTOR_PENDING = "pending"
VECTOR_SUCCESS = "success"
VECTOR_FAILED = "failed"


def _generate_uuid() -> str:
    return str(uuid.uuid4())


class KnowledgeDocument(Base):
    """已向量化的知识库文档（一行 = 一篇文档）。"""

    __tablename__ = "knowledge_document"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_generate_uuid)

    # 文档标识：与 document_segment.doc_id 同一口径（新数据即 file_id）
    doc_id: Mapped[str] = mapped_column(String(64), nullable=False)
    # 上传记录 id（uploaded_files.id）；历史数据可能为空
    file_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)

    original_name: Mapped[str] = mapped_column(String(255), nullable=False, default="")
    file_type: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)

    # general（通用定长切分）/ parent_child（父子两层）
    segment_mode: Mapped[str] = mapped_column(
        String(16), nullable=False, default="general"
    )

    # 清洗后的正文字符数（前端"字符数"列）
    char_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    # 子块数 = 向量库里的点数 = 真正参与检索的单元数
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # 父块数（仅父子模式；general 恒为 0）
    parent_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # 召回次数（检索命中累加，best-effort）
    recall_count: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)

    # 业务状态：active / disabled / archived
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=STATUS_ACTIVE
    )
    # 向量化状态：pending / success / failed
    vector_status: Mapped[str] = mapped_column(
        String(16), nullable=False, default=VECTOR_SUCCESS
    )
    # 向量化失败原因（排查用；成功时为空）
    vector_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # 文档摘要（"生成摘要"功能写入）
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # 权限：与 document_segment / Qdrant payload 同一口径
    auth_option: Mapped[str] = mapped_column(
        String(16), nullable=False, default="public"
    )
    create_username: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    # 所属领域（中文原值 + 英文映射），以及用户填写的业务元数据
    belong_domain: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    doc_metadata: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # 原始文件信息（"下载"功能与体积展示）
    cos_key: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    cos_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    size: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)

    # 向量化完成时间（与 created_at 区分：重灌会更新它，created_at 不动）
    vectorized_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime, nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow
    )

    __table_args__ = (
        # 一篇文档一行；重灌走 upsert 判定
        Index("uk_kdoc_doc_id", "doc_id", unique=True),
        # 列表默认排序（按上传时间倒序）+ 状态筛选
        Index("idx_kdoc_status_created", "status", "created_at"),
        # 按上传时间排序
        Index("idx_kdoc_created", "created_at"),
        # 权限过滤
        Index("idx_kdoc_owner", "create_username"),
    )

    def to_dict(self) -> dict:
        """转成 API 响应口径（与前端 KnowledgeDoc 字段对齐）。"""
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "file_id": self.file_id,
            "name": self.original_name,
            "file_type": self.file_type,
            "segment_mode": self.segment_mode,
            "char_count": self.char_count,
            "chunk_count": self.chunk_count,
            "parent_count": self.parent_count,
            "recall_count": self.recall_count,
            "status": self.status,
            "vector_status": self.vector_status,
            "vector_error": self.vector_error,
            "summary": self.summary,
            "auth_option": self.auth_option,
            "create_username": self.create_username,
            "belong_domain": self.belong_domain or [],
            "metadata": self.doc_metadata or {},
            "size": self.size,
            "vectorized_at": self.vectorized_at,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
