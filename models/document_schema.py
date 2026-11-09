"""
知识库文档 Pydantic Schema（§37）

与前端 `KnowledgeBasePage` 的列一一对应：
名称 / 分段模式 / 字符数 / 召回次数 / 上传时间 / 状态。
"""

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ConfigDict


DocumentStatus = Literal["active", "disabled", "archived"]
"""业务状态。与 `models/document_model.py` 的常量保持一致。"""

SortField = Literal["upload_time", "name", "recall_count"]
"""排序字段。前端下拉的三项。"""

SortOrder = Literal["asc", "desc"]


class DocumentOut(BaseModel):
    """文档列表项"""

    model_config = ConfigDict(from_attributes=True)

    id: str
    doc_id: str
    file_id: Optional[str] = None
    name: str
    file_type: Optional[str] = None
    segment_mode: str
    char_count: int
    chunk_count: int
    parent_count: int
    recall_count: int
    status: str
    vector_status: str
    vector_error: Optional[str] = None
    summary: Optional[str] = None
    auth_option: str
    create_username: Optional[str] = None
    belong_domain: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    size: int = 0
    vectorized_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime


class DocumentListOut(BaseModel):
    """文档分页列表"""

    items: list[DocumentOut]
    total: int = Field(description="符合筛选条件的总数")
    page: int
    page_size: int

    @property
    def total_pages(self) -> int:
        return max(1, (self.total + self.page_size - 1) // self.page_size)


class DocumentCountsOut(BaseModel):
    """各状态计数（前端筛选标签的角标用）"""

    all: int
    active: int
    disabled: int
    archived: int


class DocumentChunkOut(BaseModel):
    """文档详情里的单个分块"""

    id: str
    chunk_id: str
    is_parent: bool
    segment_index: int
    content: str
    char_count: int


class DocumentDetailOut(DocumentOut):
    """文档详情：列表字段 + 分块结构"""

    chunks: list[DocumentChunkOut] = Field(default_factory=list)
    chunk_total: int = 0


class DocumentStatusUpdate(BaseModel):
    """单个文档状态变更"""

    status: DocumentStatus


class DocumentBatchStatusUpdate(BaseModel):
    """批量状态变更（前端底部操作栏）"""

    doc_ids: list[str] = Field(..., min_length=1, description="要变更的 doc_id 列表")
    status: DocumentStatus


class DocumentBatchDelete(BaseModel):
    """批量删除"""

    doc_ids: list[str] = Field(..., min_length=1, description="要删除的 doc_id 列表")


class DocumentBatchResult(BaseModel):
    """批量操作结果：逐个返回成败，避免一个失败整批回滚

    为什么不做「全成功或全失败」：批量删除里只要有一个文档的向量库清理失败，
    整批回滚会让用户反复重试同一批、永远无法完成其余文档的删除。
    逐个返回后，前端可以只把失败项留在选中状态里重试。
    """

    succeeded: list[str] = Field(default_factory=list)
    failed: list[dict[str, str]] = Field(
        default_factory=list, description='[{"doc_id": "...", "error": "..."}]'
    )


class DocumentSummaryOut(BaseModel):
    """生成摘要结果"""

    doc_id: str
    summary: str


class DocumentDownloadOut(BaseModel):
    """下载链接"""

    doc_id: str
    name: str
    url: str


# ----------------------------------------------------------------------
# §38 分块管理
# ----------------------------------------------------------------------


class ChunkOut(BaseModel):
    """分块列表项（与前端分块管理页字段一一对应）"""

    id: str
    chunk_id: str
    doc_id: str
    # 父块行 UUID；前端不需要自己拼关系 —— 父子模式下子块已在父块的 children 里
    parent_id: Optional[str] = None
    is_parent: bool
    segment_index: int
    content: str
    char_count: int
    enabled: bool
    is_gold: bool
    is_edited: bool
    recall_count: int
    updated_at: datetime
    # 仅父子模式、仅父块条目有值
    children: list["ChunkOut"] = Field(default_factory=list)


class ChunkListOut(BaseModel):
    """分块分页列表

    ⚠️ 父子模式下 `total` 是**父块数**（分页单位是父块），不是分块总数。
    页面上的"20 分段"应取 `chunk_total`（见 ChunkStatsOut）。
    """

    items: list[ChunkOut]
    total: int = Field(description="分页单元总数（父子模式=父块数，通用模式=分块数）")
    page: int
    page_size: int
    segment_mode: str


class ChunkStatsOut(BaseModel):
    """右栏技术参数"""

    chunk_total: int
    parent_count: int
    child_count: int
    segment_mode: str
    char_total: int = 0
    max_chunk_chars: int
    avg_chunk_chars: int
    gold_count: int
    disabled_count: int
    chunk_recall_total: int
    unit_count: int = Field(description="检索单元数（父子模式=子块数）")


class ChunkContentUpdate(BaseModel):
    """编辑分块正文"""

    content: str = Field(..., min_length=1, description="新的正文（不能为空）")


class ChunkEnabledUpdate(BaseModel):
    """启用/禁用分块"""

    enabled: bool


class ChunkGoldUpdate(BaseModel):
    """gold 标记"""

    is_gold: bool


class ChunkBatchIds(BaseModel):
    """批量操作的分块 id 列表"""

    chunk_ids: list[str] = Field(..., min_length=1)


class ChunkBatchResult(BaseModel):
    """批量操作结果（逐条成败）"""

    succeeded: list[str] = Field(default_factory=list)
    failed: list[dict[str, str]] = Field(default_factory=list)

