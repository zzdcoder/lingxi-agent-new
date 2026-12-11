"""
文件相关 Pydantic Schema

用于 API 请求校验与响应序列化
"""
from typing import Literal, Optional

from pydantic import BaseModel, Field, ConfigDict, model_validator
from datetime import datetime


class AttachmentCreate(BaseModel):
    """创建附件请求参数"""
    conversation_id: str | None = Field(default=None, description="关联对话 ID")


class AttachmentOut(BaseModel):
    """附件响应模型（与前端 BackendAttachment 对齐）

    序列化时输出 name / mimeType / url，
    从 ORM 验证时映射 original_name / content_type / cos_url
    """
    model_config = ConfigDict(
        populate_by_name=True,
        from_attributes=True,
    )

    id: str
    name: str = Field(..., validation_alias="original_name")
    mimeType: str = Field(..., validation_alias="content_type")
    size: int
    url: str = Field(..., validation_alias="cos_url")
    created_at: datetime
    # §42 图片元数据（非图片附件为 None）
    width: Optional[int] = None
    height: Optional[int] = None


class ParentChunkConfig(BaseModel):
    """父块切分配置（§34）

    父块只承担「上下文」，不参与向量检索的排序，因此可以比子块大得多。
    """

    mode: Literal["paragraph", "full"] = Field(
        default="paragraph",
        description="paragraph=按分隔符切段；full=整篇作为父块（超 parent_full_max_chars 时退化为按长度切）",
    )
    delimiter: str = Field(default="\n\n", description="父块分隔符（支持 \\n 等转义字面量）")
    max_length: int = Field(default=2000, ge=100, le=50000, description="父块最大字符数")


class ChildChunkConfig(BaseModel):
    """子块切分配置（§34）

    子块是**检索单元**：越小越聚焦，重排精度越高；父块负责把上下文补回来。
    """

    delimiter: str = Field(default="\n", description="子块分隔符（支持 \\n 等转义字面量）")
    max_length: int = Field(default=350, ge=50, le=10000, description="子块最大字符数")
    overlap: int = Field(default=50, ge=0, description="子块重叠字符数")


class FileDDLAndSplitInput(BaseModel):
    """
    文件处理清洗请求参数
    """
    save_embedding: bool = Field(default=False,description="是否存入向量库")
    file_id: str = Field(description="文件的COS ID")
    file_type: str = Field(description="文件类型")
    separators: str = Field(description="分段标识符")
    chunk_size: int = Field(description="分块大小")
    chunk_overlap: int = Field(description="分块重叠大小")
    ddl_option1: bool = Field(default=False, description="替换掉连续的空格、换行符和制表符")
    ddl_option2: bool = Field(default=False, description="删除所有 URL 和电子邮件地址")
    metadata_list: list[dict] = Field(default=[], description="元数据")
    auth_option: str = Field(description="权限设置")
    belong_demain: list[str] = Field(default=[], description="所属领域")
    # §34：分段模式。默认 general 保证老前端（不带该字段）行为完全不变。
    segment_mode: Literal["general", "parent_child"] = Field(
        default="general", description="分段模式：general=单层定长切分；parent_child=父子两层切分"
    )
    parent_config: Optional[ParentChunkConfig] = Field(
        default=None, description="父子模式下的父块配置（缺省用默认值）"
    )
    child_config: Optional[ChildChunkConfig] = Field(
        default=None, description="父子模式下的子块配置（缺省用默认值）"
    )

    @model_validator(mode="after")
    def _fill_and_check_parent_child(self):
        """父子模式的参数校验与默认值填充。

        为什么要在 schema 层拒绝而不是在切分器里静默修正：
        子块 ≥ 父块时「回填父块」完全没有意义（父块不比子块多任何上下文），
        这类参数错误如果被静默吞掉，用户只会看到「父子分段没效果」而无从排查。
        """
        if self.segment_mode != "parent_child":
            return self

        parent = self.parent_config or ParentChunkConfig()
        child = self.child_config or ChildChunkConfig()

        if child.max_length * 2 > parent.max_length:
            raise ValueError(
                f"子块大小不得超过父块大小的一半：child.max_length={child.max_length}, "
                f"parent.max_length={parent.max_length}"
            )
        if child.overlap >= child.max_length:
            raise ValueError(
                f"子块重叠必须小于子块大小：overlap={child.overlap}, max_length={child.max_length}"
            )

        self.parent_config = parent
        self.child_config = child
        return self



class ChunkResult(BaseModel):
    """单个分块结果"""
    page_content: str = Field(description="分块文本内容")
    metadata: dict = Field(default={}, description="分块元数据")


class FileDDLAndSplitOutput(BaseModel):
    """
    文件清洗切片响应参数
    """
    deal_result: list[ChunkResult] = Field(default=[], description="切片结果")