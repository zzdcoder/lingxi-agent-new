"""
基于LangChain的智能文本分割器

提供多种文本分割策略，支持自定义分隔符、块大小和重叠
"""

import codecs
import datetime
import logging
from typing import List, Optional, Dict, Any, Callable
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters.base import TextSplitter

from core.exceptions import FileSplitException
from core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class SplitConfig:
    """文本分割配置"""
    chunk_size: int = 1000  # 块大小（字符数或token数）
    chunk_overlap: int = 200  # 块重叠大小
    separators: Optional[List[str]] = None  # 自定义分隔符
    is_separator_regex: bool = False  # 分隔符是否为正则表达式
    length_function: Optional[Callable[[str], int]] = None  # 长度计算函数


class TextSplitterFactory:
    """文本分割器工厂"""

    # 默认分隔符（按优先级排序）
    DEFAULT_SEPARATORS = [
        "\n\n",  # 段落分隔
        "\n",    # 换行
        "。",    # 中文句号
        "！",    # 中文感叹号
        "？",    # 中文问号
        "；",    # 中文分号
        ",",     # 英文逗号
        "，",    # 中文逗号
        ".",     # 英文句号
        " ",     # 空格
        "",      # 字符级分割
    ]

    @staticmethod
    def create_splitter(
        file_type: str,
        config: SplitConfig
    ) -> Any:
        """
        根据文件类型创建合适的分割器

        :param file_type: 文件类型 (txt, md, pdf, csv, python等)
        :param file_type: 文件类型
        :param config: 分割配置
        :return: LangChain文本分割器
        """
        file_type = file_type.lower()
        separators = config.separators or TextSplitterFactory.DEFAULT_SEPARATORS

        try:
            # 统一使用 RecursiveCharacterTextSplitter，传入自定义分隔符
            # MarkdownTextSplitter/PythonTextSplitter 内部已预设 separators，
            # 外部传入会导致 "multiple values for keyword argument 'separators'" 错误
            splitter = RecursiveCharacterTextSplitter(
                separators=separators,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                length_function=config.length_function or len,
                # 关键修复：强制遵守 chunk_size 限制
                keep_separator=False,
                add_start_index=False,
                strip_whitespace=True,
            )

            logger.info(f"创建分割器成功: {file_type}, chunk_size={config.chunk_size}")
            return splitter

        except Exception as e:
            logger.error(f"创建分割器失败: {e}")
            raise FileSplitException(f"创建分割器失败: {str(e)}")

    @staticmethod
    def _get_chunk_params(config: SplitConfig) -> Dict[str, Any]:
        """获取分割器参数"""
        params = {
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
        }
        if config.length_function:
            params["length_function"] = config.length_function
        return params

    @staticmethod
    def parse_separators(separators_str: str) -> List[str]:
        """
        解析分隔符字符串

        支持格式：
        - 逗号分隔: "\n\n,\n,\n, "
        - JSON数组: ["\n\n", "\n", "。"]

        :param separators_str: 分隔符字符串
        :return: 分隔符列表
        """
        if not separators_str:
            return TextSplitterFactory.DEFAULT_SEPARATORS

        # 尝试解析为JSON数组
        if separators_str.strip().startswith('['):
            import json
            try:
                return json.loads(separators_str)
            except json.JSONDecodeError:
                pass

        # 逗号分隔
        separators = [s.strip() for s in separators_str.split(',') if s.strip()]

        # 处理转义序列（如 \n、\t 等），将字面量转义转换为实际控制字符
        decoded_separators = []
        for s in separators:
            try:
                # 使用 unicode_escape 解码转义字符
                decoded = codecs.decode(s, 'unicode_escape')
                decoded_separators.append(decoded)
            except Exception as e:
                logger.warning(f"分隔符解码失败: {s}, 使用原始值. 错误: {e}")
                decoded_separators.append(s)
        
        logger.info(f"分隔符解析: 原始={separators}, 解码后={decoded_separators}")
        return decoded_separators


class IntelligentTextSplitter:
    """智能文本分割器

    提供高级文本分割功能，支持：
    - 多种文件类型自动适配
    - 自定义分隔符
    - 语义感知的分割
    - 元数据保留
    - 父子两层切分（§34：子块检索 / 父块生成）
    """

    def __init__(self):
        self.factory = TextSplitterFactory()

    @staticmethod
    def _decode_delimiter(value: str, fallback: str = "\n\n") -> str:
        """把前端传来的分隔符字面量解码成真实控制字符。

        前端输入框里存的是 `\\n\\n` 这样的**字面量**（四个字符），
        直接拿去 split 永远匹配不上，所以这里与 `parse_separators` 保持一致的解码口径。

        只在含反斜杠时解码：`unicode_escape` 会把非 ASCII 字符按 latin-1 处理，
        像 `。` 这种中文分隔符一旦走解码反而被破坏。
        """
        if not value:
            return fallback
        if "\\" not in value:
            return value
        try:
            return codecs.decode(value, "unicode_escape")
        except Exception:
            return value

    @classmethod
    def _merge_separators(cls, primary: str) -> List[str]:
        """把业务分隔符放到优先级最前，再用默认分隔符兜底。

        必须保留默认分隔符（末位是空串=字符级切分），否则遇到
        「单段比 chunk_size 还长」的文本时切不动，会产出超长块。
        """
        separators: List[str] = []
        if primary:
            separators.append(primary)
        for sep in TextSplitterFactory.DEFAULT_SEPARATORS:
            if sep not in separators:
                separators.append(sep)
        return separators

    def split_parent_child(
        self,
        text: str,
        file_type: str,
        parent_delimiter: str = "\n\n",
        parent_max_length: int = 2000,
        parent_mode: str = "paragraph",
        child_delimiter: str = "\n",
        child_max_length: int = 350,
        child_overlap: int = 50,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """父子两层切分（§34）。

        产出**扁平**的 Document 列表（父块与子块混排，父块在前），
        层级关系写在 metadata 里，调用方（入库 / 预览）按字段分组即可：

        - 父块：`is_parent=True`、`chunk_id = parent_id`、`page_content` 为父块全文
        - 子块：`is_parent=False`、`parent_id` 指回父块、`chunk_id` 全局唯一

        为什么返回扁平结构而不是嵌套结构：
        `save_to_vectors` / 前端预览都按 `deal_result` 平铺消费，
        改成嵌套会连带修改响应 schema、入库与前端三处；扁平 + metadata
        可以让这三处零改动（前端只加一个按 parent_id 的 group）。

        为什么子块必须**从父块文本里切**而不是从原文独立切：
        否则子块可能跨越父块边界，回填出来的父块反而缺少命中内容
        （历史上前端用 `includes()` 归属失败就是这个问题）。

        :param text: 清洗后的全文
        :param file_type: 文件类型（仅用于元数据）
        :param parent_delimiter: 父块分隔符（可传 `\\n\\n` 字面量）
        :param parent_max_length: 父块最大字符数
        :param parent_mode: paragraph=按分隔符切；full=整篇一个父块
        :param child_delimiter: 子块分隔符
        :param child_max_length: 子块最大字符数
        :param child_overlap: 子块重叠字符数
        :param metadata: 基础元数据（file_id/doc_id/业务字段等）
        :return: 扁平 Document 列表（父块 + 子块）
        """
        if not text or not text.strip():
            logger.warning("输入文本为空")
            return []

        try:
            parent_sep = self._decode_delimiter(parent_delimiter, "\n\n")
            child_sep = self._decode_delimiter(child_delimiter, "\n")
            parent_max_length = max(int(parent_max_length or 0), 100)
            child_max_length = max(int(child_max_length or 0), 50)
            if child_max_length * 2 > parent_max_length:
                # schema 已拦过；切分器这里再兜一次，避免被内部调用绕过
                raise FileSplitException(
                    f"子块大小不得超过父块大小的一半: child={child_max_length}, parent={parent_max_length}"
                )
            child_overlap = min(max(int(child_overlap or 0), 0), child_max_length - 1)

            base_metadata = dict(metadata or {})
            base_metadata["file_type"] = file_type
            # doc_id 缺失时用 file_id 兜底：删除走 `delete_by_doc_id`，
            # 没有 doc_id 的父块会在文档更新时永久残留，且继续被回填出来。
            doc_key = base_metadata.get("doc_id") or base_metadata.get("file_id")
            if doc_key and not base_metadata.get("doc_id"):
                base_metadata["doc_id"] = doc_key
            doc_key = doc_key or file_type or "doc"

            # ---------- 1. 父块 ----------
            if parent_mode == "full" and len(text) <= settings.parent_full_max_chars:
                parent_texts = [text]
            else:
                parent_splitter = RecursiveCharacterTextSplitter(
                    separators=self._merge_separators(parent_sep),
                    chunk_size=parent_max_length,
                    chunk_overlap=min(settings.parent_chunk_overlap, parent_max_length - 1),
                    length_function=len,
                    # 父块保留分隔符：父块是直接喂给 LLM 的正文，句读不能丢
                    keep_separator=True,
                    add_start_index=False,
                    strip_whitespace=True,
                )
                parent_texts = [p for p in parent_splitter.split_text(text) if p and p.strip()]

            if not parent_texts:
                return []

            # ---------- 2. 子块 ----------
            child_splitter = RecursiveCharacterTextSplitter(
                separators=self._merge_separators(child_sep),
                chunk_size=child_max_length,
                chunk_overlap=child_overlap,
                length_function=len,
                keep_separator=False,
                add_start_index=False,
                strip_whitespace=True,
            )

            now = datetime.datetime.now().isoformat()
            docs: List[Document] = []
            child_total = 0

            for p_idx, p_text in enumerate(parent_texts):
                parent_id = f"{doc_key}::p{p_idx}"
                parent_meta = {
                    **base_metadata,
                    "segment_mode": "parent_child",
                    "chunk_role": "parent",
                    "is_parent": True,
                    "parent_id": parent_id,
                    "chunk_id": parent_id,
                    "parent_index": p_idx,
                    "chunk_index": p_idx,
                    "chunk_size": len(p_text),
                    "create_time": now,
                }
                docs.append(Document(page_content=p_text, metadata=parent_meta))

                children = [c for c in child_splitter.split_text(p_text) if c and c.strip()]
                for c_idx, c_text in enumerate(children):
                    docs.append(
                        Document(
                            page_content=c_text,
                            metadata={
                                **base_metadata,
                                "segment_mode": "parent_child",
                                "chunk_role": "child",
                                "is_parent": False,
                                "parent_id": parent_id,
                                "chunk_id": f"{parent_id}::c{c_idx}",
                                "child_index": c_idx,
                                "chunk_index": child_total,
                                "chunk_size": len(c_text),
                                "create_time": now,
                            },
                        )
                    )
                    child_total += 1

            # 子块数量要在全部切完后才能回填（total_chunks 指检索单元数）
            for doc in docs:
                if not doc.metadata.get("is_parent"):
                    doc.metadata["total_chunks"] = child_total

            logger.info(
                f"父子切分完成: 父块 {len(parent_texts)} 个, 子块 {child_total} 个, "
                f"parent_size={parent_max_length}, child_size={child_max_length}"
            )
            return docs

        except FileSplitException:
            raise
        except Exception as e:
            logger.error(f"父子切分失败: {e}")
            raise FileSplitException(f"父子切分失败: {str(e)}")

    def split_text(
        self,
        text: str,
        file_type: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators_str: str = "\n\n,\n",
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        分割文本

        :param text: 输入文本
        :param file_type: 文件类型
        :param chunk_size: 块大小
        :param chunk_overlap: 块重叠
        :param separators_str: 分隔符字符串
        :param metadata: 附加元数据
        :return: Document列表
        """
        if not text:
            logger.warning("输入文本为空")
            return []

        try:
            # 解析分隔符
            separators = self.factory.parse_separators(separators_str)

            # 创建配置
            config = SplitConfig(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=separators,
            )

            # 创建分割器
            splitter = self.factory.create_splitter(file_type, config)

            # 执行分割并转换为Document
            base_metadata = dict(metadata or {})
            base_metadata['file_type'] = file_type
            # §34.1：与父子模式同一口径 —— doc_id 缺失时用 file_id 兜底。
            # 没有 doc_id 的块在文档更新时删不掉（`delete_by_doc_id` 按 metadata.doc_id 过滤），
            # 会在库里永久残留并与新版本同时被召回。
            doc_key = base_metadata.get('doc_id') or base_metadata.get('file_id')
            if doc_key and not base_metadata.get('doc_id'):
                base_metadata['doc_id'] = doc_key
            doc_key = doc_key or 'doc'

            documents = splitter.create_documents([text], metadatas=[base_metadata])

            # 添加索引信息到元数据
            now = datetime.datetime.now().isoformat()
            result = []
            for idx, doc in enumerate(documents):
                # §34.1 修复：此前**从不写 chunk_id**，导致两处静默缺陷：
                #   ① 点 id 退化为 `uuid5(正文)` —— 两个文件里出现相同文本时，
                #      后入库的点会覆盖先入库的点（内容看着在，出处错了、删除也删不干净）；
                #   ② RRF 融合按 `chunk_id` 去重，缺失时退化为正文哈希，
                #      不同文档的相同段落会被当成"同一篇"合并，丢掉一路召回。
                # 显式 id 同时让「同一文件重复处理」变成幂等覆盖，而不是不断累积。
                doc.metadata['chunk_id'] = f"{doc_key}::g{idx}"
                doc.metadata['segment_mode'] = 'general'
                doc.metadata['chunk_role'] = 'chunk'
                # 显式标记为非父块：检索侧用 must_not:is_parent==True 排除父块，
                # 这里给个确定值，避免"字段缺失"与"不是父块"两种语义混在一起。
                doc.metadata['is_parent'] = False
                doc.metadata['chunk_index'] = idx
                doc.metadata['create_time'] = now
                doc.metadata['total_chunks'] = len(documents)
                doc.metadata['chunk_size'] = len(doc.page_content)
                result.append(doc)

            logger.info(f"文本分割完成，生成 {len(result)} 个块")
            return result

        except Exception as e:
            logger.error(f"文本分割失败: {e}")
            raise FileSplitException(f"文本分割失败: {str(e)}")

    def split_documents(
        self,
        documents: List[Document],
        config: SplitConfig
    ) -> List[Document]:
        """
        分割Document列表

        :param documents: 输入Document列表
        :param config: 分割配置
        :return: 分割后的Document列表
        """
        if not documents:
            return []

        try:
            splitter = RecursiveCharacterTextSplitter(
                separators=config.separators or self.factory.DEFAULT_SEPARATORS,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                length_function=config.length_function,
            )

            return splitter.split_documents(documents)

        except Exception as e:
            logger.error(f"文档分割失败: {e}")
            raise FileSplitException(f"文档分割失败: {str(e)}")


# 全局分割器实例
_text_splitter: Optional[IntelligentTextSplitter] = None


def get_text_splitter() -> IntelligentTextSplitter:
    """获取文本分割器单例"""
    global _text_splitter
    if _text_splitter is None:
        _text_splitter = IntelligentTextSplitter()
    return _text_splitter


def create_split_config_from_input(
    chunk_size: int,
    chunk_overlap: int,
    separators: str
) -> SplitConfig:
    """
    从输入参数创建分割配置

    :param chunk_size: 分块大小
    :param chunk_overlap: 分块重叠
    :param separators: 分隔符字符串
    :return: SplitConfig实例
    """
    return SplitConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=TextSplitterFactory.parse_separators(separators),
    )