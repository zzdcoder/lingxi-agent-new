import asyncio
import logging
import os
import socket
import uuid
from typing import Optional

import dashscope
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter as QdrantFilter, FieldCondition, MatchValue
from qdrant_client.models import (
    Distance,
    PointIdsList,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from core import settings
from models.file_schema import ChunkResult

logger = logging.getLogger(__name__)

load_dotenv(".env.dev")

# Qdrant 本地磁盘存储路径
QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_data")
# 集合名称
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "lingxi-agent-collection")
# 向量维度（与 DashScope text-embedding-v4 默认维度一致）
VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "1024"))

# 命名稀疏向量名称（与检索侧 HybridRetriever 共用）
SPARSE_VECTOR_NAME = "sparse"

# 全局 QdrantClient 单例（本地磁盘模式不支持多实例并发访问同一存储目录）
_qdrant_client: Optional[QdrantClient] = None


def point_id_of(chunk_id: str) -> str:
    """把业务 chunk_id 映射为 Qdrant 点 ID（§34）。

    检索侧的父块回填必须**猜出**父块的 point id 才能按 id 批量取回，
    因此写入与回填必须共用同一份算法。历史上这类映射被写了两次
    （写入用 `uuid5(chunk_id or page_content)`、检索侧另算一套），
    结果是回填永远查不到点、且不报错 —— 所以这里抽成单点函数，
    任何一侧都不允许再自己实现一遍。
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, str(chunk_id)))



def get_qdrant_client() -> QdrantClient:
    """获取全局 QdrantClient 单例。"""
    global _qdrant_client
    if _qdrant_client is None:
        logger.info(f"创建 QdrantClient 单例 (路径: {QDRANT_PATH})")
        _qdrant_client = QdrantClient(path=QDRANT_PATH)
    return _qdrant_client


def _to_sparse_vector(sparse_items: list[dict]) -> SparseVector:
    """
    将 text-embedding-v4 返回的稀疏项转换为 Qdrant SparseVector。

    v4 返回结构：sparse_embedding: [{index, value, token?}, ...]。
    Qdrant 要求 indices 严格升序且唯一，故合并同 index 后排序输出。

    :param sparse_items: 稀疏项列表
    :return: 升序去重的 Qdrant 稀疏向量
    """
    if not sparse_items:
        return SparseVector(indices=[], values=[])

    dims: dict[int, float] = {}
    for item in sparse_items:
        idx = item.get("index", item.get("token_id"))
        val = item.get("value", item.get("weight"))
        if idx is None or val is None:
            continue
        # 同一维度权重累加（防御性合并，避免重复 index）
        dims[int(idx)] = dims.get(int(idx), 0.0) + float(val)

    indices = sorted(dims)
    values = [round(dims[i], 6) for i in indices]
    return SparseVector(indices=indices, values=values)


class DashScopeEmbedding(Embeddings):
    def __init__(self, api_key: str, model: str = "text-embedding-v4", dimension: int = 1024):
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        # DashScope 原生接口（获取稀疏向量必需，OpenAI 兼容模式不支持）
        dashscope.api_key = api_key
        self.model = model
        self.dimensions = dimension  # 向量维度，控制输出向量的长度；向量数据库一旦创建就无法更改维度


    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        batch_size = 10
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=self.dimensions,
                encoding_format="float"
            )
            all_embeddings.extend([item.embedding for item in response.data])

        return all_embeddings


    def embed_query(self, text: str) -> list[float]:
        """嵌入单个查询"""
        response = self.client.embeddings.create(
            model=self.model,
            input=text,
            dimensions=self.dimensions,
            encoding_format="float"
        )
        return response.data[0].embedding

    # -------------------------------------------------------------------------
    # text-embedding-v4 双输出（稠密 + 稀疏）
    # OpenAI 兼容模式不支持稀疏向量，以下方法统一走 DashScope 原生接口
    # -------------------------------------------------------------------------

    def embed_documents_with_sparse(
        self, texts: list[str]
    ) -> list[tuple[list[float], SparseVector]]:
        """
        批量生成稠密 + 稀疏向量（一次调用双输出）。

        文档侧使用 text_type="document"，提升非对称检索（文档 vs 查询）效果。

        :param texts: 文本列表（单次请求最多 10 条）
        :return: [(稠密向量, 稀疏向量), ...]，与输入顺序一致
        """
        results: list[tuple[list[float], SparseVector]] = []
        for i in range(0, len(texts), 10):
            batch = texts[i:i + 10]
            for emb in self._call_v4(batch, text_type="document"):
                results.append(
                    (
                        list(emb.get("embedding") or []),
                        _to_sparse_vector(emb.get("sparse_embedding") or []),
                    )
                )
        return results

    def embed_query_with_sparse(self, text: str) -> tuple[list[float], SparseVector]:
        """
        为单个查询生成稠密 + 稀疏向量（text_type="query"）。

        :param text: 查询文本
        :return: (稠密向量, 稀疏向量)
        """
        emb = self._call_v4([text], text_type="query")[0]
        return (
            list(emb.get("embedding") or []),
            _to_sparse_vector(emb.get("sparse_embedding") or []),
        )

    def _call_v4(self, texts: list[str], text_type: str) -> list[dict]:
        """
        调用 text-embedding-v4 原生接口（dense & sparse 双输出）。

        :param texts: 输入文本列表（<= 10 条）
        :param text_type: "query" 或 "document"
        :return: 每条输入对应的 embedding 结构列表
        """
        from http import HTTPStatus

        resp = dashscope.TextEmbedding.call(
            model=self.model,
            input=texts,
            dimension=self.dimensions,
            output_type="dense&sparse",
            text_type=text_type,
        )
        if resp.status_code != HTTPStatus.OK:
            raise RuntimeError(
                f"text-embedding-v4 调用失败: code={resp.code}, message={resp.message}"
            )
        return resp.output["embeddings"]


class EmbeddingHandler():

    def __init__(self,api_key: str):
        self.api_key = api_key


    def init_vectorstore(self):
        logger.info("EmbeddingHandler 初始化: 开始创建 DashScopeEmbedding")
        embeddings = DashScopeEmbedding(api_key=self.api_key)
        logger.info(f"EmbeddingHandler 初始化: 开始连接 Qdrant (路径: {QDRANT_PATH})")

        # 使用本地磁盘模式，复用全局单例避免并发访问冲突
        client = get_qdrant_client()

        # 检查集合并创建（如果不存在）
        collections = client.get_collections().collections
        collection_names = [c.name for c in collections]
        if QDRANT_COLLECTION not in collection_names:
            logger.info(f"Qdrant 集合不存在，创建新集合: {QDRANT_COLLECTION}")
            client.create_collection(
                collection_name=QDRANT_COLLECTION,
                # 无名稠密向量（与历史数据/检索兼容）+ 命名稀疏向量（text-embedding-v4 关键词召回）
                vectors_config={
                    "": VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
                },
                sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams()},
            )
            logger.info(f"Qdrant 集合创建成功: {QDRANT_COLLECTION}（dense + sparse）")
        else:
            # 集合已存在：缺少稀疏向量配置时增量补充。
            # 老数据点仅有稠密向量，稀疏路对它们召回为空，直到文档重新上传（先删后插）。
            info = client.get_collection(QDRANT_COLLECTION)
            sparse_names = set(
                (getattr(getattr(info.config, "params", None), "sparse_vectors", None) or {}).keys()
            )
            if SPARSE_VECTOR_NAME not in sparse_names:
                logger.info(f"集合缺少稀疏向量配置，增量添加: {SPARSE_VECTOR_NAME}")
                client.update_collection(
                    collection_name=QDRANT_COLLECTION,
                    sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams()},
                )
            logger.info(f"Qdrant 集合已存在: {QDRANT_COLLECTION}")

        logger.info("EmbeddingHandler 初始化: Qdrant 连接成功")
        return QdrantVectorStore(
            client=client,
            collection_name=QDRANT_COLLECTION,
            embedding=embeddings,
        )


    def list_chunks_by_doc_id(
        self,
        doc_id: str,
        include_parents: bool = True,
        username: Optional[str] = None,
        limit: int = 10000,
    ) -> list[dict]:
        """按 doc_id 查出该文档在向量库中的全部 chunk（§36）。

        与 `delete_by_doc_id` 对称：删除是「按 doc_id 删点」，这里是「按 doc_id 取点」，
        用于文档预览、按文档导出全文、管理台「查看这篇文档切成了什么」等场景。

        ## 为什么用 scroll 而不是 search

        Qdrant 的 `search`/`query_points` 是**向量检索**（必须给 query vector），
        语义是「找最相似的 N 个」；而这里要的是「这一个文档下的全部块」——
        这是**过滤**语义，必须走 `scroll`（按 payload filter 遍历）。
        用 search 去做这件事的结果是：结果受相似度影响、条数受 top_k 限制，
        文档块越多漏得越多，而且**看起来是正常的**（返回了内容，只是少了几块）。

        ## 返回的是「向量库视角」的 chunk，不是「文档视角」的 chunk

        §35 起父块只落 MySQL `document_segment` 表，向量库存的是**子块**（检索单元）。
        所以这个方法返回的列表**不包含新数据的父块**。要拿完整文档结构，
        应查 `document_segment`（见 `ingestion/segment_store.py`），
        或者用 `HybridRetriever._expand_parents` 的回填逻辑把父块展开。
        历史数据（§35 之前入库）父块仍在向量库里，本方法能一并返回。

        ## 老数据兼容

        与删除路径同口径，过滤条件是「`metadata.doc_id` **或** `metadata.file_id` 命中」：
        历史上 general 模式从不写 doc_id，旧点的元数据里只有 `file_id`。
        只按 doc_id 过滤会漏掉这些老点（实测本地库 87 个点里有 6 个无 doc_id）。

        ## 性能

        本方法**不做向量计算**，只走 payload 过滤 + 取 payload，
        比检索链路便宜得多。但本地集合未建 payload 索引时，
        过滤会退化为**全量扫描**（见 `ensure_payload_indexes`）。

        Args:
            doc_id: 文档唯一标识（新数据即 file_id）。
            include_parents: 是否包含父块点。§35 之后新数据本就没有父块点，
                             此参数只影响历史数据的返回内容。
            username: 提供时做**权限二次校验**（public 或本人 private），
                      与检索链路 `rag_conversation_service` 的权限口径一致。
                      缺省不校验。
            limit: 最多返回多少个点（安全上限，防止误传超大值拖垮内存）。

        Returns:
            每项形如
            `{"point_id", "chunk_id", "doc_id", "file_id", "is_parent",
               "parent_id", "content", "metadata"}`；
            老数据可能缺 chunk_id / is_parent 等键（取不到即为 None）。
        """
        if not doc_id:
            logger.warning("doc_id 为空，返回空列表")
            return []

        try:
            client = get_qdrant_client()

            # ---- 第 1 层：文档定位（doc_id 或 file_id 命中）----
            doc_filter = QdrantFilter(
                should=[
                    FieldCondition(key="metadata.doc_id", match=MatchValue(value=doc_id)),
                    FieldCondition(key="metadata.file_id", match=MatchValue(value=doc_id)),
                ]
            )

            # ---- 第 2 层：父块排除（可选）----
            # 与检索侧同口径：只排除**明确标记为父块**的点。
            # 不能写 must: is_parent == False —— 老数据没有该字段，
            # 正向条件会让这批点凭空消失。
            must_not: list = []
            if not include_parents:
                must_not.append(
                    FieldCondition(
                        key="metadata.is_parent", match=MatchValue(value=True)
                    )
                )

            # ---- 第 3 层：权限（可选）----
            # 口径与检索链路 `rag_conversation_service` 一致：
            # public 或 本人 private。
            # 注意语义分层：doc_filter 是「这篇文档」，perm_filter 是「我能看」，
            # 两者是 AND 关系，所以必须分两层嵌套，不能平铺成同一个 should。
            if username:
                perm_filter = QdrantFilter(
                    should=[
                        FieldCondition(
                            key="metadata.auth_option", match=MatchValue(value="public")
                        ),
                        QdrantFilter(
                            must=[
                                FieldCondition(
                                    key="metadata.auth_option",
                                    match=MatchValue(value="private"),
                                ),
                                FieldCondition(
                                    key="metadata.create_username",
                                    match=MatchValue(value=username),
                                ),
                            ]
                        ),
                    ]
                )
                filter_obj = QdrantFilter(must=[doc_filter, perm_filter])
            else:
                filter_obj = doc_filter

            if must_not:
                filter_obj = QdrantFilter(must=[filter_obj], must_not=must_not)

            points: list = []
            offset = None
            while len(points) < limit:
                batch, next_offset = client.scroll(
                    collection_name=QDRANT_COLLECTION,
                    scroll_filter=filter_obj,
                    limit=min(256, limit - len(points)),
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                if not batch:
                    break
                points.extend(batch)
                offset = next_offset
                if offset is None:
                    break

            results: list[dict] = []
            for point in points:
                payload = point.payload or {}
                meta = payload.get("metadata") or {}
                results.append(
                    {
                        "point_id": str(point.id),
                        "chunk_id": meta.get("chunk_id"),
                        "doc_id": meta.get("doc_id"),
                        "file_id": meta.get("file_id"),
                        "is_parent": meta.get("is_parent"),
                        "parent_id": meta.get("parent_id"),
                        "content": payload.get("page_content") or "",
                        "metadata": meta,
                    }
                )

            logger.info(
                f"按 doc_id={doc_id} 查出 {len(results)} 个 chunk"
                f"（include_parents={include_parents}, username={username or '-'}）"
            )
            return results
        except Exception as e:
            logger.error(f"按 doc_id={doc_id} 查询 chunk 失败: {e}")
            raise

    def ensure_payload_indexes(self) -> None:
        """为过滤字段建 payload 索引（best-effort）。

        ⚠️ **本地磁盘模式（`QdrantClient(path=...)`）下 payload 索引无效** ——
        Qdrant 会直接告警 "Payload indexes have no effect in the local Qdrant"，
        过滤仍然走全量扫描。这是本地模式的固有限制，不是调用方式错误。
        本方法在检测到本地模式时**直接跳过**，避免刷一串无效告警；
        切到服务端 Qdrant 后同一份调用即生效，无需改代码。

        Qdrant 在**没有索引**的 payload 字段上做过滤会退化为全量扫描。
        主集合的 `metadata.doc_id` / `metadata.file_id` 正是文档级操作的过滤维度
        （按文档取点、按文档删点），量级上来后没有索引会明显变慢。

        索引已存在时 Qdrant 会抛错，这里静默忽略（debug 级）。

        注意：嵌套字段的索引路径是 `metadata.doc_id`（点号路径），
        不是顶层 `doc_id` —— 写入侧 payload 是
        `{"page_content": ..., "metadata": {...}}`，metadata 是**嵌套一层**的。
        """
        client = get_qdrant_client()

        try:
            from qdrant_client.local.qdrant_local import QdrantLocal

            if isinstance(getattr(client, "_client", None), QdrantLocal):
                logger.debug(
                    "本地磁盘模式下 payload 索引无效，跳过创建（切服务端 Qdrant 后生效）"
                )
                return
        except Exception:
            pass

        try:
            from qdrant_client.http.models import PayloadSchemaType
        except Exception:
            return

        for field in ("metadata.doc_id", "metadata.file_id", "metadata.chunk_id"):
            try:
                client.create_payload_index(
                    collection_name=QDRANT_COLLECTION,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
                logger.info(f"payload 索引已创建: {field}")
            except Exception as e:
                logger.debug(f"payload 索引 {field} 已存在或创建失败（忽略）: {e}")

    def delete_by_doc_id(self, doc_id: str) -> None:
        """
        根据 doc_id 删除向量库中该文档的所有旧 chunk。

        在文档更新场景中，需要先删除旧版本再写入新版本，
        避免向量库中同时存在同一文档的新旧内容导致检索混淆。

        §34.1：过滤条件放宽为「`metadata.doc_id` **或** `metadata.file_id` 命中」。
        原因：历史上 general 模式从不写 doc_id（也没有 chunk_id），旧点的元数据里
        只有 `file_id`；而本次改造后 doc_id 由 file_id 兜底。若只按 doc_id 过滤，
        老数据永远删不掉 —— 重新处理一遍文件会得到「老点 + 新点」两份内容，
        检索时同一段文字出现两次。用 should 同时匹配两者，重灌即可自然收敛。

        收紧风险说明：file_id 是一条上传记录的唯一标识，与 doc_id 一一对应，
        因此额外的 file_id 条件不会误删其它文档。

        Args:
            doc_id: 文档唯一标识（新数据即 file_id）。
        """
        if not doc_id:
            logger.warning("doc_id 为空，跳过删除")
            return

        try:
            client = get_qdrant_client()
            filter_obj = QdrantFilter(
                should=[
                    FieldCondition(
                        key="metadata.doc_id",
                        match=MatchValue(value=doc_id)
                    ),
                    FieldCondition(
                        key="metadata.file_id",
                        match=MatchValue(value=doc_id)
                    ),
                ]
            )
            client.delete(
                collection_name=QDRANT_COLLECTION,
                points_selector=filter_obj,
            )
            logger.info(f"已删除 doc_id={doc_id} 在向量库中的旧 chunk")
        except Exception as e:
            logger.error(f"删除 doc_id={doc_id} 的旧 chunk 失败: {e}")
            raise

    async def save_to_vectors(self, documents: list[ChunkResult], doc_id: str = None):
        """
        将文档块存入向量数据库（text-embedding-v4 稠密 + 稀疏向量）。

        Args:
            documents: 文档块列表
            doc_id: 可选的文档 ID。如果提供，会先删除该 doc_id 的所有旧 chunk
                    （同时删除稠密与稀疏向量），再写入新 chunk，实现"覆盖更新"语义。
        """
        logger.info(f"开始向量存储（稠密 + 稀疏），文档块数: {len(documents)}")

        if not documents:
            logger.warning("文档列表为空，跳过向量存储")
            return

        # §34：父子数据已入库但检索开关没开 → 父块会被当作普通块召回，
        # 又大又少，会挤掉精确子块。这类配置错配不会报错，只能靠日志提示。
        if (
            any((doc.metadata or {}).get("is_parent") for doc in documents)
            and not getattr(settings, "parent_child_enabled", False)
        ):
            logger.warning(
                "检测到父子分段数据，但 parent_child_enabled=False："
                "父块将作为普通块参与召回。如要启用父块回填请打开该开关（§34）"
            )

        # 步骤 1: 如果提供了 doc_id，先删除该文档的旧 chunk（Qdrant 删点即删全部向量）
        if doc_id:
            logger.info(f"检测到 doc_id={doc_id}，先清理向量库中的旧内容")
            await asyncio.to_thread(self.delete_by_doc_id, doc_id)

        # 步骤 2: 确保集合就绪（稠密 + 稀疏向量配置）
        self.init_vectorstore()

        # 步骤 3: 向量化并写入（在线程中执行，避免阻塞事件循环）
        points = await asyncio.to_thread(self._build_and_upsert_points, documents)
        logger.info(f"向量存储完成，写入 {len(points)} 个点（dense + sparse）")

    def _build_and_upsert_points(self, documents: list[ChunkResult]) -> list:
        """
        批量生成双向量点并写入 Qdrant（同步方法，供线程池执行）。

        点 ID 由 chunk_id（或文本内容兜底）稳定派生：同一 chunk 重复写入时
        upsert 覆盖，天然幂等。

        :param documents: 文档块列表
        :return: 写入的点列表
        """
        embeddings = DashScopeEmbedding(api_key=self.api_key)
        texts = [doc.page_content for doc in documents]
        # text-embedding-v4 一次调用同时返回稠密 + 稀疏向量
        dense_sparse_pairs = embeddings.embed_documents_with_sparse(texts)

        client = get_qdrant_client()
        points = []
        for chunk, (dense, sparse) in zip(documents, dense_sparse_pairs):
            metadata = chunk.metadata or {}
            chunk_id = str(metadata.get("chunk_id") or chunk.page_content)
            is_parent = bool(metadata.get("is_parent"))
            points.append(
                PointStruct(
                    id=point_id_of(chunk_id),
                    vector={
                        "": dense,
                        # §34：父块只作为回填素材，不参与召回。
                        # 稀疏向量留空 → 关键词路天然召回不到父块；
                        # 稠密路仍可能命中，靠检索侧 must_not 过滤兜底
                        # （见 HybridRetriever._exclude_parent_points）。
                        SPARSE_VECTOR_NAME: (
                            SparseVector(indices=[], values=[]) if is_parent else sparse
                        ),
                    },
                    payload={
                        "page_content": chunk.page_content,
                        "metadata": metadata,
                    },
                )
            )

        client.upsert(collection_name=QDRANT_COLLECTION, points=points)
        return points

    # ------------------------------------------------------------------
    # §38 单个 chunk 的向量库操作（管理台：改、删、启禁、gold 标注）
    # ------------------------------------------------------------------
    #
    # ⚠️ **payload 局部更新有个必须知道的陷阱**（已实测确认）：
    #
    #   1. `set_payload(payload={"metadata.chunk_enabled": False})`
    #      → 不会写进嵌套的 metadata，而是在 payload **顶层**造一个字面键
    #      `"metadata.chunk_enabled"`。过滤条件写 `metadata.chunk_enabled` 永远查不到，
    #      而且 payload 里多出一个垃圾键。
    #
    #   2. `set_payload(payload={"metadata": {"chunk_enabled": False}})`
    #      → **整个 metadata 对象被替换**，`doc_id` / `auth_option` / `create_username`
    #      全部丢失 —— 权限过滤与文档归属当场失效，库里还看不出异常
    #      （点还在、正文还在，只是检索永远命中不到它）。
    #
    # 因此这里的做法统一是「**读出来 → 合并 → 整个 metadata 写回**」，
    # 绝不用点号路径、也绝不直接塞嵌套对象。

    def _retrieve_payloads(self, client, chunk_ids: list[str]) -> dict:
        """按 chunk_id 批量取回 payload，返回 `{chunk_id: payload}`。"""
        if not chunk_ids:
            return {}
        id_to_chunk = {point_id_of(cid): cid for cid in chunk_ids}
        records = client.retrieve(
            collection_name=QDRANT_COLLECTION,
            ids=list(id_to_chunk.keys()),
            with_payload=True,
            with_vectors=False,
        )
        result = {}
        for record in records:
            chunk_id = id_to_chunk.get(str(record.id))
            if chunk_id:
                result[chunk_id] = record.payload or {}
        return result

    def update_chunk_metadata(
        self, chunk_ids: list[str], flags: dict
    ) -> dict:
        """给若干 chunk 的 metadata 打补丁（不重算向量）。

        用于「启用/禁用」「gold 标记」这类**只改属性、不改正文**的操作 ——
        它们不需要重新 embedding，一次 payload 写入即可，成本可以忽略。

        :param chunk_ids: 业务 chunk_id 列表
        :param flags: 要合并进 metadata 的键值（如 `{"chunk_enabled": False}`）
        :return: `{"updated": n, "missing": [chunk_id, ...]}`。
                 `missing` 表示向量库里没有这个点（例如父块不向量化），
                 调用方应把它视为「无需同步」而不是失败。
        """
        if not chunk_ids:
            return {"updated": 0, "missing": []}

        client = get_qdrant_client()
        payloads = self._retrieve_payloads(client, chunk_ids)

        missing = [cid for cid in chunk_ids if cid not in payloads]
        points_to_update: list = []
        merged_metadata: dict = {}

        for chunk_id, payload in payloads.items():
            meta = dict(payload.get("metadata") or {})
            meta.update(flags)
            merged_metadata[chunk_id] = meta
            points_to_update.append(point_id_of(chunk_id))

        if points_to_update:
            # 逐个写回完整的 metadata：set_payload 支持按点覆盖顶层键，
            # 这里传的是**合并后的完整对象**，所以不会丢字段。
            for chunk_id in payloads:
                client.set_payload(
                    collection_name=QDRANT_COLLECTION,
                    payload={"metadata": merged_metadata[chunk_id]},
                    points=[point_id_of(chunk_id)],
                )
            logger.info(
                f"[§38] 已更新 {len(points_to_update)} 个点的 metadata: {flags}"
            )

        if missing:
            logger.info(f"[§38] 向量库无对应的点（跳过）: {missing[:5]}...")

        return {"updated": len(points_to_update), "missing": missing}

    def upsert_chunk_point(self, chunk_id: str, content: str, metadata: dict) -> bool:
        """重写单个 chunk 的正文与向量（正文被编辑后调用）。

        点 ID 复用 `point_id_of(chunk_id)`：**绝不能换 id**。
        换 id 等于「旧点还在 + 新点又建一个」，同一段内容会被召回两次，
        而且 `delete_by_doc_id` 之外的任何按 chunk_id 的操作都会失配。

        :return: True=已写入；False=该 chunk 本来就不在向量库（父块不向量化），
                 此时只需改 MySQL，**不能凭空创建点** ——
                 否则父块会开始参与召回，父子检索的语义当场混乱。
        """
        client = get_qdrant_client()
        existing = client.retrieve(
            collection_name=QDRANT_COLLECTION,
            ids=[point_id_of(chunk_id)],
            with_payload=True,
            with_vectors=False,
        )
        if not existing:
            logger.info(f"[§38] chunk 不在向量库，跳过向量更新: {chunk_id}")
            return False

        is_parent = bool(metadata.get("is_parent"))
        embeddings = DashScopeEmbedding(api_key=self.api_key)
        # 必须用 document 侧口径（text_type="document"）：
        # 入库时用的是它，查询侧才是 "query"。两边混用会破坏非对称检索的收益
        # （文档向量和查询向量不在同一分布上，召回质量下降且不报错）。
        dense, sparse = embeddings.embed_documents_with_sparse([content])[0]

        client.upsert(
            collection_name=QDRANT_COLLECTION,
            points=[
                PointStruct(
                    id=point_id_of(chunk_id),
                    vector={
                        "": dense,
                        # 父块即使被重新写入，稀疏向量也必须留空（§34）
                        SPARSE_VECTOR_NAME: (
                            SparseVector(indices=[], values=[])
                            if is_parent
                            else sparse
                        ),
                    },
                    payload={"page_content": content, "metadata": metadata},
                )
            ],
        )
        logger.info(f"[§38] 已重写向量点: {chunk_id}（{len(content)} 字）")
        return True

    def delete_chunk_points(self, chunk_ids: list[str]) -> int:
        """按 chunk_id 删除向量点，返回实际删除数。

        用 point id 精确删除，不用 payload 过滤：
        过滤是「按条件扫」，id 是「按位置删」，后者不会因为
        metadata 字段缺失/拼错而静默删空。
        """
        if not chunk_ids:
            return 0
        client = get_qdrant_client()
        ids = [point_id_of(cid) for cid in chunk_ids]
        existing = client.retrieve(
            collection_name=QDRANT_COLLECTION, ids=ids, with_payload=False
        )
        if not existing:
            return 0
        existing_ids = [record.id for record in existing]
        client.delete(
            collection_name=QDRANT_COLLECTION,
            points_selector=PointIdsList(points=existing_ids),
        )
        logger.info(f"[§38] 已删除 {len(existing_ids)} 个向量点")
        return len(existing_ids)

