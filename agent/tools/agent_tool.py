"""
Agent 工具统一定义（2026-09-17 收敛）

将 agent 可调用的工具收敛到本文件，按类别以类组织：

- ``DbToolExecutor``（数据库类工具）：list_tables / query_data / insert_data / update_data / delete_data
- ``KnowledgeToolExecutor``（知识库类工具）：search_knowledge
- ``ClarifyTool``（追问类工具，@tool）：ask_user（批量追问 / 取消路径）
- ``ToolSpec`` / ``REGISTRY``（工具元数据注册表）

安全基线（设计文档 §5.5、§11）：
- 数据库工具白名单 + 参数化 + LIMIT + 超时保护，写操作二次确认（user_intent_quote）；
- 知识库检索只读、权限由服务端注入 username、k clamp 与上下文长度截断；
- 追问工具依赖 langgraph interrupt（需 checkpointer），仅审批模式绑定。

原文件 db_tools.py / knowledge_tool.py / registry.py / tools/clarify_tool.py
保留为薄封装（re-export），保证既有引用零改动。
"""
import asyncio
import functools
import inspect
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Annotated, Any, Dict, List, Optional

from pydantic import BeforeValidator, ValidationInfo
from sqlalchemy import text

from langchain_core.tools import ToolException, tool
from langgraph.types import interrupt

from core.config import settings
from agent.observability import metrics

logger = logging.getLogger(__name__)


# =============================================================================
# 数据库类工具（原 agent/tools/db_tools.py）
# =============================================================================

# 合法列名（防止注入）：字母/下划线开头，仅含字母数字下划线
_COLUMN_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

# 敏感列：任何情况下禁止查询/写入
SENSITIVE_COLUMNS = {
    "password",
    "password_hash",
    "secret",
    "secret_key",
    "access_token",
    "refresh_token",
    "token",
    "api_key",
    "apikey",
    "private_key",
    "salt",
    "captcha_text",
}

# ---------------------------------------------------------
# 写操作二次确认（设计文档 §5.5.2）
# 写工具必填 user_intent_quote：模型必须从用户原话中引用
# 表达了写意图的片段，命中任一意图关键词才允许进入审批流程，
# 防止模型臆造写操作、误改客户数据。
# ---------------------------------------------------------

# 写意图关键词（命中任一即视为具备用户授权迹象，审查宽容）
WRITE_INTENT_KEYWORDS = (
    "更新", "修改", "改掉", "改动", "改", "删除", "删掉", "删去", "删",
    "新增", "插入", "添加", "增加", "写入", "变更", "替换", "调整",
    "设置", "设为", "改成", "改为", "改为,", "对齐", "纠正", "纠正为",
    "清空", "清除", "移除", "撤销", "重置", "恢复为", "更新为",
)

# 用户原话引用的最大长度（超长截断，防注入异常参数）
_MAX_INTENT_QUOTE_LENGTH = 200

# -----------------------------------------------------------------------------
# §25 P1：聚合函数白名单
#
# 只有这 5 个函数会被拼进 SQL，且**函数名来自本常量、列名经 `_assert_column_name`
# 校验、值一律参数化**，模型无法注入任意 SQL。JOIN / 子查询 / 任意表达式一律不开：
# 开了就等于把 SQL 能力交给了模型，白名单与审计口径都会被绕过。
# -----------------------------------------------------------------------------
AGGREGATE_FUNCS = ("count", "sum", "avg", "min", "max")


def _audited(fn):
    """
    §25 P2-1：把**被拒绝的**工具调用也写进审计。

    原实现的 `_record_call` 只在**成功路径**上调用，于是「表名不在白名单」
    「列名非法」「参数类型不对」「缺 user_intent_quote」这类被拒绝的调用
    **既不落审计、也不进指标、还没有 SQL 可查** —— 在日志里完全隐形。

    这正是 trace=0e7fc2dd93554f24 里 24 次 LLM 调用只有 4 条工具痕迹的原因：
    其余 20 次全部消耗在「调用 → 被拒 → 回灌 → 换参数再调用」的循环里，
    而排查时看不到任何一条记录。

    装饰器形态是刻意选的：校验逻辑散落在各工具方法内部，逐个方法包 try/except
    既重复又容易漏；统一包一层后，任何一个工具方法抛异常都会留痕。

    只记录**脱敏**信息（参数结构与错误类型），不落参数值与完整堆栈。
    """
    param_names = [
        n for n in inspect.signature(fn).parameters if n != "self"
    ]

    @functools.wraps(fn)
    async def wrapper(self, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        try:
            return await fn(self, *args, **kwargs)
        except Exception as e:
            # 守卫：审计本身绝不能改变工具的行为或掩盖原始异常
            try:
                if not getattr(settings, "agent_tool_error_audit_enabled", True):
                    raise  # 开关关闭 → 回到「只有成功调用才留痕」的旧行为
                bound: Dict[str, Any] = {}
                for idx, value in enumerate(args):
                    if idx < len(param_names):
                        bound[param_names[idx]] = value
                bound.update(kwargs)
                self._record_error_call(
                    fn.__name__,
                    bound,
                    e,
                    int((time.perf_counter() - start) * 1000),
                )
            except Exception:  # pragma: no cover - 审计失败静默降级
                pass
            raise

    return wrapper


class DbToolError(ToolException):
    """
    数据库工具执行错误（安全拦截 / 参数非法）。

    继承 langchain_core 的 ToolException：工具框架层默认只把 ToolException
    视为"业务可恢复错误"，配合 create_agent 工具绑定的 handle_tool_error
    可将异常转为 ToolMessage 送回 Agent 循环（模型可自我纠正），
    而非直接中断整个 Agent 循环。

    参数/业务可恢复错误**不计入熔断**（设计文档 §7.7.2），重试即可。
    """


class DbToolSystemError(DbToolError):
    """
    数据库工具系统级故障（超时 / 底层执行失败 / 连接异常）。

    与 DbToolError 的区别（熔断触发口径）：
    - DbToolError：参数/业务错误，可重试修正，**不触发熔断**；
    - DbToolSystemError：工具运行环境故障，**触发熔断**（连续失败/失败率超阈值），
      恢复由定时探测任务用失败时沉淀的入参重放验证（设计文档 §7.7）。

    继承 DbToolError 以保持 ToolException 语义（仍可转为 ToolMessage 送回 Agent 循环）。
    """


# =============================================================================
# §30：对象 / 数组型工具参数必须在 **schema 校验层** 容错
# =============================================================================
#
# 生产 trace=324c3282c3a243ba / b83aab5edf7a409b（2026-10-15 17:03）：
#   用户「给我把这个用户进行逻辑删除」→ 模型发出
#   `update_data(table='user', filters='{"id": 1, "username": "dada"}', values={'deleted': 1})`
#   —— `filters` 是 **JSON 字符串**（不是对象）→ HITL 中断 → 用户**批准** →
#   工具执行时报 `filters: Input should be a valid dictionary`（pydantic 参数校验）
#   → **写操作从未执行**（`user` 表一条 UPDATE 都没有）→ 模型读到错误后**重新规划**、
#   又发一次同样的写操作 → 新的审批中断 → `approval_service` 的 F3.1/F3.7 判
#   「审批决策未生效」→ `task_execution.status=failed`。
#   用户视角：**审批通过了，却什么都没发生**。
#
# 根因：§20 F3.6 的 `_coerce_json_object` 容错只写在**执行体内部**
#   （`_validate_filters` / `_validate_values`），而 `StructuredTool.from_function`
#   会依据函数**签名**推断 pydantic `args_schema`，并在 `BaseTool._parse_input`
#   阶段先做一次参数校验 —— 字符串形式的 `filters` **在校验阶段就被拒**，
#   根本进不到执行体：那段容错对该形态是**不可达代码**。
#
# 修法（把容错**前移**到 schema 层，而不是再加一条提示词）：
#   用 `Annotated[..., BeforeValidator(...)]` 声明对象 / 数组型参数，
#   让 pydantic 在**判类型之前**先跑归一化：
#     - 模型给 JSON 字符串（`'{"id": 1}'`）→ 还原成对象后**通过校验**；
#     - 模型给逗号串（`columns='id, username'`）或 JSON 数组串 → 切成字符串数组；
#     - 无法解析 → 抛 `ValueError`，附**可操作的中文提示**（而非裸 pydantic 文案），
#       由 langgraph `tool_node` 转成 ToolMessage 回灌模型
#       （`TOOL_INVOCATION_ERROR_TEMPLATE`，见 `langgraph/prebuilt/tool_node.py`）。
#
# 为什么不采用另两种做法：
#   - 显式传 `args_schema`：需要手抄全部签名 → 与真实签名漂移（项目已踩过同类坑）；
#   - 只在提示词里强调「filters 必须是对象」：**C1 提示词治不住就上机制** ——
#     模型"偶尔"给字符串是能力问题，必须由代码兜底。
#
# 不动模型可见的 schema：`filters` 仍是 object、`columns` 仍是 array，
# 不引入提示词漂移；容错只发生在**校验层**（`BeforeValidator` 不改变 JSON Schema）。
#
# 回归：`scripts/smoke_tool_arg_coercion.py`
#   A 组 schema 不变量 / 归一化行为 / 不可解析时的文案
#   B 组 端到端：**批准后写操作真的执行**，且不再拖出冗余中断。
# =============================================================================


def _coerce_json_object_value(value: Any, *, field: str) -> Dict[str, Any]:
    """
    §20 F3.6 / §30：把「模型偶尔给成 JSON 字符串」的字段宽容地还原成 dict。

    生产实测（trace=00b0b22f2b0446b7 + trace=324c3282c3a243ba）：模型把
    `filters` 传成 `'{"username": "testuser99"}'`（**字符串**）而不是对象，
    而工具签名声明的是 `Dict`。

    本函数是**唯一实现**，两个调用点共用：
      - 执行体内：`DbToolExecutor._validate_filters` / `_validate_values`；
      - 校验层：模块级 `_coerce_object_arg`（§30 的 `BeforeValidator`）。

    容忍三类输入：
    - 已是 dict → 原样返回；
    - JSON 字符串（如 `'{"a": 1}'`，含被双重编码的 `'"{\\"a\\": 1}"'`）→ 解析；
    - 空串 / `"{}"` / `None` → 返回空 dict，交由调用方按「必填」判定。

    :param value: 待还原的值
    :param field: 字段名（用于错误文案）
    :return: 解析后的 dict
    :raises DbToolError: 是字符串但无法解析成 JSON 对象
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        raw = value.strip()
        if not raw or raw in ("{}", "null", "None"):
            return {}
        # 最多解两层：应对 `'"{\\"a\\": 1}"'` 这类双重编码
        for _ in range(2):
            try:
                parsed = json.loads(raw)
            except (ValueError, TypeError):
                break
            if isinstance(parsed, dict):
                logger.info(
                    f"[DbTool] {field} 由 JSON 字符串还原为对象（模型格式容错）"
                )
                metrics.incr("agent.tool.json_coerce.applied")
                return parsed
            if isinstance(parsed, str) and parsed.strip() != raw:
                raw = parsed.strip()
                continue
            break
        raise DbToolError(
            f"{field} 必须是对象（如 {{\"列名\": \"值\"}}），"
            f"收到的是无法解析的字符串：{value[:80]}"
        )
    raise DbToolError(f"{field} 必须为对象，收到 {type(value).__name__}")


def _coerce_object_arg(value: Any, info: ValidationInfo) -> Any:
    """
    §30：**对象型**参数的 schema 层容错（pydantic `BeforeValidator`）。

    非字符串原样放行（交给 pydantic 按类型判定）；字符串走
    `_coerce_json_object_value` 还原。无法解析时抛 `ValueError` ——
    pydantic 会把它包成 `Value error, <中文提示>`，langgraph 的 tool_node
    再把整条校验错误作为 ToolMessage 回灌模型，模型能据此**换正确格式重试**
    （而不是像裸 pydantic 文案那样只会「Input should be a valid dictionary」）。

    :param value: 模型给的原始参数值
    :param info: pydantic `ValidationInfo`（用于错误文案带上字段名）
    :return: dict（或原样非字符串值）
    :raises ValueError: 字符串无法还原为 JSON 对象
    """
    if not isinstance(value, str):
        return value
    field = getattr(info, "field_name", None) or "该参数"
    try:
        return _coerce_json_object_value(value, field=field)
    except DbToolError as e:
        raise ValueError(str(e)) from None


def _coerce_string_list_arg(value: Any, info: ValidationInfo) -> Any:
    """
    §30：**字符串数组型**参数的 schema 层容错（pydantic `BeforeValidator`）。

    容忍三种形态（与 `aggregate_data` 里 `group_by` 的历史容错口径一致）：
      - 已经是 list → 原样（元素转字符串）；
      - JSON 数组字符串（`'["id"]'`，含双重编码）→ 解析；
      - 逗号串（`'id, username'`）→ 按逗号切分、去空白、丢空项。
    空串 / 全空白 → `[]`（等价于「未指定」，避免把「没填」变成校验错误）。

    :param value: 模型给的原始参数值
    :param info: pydantic `ValidationInfo`（保留形参，便于未来扩展文案）
    :return: list[str]（或原样非字符串值）
    """
    _ = info  # 文案扩展预留
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        for _ in range(2):
            try:
                parsed = json.loads(raw)
            except (ValueError, TypeError):
                break
            if isinstance(parsed, list):
                return [str(item) for item in parsed if str(item or "").strip()]
            if isinstance(parsed, str) and parsed.strip() != raw:
                raw = parsed.strip()
                continue
            break
        return [part.strip() for part in raw.split(",") if part.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item or "").strip()]
    return value


# 参数类型别名（§30）：声明在模块级，便于 `get_type_hints` 解析。
# 语义：`JsonObjectArg` = 必填对象；`OptionalJsonObjectArg` = 可空对象；
#       `JsonStringListArg` = 必填字符串数组；`OptionalJsonStringListArg` = 可空字符串数组。
JsonObjectArg = Annotated[Dict[str, Any], BeforeValidator(_coerce_object_arg)]
OptionalJsonObjectArg = Annotated[
    Optional[Dict[str, Any]], BeforeValidator(_coerce_object_arg)
]
JsonStringListArg = Annotated[List[str], BeforeValidator(_coerce_string_list_arg)]
OptionalJsonStringListArg = Annotated[
    Optional[List[str]], BeforeValidator(_coerce_string_list_arg)
]


class DbToolExecutor:
    """数据库工具执行器：白名单 + 参数化 + LIMIT + 超时保护"""

    # §20 F3.4b：逻辑删除标记列的**候选集**（按优先级）。
    # 不再假设全库都叫 is_deleted —— 现实里 `deleted` / `del_flag` 都很常见。
    # 顺序即优先级：越靠前越可能是本项目约定。
    DELETE_FLAG_COLUMN_CANDIDATES: tuple = (
        "deleted", "is_deleted", "delete_flag", "del_flag", "is_del", "deleted_flag",
    )

    def __init__(self, session):
        """
        :param session: SQLAlchemy AsyncSession（来自图运行配置 configurable.db）
        """
        self._session = session
        self._allowed_tables = set(settings.agent_db_allowed_table_list)
        self._max_rows = settings.agent_query_max_rows
        self._timeout = settings.agent_task_timeout_seconds
        # 审计记录：每次工具调用的脱敏摘要（供 T2-5 落库）
        self.tool_calls: List[dict] = []

    # =========================================================================
    # 安全校验
    # =========================================================================

    def _assert_table_allowed(self, table: str) -> None:
        """
        表白名单校验：非法或越权表直接拒绝。

        §17.4 加固：增加**保守的单复数归一**。

        背景：白名单是单数 `user`，而模型按英文习惯常生成复数 `users`。原实现做
        精确集合匹配 → 抛错 → 错误作为 ToolMessage 回灌模型 → 模型自我纠错重来，
        实测一次误判要多付约 9.8s 的 LLM 往返。

        归一策略（严格保守）：
        - 仅当 `table` 去掉/补上末尾 `s` 后**唯一命中**白名单时才接受；
        - 若白名单里同时存在 `user` 与 `users`（或有多个候选）→ 视为歧义，拒绝；
        - 归一后的表名通过 `_resolve_table` 返回，**调用方必须使用返回值**，
          确保后续 SQL 用的是白名单里的真实表名而非模型给的猜测。

        注意：本方法只做读取校验，不改写传入的表名以免调用方拿到未归一的字符串。
        实际取用请走 `_resolve_table`。
        """
        if table and table in self._allowed_tables:
            return
        if settings.agent_db_table_name_fuzzy and table:
            resolved = self._normalize_table(table)
            if resolved is not None:
                logger.info(
                    f"[DbTool] 表名保守归一生效: {table!r} -> {resolved!r}"
                )
                metrics.incr("agent.tool.table_norm.applied")
                return
        raise DbToolError(
            f"表 {table!r} 不在授权白名单内，拒绝访问。"
            f"当前可用表：{', '.join(sorted(self._allowed_tables))}"
        )

    def _normalize_table(self, table: str) -> Optional[str]:
        """
        保守归一（大小写 + 单复数）：仅当候选**唯一命中**白名单时返回，否则 None。

        模型可能给出的大小写/复数变体：`USER` / `Users` / `users` / `conversations`。
        候选集 = { 原名, 去尾 s, 去尾 es, 补 s }，全部小写化后与白名单求交；
        命中 **恰好 1 个** 才接受，多解一律视为歧义（宁拒绝、不猜）。
        """
        candidates = set()
        low = table.lower()
        candidates.add(low)
        if low.endswith("es") and len(low) > 2:
            candidates.add(low[:-2])
        if low.endswith("s") and len(low) > 1:
            candidates.add(low[:-1])
        else:
            candidates.add(low + "s")
        hits = candidates & self._allowed_tables
        if len(hits) == 1:
            return next(iter(hits))
        if len(hits) > 1:
            logger.warning(
                f"[DbTool] 表名 {table!r} 归一存在歧义（候选 {sorted(hits)}），拒绝访问"
            )
        return None

    def resolve_table(self, table: str) -> str:
        """
        校验并返回**可直接用于 SQL 的实际表名**（归一后）。

        §17.4：调用方一律用本方法的返回值拼 SQL，避免「校验通过但用的是模型猜测名」。
        """
        self._assert_table_allowed(table)
        if table in self._allowed_tables:
            return table
        resolved = self._normalize_table(table)
        return resolved if resolved is not None else table

    @staticmethod
    def _assert_column_name(column: str) -> None:
        """列名校验：非法格式或敏感列拒绝。"""
        if not _COLUMN_NAME_RE.match(column):
            raise DbToolError(f"列名 {column!r} 非法（仅允许字母/数字/下划线）")
        if column.lower() in SENSITIVE_COLUMNS:
            raise DbToolError(f"列 {column!r} 为敏感字段，禁止访问")

    @classmethod
    def _assert_columns(cls, columns: Optional[List[str]]) -> None:
        """批量列名校验（None 表示全列，仅用于查询）。"""
        if columns:
            for col in columns:
                cls._assert_column_name(col)

    @staticmethod
    def _coerce_json_object(value: Any, *, field: str) -> Dict[str, Any]:
        """
        兼容入口：实现在模块级 `_coerce_json_object_value`（§20 F3.6 / §30）。

        保留本静态方法是为了既有调用点（`_validate_filters` / `_validate_values` /
        `scripts/smoke_final_integration.py`）零改动。
        """
        return _coerce_json_object_value(value, field=field)

    @staticmethod
    def _validate_filters(filters: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """过滤条件校验：必须是字典，键为合法列名，值不做额外限制（参数化）。"""
        filters = DbToolExecutor._coerce_json_object(filters, field="过滤条件")
        for key in filters:
            DbToolExecutor._assert_column_name(str(key))
        return filters

    @staticmethod
    def _validate_values(values: Dict[str, Any]) -> Dict[str, Any]:
        """写入值校验：非空字典，键为合法列名（§20 F3.6：同样容忍 JSON 字符串）。"""
        values = DbToolExecutor._coerce_json_object(values, field="写入值")
        if not values:
            raise DbToolError("写入值必须为非空对象")
        for key in values:
            DbToolExecutor._assert_column_name(str(key))
        return values

    @classmethod
    def _assert_intent_quote(cls, quote: str) -> str:
        """
        写操作二次确认：校验模型从用户原话中引用的写意图片段。

        缺失/为空直接拒绝；超长截断；未命中写意图关键词视为
        缺少用户明确授权迹象，拒绝并引导模型反问用户（设计文档 §5.5.2）。

        :param quote: 用户原话中表达该写操作意图的片段
        :return: 规范化后的 quote（去空白 + 截断）
        :raises DbToolError: 缺少引用或不具备写意图
        """
        if not isinstance(quote, str) or not quote.strip():
            raise DbToolError(
                "写操作缺少 user_intent_quote（用户原话中表达该操作意图的片段）。"
                "请勿直接执行，先向用户确认是否确实要执行此写操作。"
            )
        quote = quote.strip()[:_MAX_INTENT_QUOTE_LENGTH]
        if not any(kw in quote for kw in WRITE_INTENT_KEYWORDS):
            raise DbToolError(
                f"user_intent_quote={quote!r} 未包含明确的写操作意图（如更新/修改/删除/新增）。"
                "请勿直接执行，先与用户核对要执行的具体变更内容。"
            )
        return quote

    # =========================================================================
    # 执行辅助
    # =========================================================================

    async def _run(self, stmt, params: Dict[str, Any]) -> Any:
        """带超时保护的语句执行。"""
        try:
            return await asyncio.wait_for(
                self._session.execute(stmt, params), timeout=self._timeout
            )
        except asyncio.TimeoutError:
            raise DbToolSystemError(f"数据库操作超时（>{self._timeout}s）")

    @staticmethod
    def _elapsed(start: float) -> int:
        return int((time.perf_counter() - start) * 1000)

    @staticmethod
    def _safe_error(msg: str, exc: Exception) -> str:
        """
        构造脱敏的简短错误消息：仅保留错误类别（MySQL 错误码前缀），
        不暴露完整 SQL、参数值或堆栈（设计文档 §11）。
        """
        detail = str(exc).strip()
        # 截取首行，保留形如 (1364, "...") 的错误码与一句话说明
        line = detail.splitlines()[0] if detail else "未知数据库错误"
        return f"{msg}: {line[:160]}"

    def _record_call(self, name: str, params: Dict[str, Any], result: dict,
                     elapsed_ms: int) -> None:
        """
        记录一次工具调用的脱敏摘要（审计用）。

        参数只保留非敏感的结构信息（表名/行数/耗时），不记录完整参数值与结果内容。
        """
        self.tool_calls.append({
            "tool": name,
            "params_summary": {
                k: (f"<{len(v)} 项>" if isinstance(v, (list, dict)) else str(v)[:32])
                for k, v in params.items()
            },
            "result_summary": {
                k: v for k, v in result.items()
                if k in ("ok", "row_count", "affected_rows", "elapsed_ms")
            },
            "elapsed_ms": elapsed_ms,
        })

    def _record_error_call(
        self,
        name: str,
        params: Dict[str, Any],
        exc: Exception,
        elapsed_ms: int,
    ) -> None:
        """
        §25 P2-1：记录一次**被拒绝/失败**的工具调用（审计留痕 + 指标）。

        与 `_record_call` 的区别：
        - `ok=False`，因此 `_successful_writes` 等「成功判据」不会误把它算成写成功；
        - 额外记录 `error_type`，用于区分「参数/白名单类」（模型可纠正，不必熔断）
          与「系统类」（DbToolSystemError，需熔断）—— 排障时一眼可辨。

        字段口径与成功记录保持一致（`tool` / `params_summary` / `result_summary`），
        避免审计侧出现两套字段名（项目踩过的坑：按 `name` 取 → 命中 0 条）。
        """
        self.tool_calls.append({
            "tool": name,
            "params_summary": {
                k: (f"<{len(v)} 项>" if isinstance(v, (list, dict)) else str(v)[:32])
                for k, v in params.items()
            },
            "result_summary": {
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc)[:160],
            },
            "elapsed_ms": elapsed_ms,
        })
        metrics.incr(f"agent.tool.{name}.rejected")

    # =========================================================================
    # 只读工具
    # =========================================================================

    @_audited
    async def list_tables(self) -> dict:
        """列出授权白名单内的表清单。"""
        start = time.perf_counter()
        result = {
            "ok": True,
            "data": sorted(self._allowed_tables),
            "row_count": len(self._allowed_tables),
            "elapsed_ms": self._elapsed(start),
        }
        self._record_call("list_tables", {}, result, result["elapsed_ms"])
        return result

    @_audited
    async def query_data(
        self,
        table: str,
        columns: OptionalJsonStringListArg = None,
        filters: OptionalJsonObjectArg = None,
        limit: Optional[int] = None,
    ) -> dict:
        """
        按条件查询数据（参数化 + LIMIT 强制）。

        :param table: 表名（白名单内）
        :param columns: 查询列，None 表示全列（自动排除敏感列）
        :param filters: 等值过滤条件 {col: value}
        :param limit: 最大行数（默认 AGENT_QUERY_MAX_ROWS）
        """
        start = time.perf_counter()
        # §17.4：用归一后的真实表名，避免「校验通过但 SQL 仍用模型猜测名」
        table = self.resolve_table(table)
        self._assert_columns(columns)
        filters = self._validate_filters(filters)
        limit = min(int(limit or self._max_rows), self._max_rows)

        # 列选择：显式列 / 全列（排除敏感列）
        if columns:
            select_cols = ", ".join(f"`{c}`" for c in columns)
        else:
            cols = await self._fetch_columns(table)
            safe_cols = [c for c in cols if c.lower() not in SENSITIVE_COLUMNS]
            select_cols = ", ".join(f"`{c}`" for c in safe_cols)

        where_sql, params = self._build_where(filters)
        params["__limit__"] = limit
        stmt = text(f"SELECT {select_cols} FROM `{table}`{where_sql} LIMIT :__limit__")

        try:
            result = await self._run(stmt, params)
            rows = [dict(row) for row in result.mappings().all()]
        except DbToolError:
            raise
        except Exception as e:
            raise DbToolSystemError(self._safe_error("查询失败", e))

        logger.info(
            f"[DbTool-query] table={table} rows={len(rows)} elapsed={self._elapsed(start)}ms"
        )
        result = {
            "ok": True,
            "data": rows,
            "row_count": len(rows),
            "elapsed_ms": self._elapsed(start),
        }
        self._record_call(
            "query_data",
            {"table": table, "columns": columns, "limit": limit},
            result,
            result["elapsed_ms"],
        )
        return result

    @_audited
    async def aggregate_data(
        self,
        table: str,
        agg: str = "count",
        column: Optional[str] = None,
        group_by: OptionalJsonStringListArg = None,
        filters: OptionalJsonObjectArg = None,
        limit: Optional[int] = None,
    ) -> dict:
        """
        §25 P1：聚合统计（count / sum / avg / min / max，支持分组与等值过滤）。

        为什么必须新增这个工具：生产 trace=0e7fc2dd93554f24 里用户问
        「统计用户 dada 有多少条消息会话」，而 `query_data` **只能拉明细**
        （等值过滤 + LIMIT 50）。模型于是陷入两难：要么拉 50 条明细后自己数
        （数出来是错的，且上限 50），要么反复换参数重试 —— 24 次 LLM 调用
        就是这么烧掉的。**工具能力缺失是根因，提示词与预算只是止血。**

        安全口径与 `query_data` 完全一致：表名走白名单归一、列名走
        `_assert_column_name`、函数名的取值来自模块常量、过滤值一律参数化。
        **不接受任何原始 SQL 片段。**

        :param table: 表名（白名单内）
        :param agg: 聚合函数，取值 count/sum/avg/min/max（默认 count）
        :param column: 聚合列；count 时可省略（COUNT(*)），其余必填
        :param group_by: 分组列（可传字符串或列名数组），None 表示不分组
        :param filters: 等值过滤条件 {col: value}
        :param limit: 分组结果最大行数（默认 agent_query_max_rows）
        """
        start = time.perf_counter()
        # §17.4：用归一后的真实表名（模型常把 `user` 猜成 `users`）
        table = self.resolve_table(table)

        agg_norm = str(agg or "count").strip().lower()
        if agg_norm not in AGGREGATE_FUNCS:
            raise DbToolError(
                f"不支持的聚合函数 {agg!r}，仅支持：{', '.join(AGGREGATE_FUNCS)}"
            )
        if agg_norm != "count" and not (column or "").strip():
            raise DbToolError(
                f"聚合函数 {agg_norm} 必须指定 column（统计列）；"
                f"若只需统计行数请用 agg='count'"
            )
        if column:
            self._assert_columns([column])

        # 分组列：模型可能给字符串，也可能是数组 —— 两种都收，但都过列名校验
        raw_group = group_by or []
        if isinstance(raw_group, str):
            raw_group = [raw_group]
        gb_cols = [str(c) for c in raw_group if str(c or "").strip()]
        self._assert_columns(gb_cols)

        filters = self._validate_filters(filters)
        limit = min(int(limit or self._max_rows), self._max_rows)

        # 聚合表达式：函数名来自白名单常量，列名已校验 —— 无注入面
        if agg_norm == "count" and not column:
            agg_expr = "COUNT(*)"
        else:
            agg_expr = f"{agg_norm.upper()}(`{column}`)"

        where_sql, params = self._build_where(filters)
        params["__limit__"] = limit

        if gb_cols:
            gb_sql = ", ".join(f"`{c}`" for c in gb_cols)
            select_sql = f"{gb_sql}, {agg_expr} AS `agg_value`"
            group_sql = f" GROUP BY {gb_sql}"
            # 分组场景按聚合值降序，让「最多 / 最大」这类诉求直接落在首行
            order_sql = " ORDER BY `agg_value` DESC"
        else:
            select_sql = f"{agg_expr} AS `agg_value`"
            group_sql = ""
            order_sql = ""

        stmt = text(
            f"SELECT {select_sql} FROM `{table}`"
            f"{where_sql}{group_sql}{order_sql} LIMIT :__limit__"
        )

        try:
            result = await self._run(stmt, params)
            rows = [dict(row) for row in result.mappings().all()]
        except DbToolError:
            raise
        except Exception as e:
            raise DbToolSystemError(self._safe_error("聚合查询失败", e))

        logger.info(
            f"[DbTool-aggregate] table={table} agg={agg_norm} groups={len(gb_cols)} "
            f"rows={len(rows)} elapsed={self._elapsed(start)}ms"
        )
        result = {
            "ok": True,
            "agg": agg_norm,
            "data": rows,
            "row_count": len(rows),
            "elapsed_ms": self._elapsed(start),
        }
        self._record_call(
            "aggregate_data",
            {"table": table, "agg": agg_norm, "column": column, "group_by": gb_cols},
            result,
            result["elapsed_ms"],
        )
        return result

    async def _fetch_columns(self, table: str) -> List[str]:
        """读取表的真实列名（用于全列查询时排除敏感列）。"""
        try:
            result = await self._run(text("SHOW COLUMNS FROM `%s`" % table), {})
            return [row["Field"] for row in result.mappings().all()]
        except Exception:
            return []

    @staticmethod
    def _build_where(filters: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
        """构造 WHERE 子句（参数化，防止注入）。"""
        if not filters:
            return "", {}
        clauses = []
        params = {}
        for idx, (col, val) in enumerate(filters.items()):
            key = f"__w{idx}__"
            clauses.append(f"`{col}` = :{key}")
            params[key] = val
        return " WHERE " + " AND ".join(clauses), params

    # =========================================================================
    # 写工具
    # =========================================================================

    @_audited
    async def insert_data(
        self, table: str, values: JsonObjectArg, user_intent_quote: str
    ) -> dict:
        """
        插入单条数据（写操作二次确认：必须引用用户原话中的插入意图）。

        :param table: 表名（白名单内）
        :param values: 写入值 {col: value}
        :param user_intent_quote: 用户原话中表达"插入/新增"意图的片段
        """
        start = time.perf_counter()
        # §17.4：用归一后的真实表名
        table = self.resolve_table(table)
        values = self._validate_values(values)
        quote = self._assert_intent_quote(user_intent_quote)

        cols = ", ".join(f"`{c}`" for c in values)
        placeholders = ", ".join(f":__v{i}__" for i in range(len(values)))
        params = {f"__v{i}__": v for i, v in enumerate(values.values())}
        stmt = text(f"INSERT INTO `{table}` ({cols}) VALUES ({placeholders})")

        try:
            result = await self._run(stmt, params)
            await self._session.commit()
        except DbToolError:
            raise
        except Exception as e:
            raise DbToolSystemError(self._safe_error("插入失败", e))

        logger.info(
            f"[DbTool-insert] table={table} elapsed={self._elapsed(start)}ms"
        )
        result = {
            "ok": True,
            "affected_rows": result.rowcount,
            "elapsed_ms": self._elapsed(start),
        }
        self._record_call(
            "insert_data",
            {"table": table, "values": values, "user_intent_quote": quote},
            result,
            result["elapsed_ms"],
        )
        return result

    @_audited
    async def update_data(
        self,
        table: str,
        values: JsonObjectArg,
        user_intent_quote: str,
        filters: OptionalJsonObjectArg = None,
    ) -> dict:
        """
        按条件更新数据（必须携带过滤条件防止全表更新，且二次确认写意图）。

        :param table: 表名（白名单内）
        :param values: 写入值 {col: value}
        :param user_intent_quote: 用户原话中表达"更新/修改"意图的片段
        :param filters: 等值过滤条件 {col: value}，必填
        """
        start = time.perf_counter()
        # §17.4：用归一后的真实表名
        table = self.resolve_table(table)
        values = self._validate_values(values)
        filters = self._validate_filters(filters)
        quote = self._assert_intent_quote(user_intent_quote)
        if not filters:
            raise DbToolError("update_data 必须携带过滤条件，禁止全表更新")

        set_clauses = []
        params = {}
        for idx, (col, val) in enumerate(values.items()):
            key = f"__s{idx}__"
            set_clauses.append(f"`{col}` = :{key}")
            params[key] = val
        where_sql, where_params = self._build_where(filters)
        params.update(where_params)

        stmt = text(
            f"UPDATE `{table}` SET {', '.join(set_clauses)}{where_sql}"
        )
        try:
            result = await self._run(stmt, params)
            await self._session.commit()
        except DbToolError:
            raise
        except Exception as e:
            raise DbToolSystemError(self._safe_error("更新失败", e))

        logger.info(
            f"[DbTool-update] table={table} affected={result.rowcount} "
            f"elapsed={self._elapsed(start)}ms"
        )
        result = {
            "ok": True,
            "affected_rows": result.rowcount,
            "elapsed_ms": self._elapsed(start),
        }
        self._record_call(
            "update_data",
            {"table": table, "values": values, "user_intent_quote": quote},
            result,
            result["elapsed_ms"],
        )
        return result

    @_audited
    async def delete_data(
        self,
        table: str,
        user_intent_quote: str,
        filters: OptionalJsonObjectArg = None,
    ) -> dict:
        """
        按条件删除数据（必须携带过滤条件防止全表删除，且二次确认写意图）。

        §20 F3.4：删除策略可配置（`settings.agent_delete_mode`）。
        - `logical`（默认，用户答复「逻辑删除合理」）：改为
          `UPDATE ... SET <flag_col>=<flag_val>`，数据行保留，仅打删除标记。
          业务侧查询须自行过滤；此策略**不可逆地改变了 delete 的语义**，
          因此结果体中显式回传 `mode="logical"` 与标记列名，审计与前端
          都应能看出「这是标记删除，不是物理删除」。
        - `physical`：真删（改动前行为）。
        标记列不存在时**回落为物理删除**并记录 `fallback_reason`
        ——不静默改变语义（要么按配置标记，要么按老行为删，且必须留痕）。

        :param table: 表名（白名单内）
        :param user_intent_quote: 用户原话中表达"删除"意图的片段
        :param filters: 等值过滤条件 {col: value}，必填
        """
        start = time.perf_counter()
        # §17.4：用归一后的真实表名
        table = self.resolve_table(table)
        filters = self._validate_filters(filters)
        quote = self._assert_intent_quote(user_intent_quote)
        if not filters:
            raise DbToolError("delete_data 必须携带过滤条件，禁止全表删除")

        where_sql, params = self._build_where(filters)

        # ---- §20 F3.4 / F3.4b：删除策略判定 ----
        mode = str(getattr(settings, "agent_delete_mode", "physical") or "physical").lower()
        flag_val = getattr(settings, "agent_delete_flag_true_value", 1)
        fallback_reason = ""

        # F3.4b：标记列不再写死默认值，改为**按表探测候选列**。
        # 生产事故：默认值 `is_deleted` 与 `user` 表真实列名 `deleted` 不符
        # （SHOW COLUMNS 确认），导致逻辑删除静默回落物理删除。
        # 策略：显式配置优先；未配置（或配置的列不存在）时按候选集探测，
        # 命中即用；全部未命中才回落物理删除并留痕。
        flag_col = ""
        if mode == "logical":
            flag_col = await self._resolve_delete_flag_column(table)
            if not flag_col:
                fallback_reason = (
                    f"表 {table} 无任何候选删除标记列"
                    f"（{', '.join(self.DELETE_FLAG_COLUMN_CANDIDATES)}），已回落为物理删除"
                )
                logger.warning(f"[DbTool-delete] {fallback_reason}")
                metrics.incr("agent.tool.delete.fallback_physical")
                mode = "physical"

        if mode == "logical":
            stmt = text(
                f"UPDATE `{table}` SET `{flag_col}` = :__flag__{where_sql}"
            )
            params = {**params, "__flag__": flag_val}
        else:
            stmt = text(f"DELETE FROM `{table}`{where_sql}")

        try:
            result = await self._run(stmt, params)
            await self._session.commit()
        except DbToolError:
            raise
        except Exception as e:
            raise DbToolSystemError(self._safe_error("删除失败", e))

        logger.info(
            f"[DbTool-delete] table={table} mode={mode} affected={result.rowcount} "
            f"elapsed={self._elapsed(start)}ms"
            + (f" fallback={fallback_reason}" if fallback_reason else "")
        )
        result = {
            "ok": True,
            "affected_rows": result.rowcount,
            "elapsed_ms": self._elapsed(start),
            # 显式回传策略：审计/前端据此区分「标记删除」与「物理删除」
            "mode": mode,
            "flag_column": flag_col if mode == "logical" else None,
        }
        if fallback_reason:
            result["fallback_reason"] = fallback_reason
        self._record_call(
            "delete_data",
            {"table": table, "user_intent_quote": quote},
            result,
            result["elapsed_ms"],
        )
        return result

    async def _resolve_delete_flag_column(self, table: str) -> str:
        """
        §20 F3.4b：解析该表**真实存在**的删除标记列名。

        解析顺序（显式配置优先，探测兜底）：

        1. `settings.agent_delete_flag_column` —— 仅当它在该表**确实存在**时采用。
           注意：配置为空串表示「未显式配置」，此时直接跳到探测，
           不会因为「默认值恰好叫 is_deleted」而误判。
        2. 候选集 `DELETE_FLAG_COLUMN_CANDIDATES` 按序探测，命中即用。

        :param table: 表名（已归一）
        :return: 可用的标记列名；全部未命中返回空串（调用方据此回落）
        """
        try:
            cols = [str(c).strip().lower() for c in (await self._fetch_columns(table)) or []]
        except Exception as e:
            logger.warning(
                f"[DbTool-delete] 探测标记列失败，按无标记列处理: table={table} err={e}"
            )
            return ""

        configured = str(
            getattr(settings, "agent_delete_flag_column", "") or ""
        ).strip().lower()
        if configured:
            if configured in cols:
                return configured
            logger.warning(
                f"[DbTool-delete] 配置的标记列 {configured!r} 在表 {table} 不存在，"
                f"转入候选列探测"
            )
            metrics.incr("agent.tool.delete.flag_col_config_miss")

        for cand in self.DELETE_FLAG_COLUMN_CANDIDATES:
            if cand in cols:
                if cand != configured:
                    logger.info(
                        f"[DbTool-delete] 按候选集命中标记列: table={table} col={cand}"
                    )
                    metrics.incr("agent.tool.delete.flag_col_probed")
                return cand
        return ""


# =============================================================================
# 知识库类工具（原 agent/tools/knowledge_tool.py）
# =============================================================================

# 检索条数上限（模型可传 k，超限 clamp）
MAX_K = 10
# 默认检索条数（与 knowledge 节点 RETRIEVE_TOP_K 一致）
DEFAULT_K = 4
# 单文档最大返回字数
DOC_CONTENT_LIMIT = 800
# 总格式化上下文最大字符数
TOTAL_CONTEXT_LIMIT = 4000


class KnowledgeToolExecutor:
    """知识库检索执行器：为任务 Agent 提供检索文档的工具能力。"""

    def __init__(self, session, username: Optional[str] = None):
        """
        :param session: SQLAlchemy AsyncSession（来自图运行配置 configurable.db）
        :param username: 当前登录用户名（服务端注入，用于知识库权限过滤）
        """
        self._username = username
        self._ks: Optional[Any] = None
        if session is not None:
            from agent.knowledge_service import KnowledgeService
            self._ks = KnowledgeService(db_session=session)
        # 审计记录：结构与 DbToolExecutor 对齐，供任务节点合并落库
        self.tool_calls: List[dict] = []

    # =========================================================================
    # 只读检索工具
    # =========================================================================

    async def search_knowledge(self, query: str, k: int = DEFAULT_K) -> dict:
        """
        检索知识库文档，返回格式化并截断后的上下文文本。

        模型可指定 k（clamp 到 [1, MAX_K]）；username 由构造时注入，
        不随工具参数传递，保证权限边界不可被模型绕过。

        :param query: 检索问题（知识库语义搜索）
        :param k: 返回文档数量（1~10，默认 4）
        :return: {"ok", "context", "docs_count", "truncated", "elapsed_ms"}
        """
        start = time.perf_counter()

        # 参数校验与钳制
        if not isinstance(query, str) or not query.strip():
            raise DbToolError("search_knowledge 的 query 参数必须为非空字符串")
        query = query.strip()
        k = min(max(int(k or DEFAULT_K), 1), MAX_K)

        if self._ks is None:
            return {"ok": False, "context": "", "docs_count": 0,
                    "truncated": False, "elapsed_ms": self._elapsed(start)}

        # 检索（同 knowledge 节点：稠密+稀疏一次生成，权限复用注入的 username）
        embedding, sparse = await self._ks.compute_embedding_with_sparse(query)
        docs, _ = await self._ks.retrieve(
            query, self._username, embedding, sparse=sparse, k=k,
        )

        context, truncated = self._build_truncated_context(docs)
        result = {
            "ok": True,
            "context": context,
            "docs_count": len(docs),
            "truncated": truncated,
            "elapsed_ms": self._elapsed(start),
        }
        self._record_call(query, k, result)
        return result

    # =========================================================================
    # 辅助
    # =========================================================================

    @staticmethod
    def _elapsed(start: float) -> int:
        return int((time.perf_counter() - start) * 1000)

    @classmethod
    def _build_truncated_context(cls, docs: List[Any]) -> tuple[str, bool]:
        """
        将检索文档格式化为上下文文本，并做双重长度截断。

        :param docs: 检索到的文档列表
        :return: (格式化上下文, 是否发生截断)
        """
        parts: List[str] = []
        total = 0
        truncated = False
        for idx, doc in enumerate(docs, 1):
            content = (doc.page_content or "") if hasattr(doc, "page_content") else str(doc)
            if len(content) > DOC_CONTENT_LIMIT:
                content = content[:DOC_CONTENT_LIMIT]
                truncated = True
            block = f"[文档{idx}]\n{content}"
            remain = TOTAL_CONTEXT_LIMIT - total
            if len(block) > remain:
                if remain > 0:
                    parts.append(block[:remain])
                truncated = True
                break
            parts.append(block)
            total += len(block)
        return "\n\n".join(parts), truncated

    def _record_call(self, query: str, k: int, result: dict) -> None:
        """
        记录一次检索调用的脱敏摘要（审计用，结构对齐 DbToolExecutor）。

        只记录查询意图前 64 字符与结果统计，不落完整上下文字段。
        """
        self.tool_calls.append({
            "tool": "search_knowledge",
            "params_summary": {
                "query": query[:64],
                "k": k,
            },
            "result_summary": {
                kk: v for kk, v in result.items()
                if kk in ("ok", "docs_count", "truncated", "elapsed_ms")
            },
            "elapsed_ms": result["elapsed_ms"],
        })


# =============================================================================
# 追问类工具（原 tools/clarify_tool.py）
# =============================================================================

# 中断载荷业务类型标识（与 api/routes/agent.py 的追问识别保持一致）
CLARIFY_TYPE = "clarification"

# 工具名常量（任务节点按此过滤非审批模式下的绑定）
ASK_USER_TOOL_NAME = "ask_user"

# 单批追问问题数量上限（提示词与前台向导按此约束渲染）
_MAX_QUESTIONS = 5


class ClarifyTool:
    """
    追问类工具（Human-in-the-loop clarification）。

    当任务 Agent 掌握的信息不足以完成任务（如缺少必要参数、条件不明确）时，
    调用 ask_user 向用户中断追问：任务暂停并推送追问卡片，用户在前台批量
    回答或取消后以同一 thread 恢复执行，工具返回对应的处理上下文供 Agent
    继续处理。仅 ask_user 一个工具（经 @tool 声明为模块级 BaseTool，供扫描注册）。
    """


@tool
async def ask_user(questions: JsonStringListArg) -> str:
    """当执行任务所需的关键信息不足时，向用户批量追问以获取补充信息。

    适用场景：用户请求缺少必要参数（如查询条件不明确、数据主键缺失、
    执行范围不清晰、多义表述需确认等），继续执行会猜测或出错时。
    调用后任务会暂停，等待用户在前台批量回答。

    使用要求：
    - 可一次合并追问 1 到 5 个问题，每个问题必须**具体、独立、可单独回答**；
    - 不要问"是否足够/是否继续"等模糊问题，不要重复追问已明确的信息；
    - 尽量精简：只有确实缺失且相互独立的关键信息才列入，能不问就不问。

    工具返回值：用户填写的问题-答案列表；若用户取消追问，则返回取消说明，
    此时请如实告知用户"其已取消提供相关信息"，基于现有信息尽力处理，
    并给出补充哪些关键信息后可以重试的修复建议，不要再追问。
    """
    payload: Any = interrupt(
        {"type": CLARIFY_TYPE, "questions": _clamp_questions(questions)}
    )
    return _format_resume(payload, _clamp_questions(questions))


def _clamp_questions(questions: Any) -> list:
    """
    追问问题列表的长度与格式兜底（阶段 4 加固）。

    背景：单批 ≤5 个问题此前**只写在提示词里**，代码未兜底——模型偶尔会
    生成 10+ 条问题，导致前台向导卡片超长、审批/追问单存储膨胀。
    这里做服务端硬约束：过滤空值 → 截断到 `_MAX_QUESTIONS` → 记录告警。

    :param questions: LLM 生成的问题列表（可能为任意结构）
    :return: 归一化后的问题列表（1.._MAX_QUESTIONS 条）
    """
    items = [str(q).strip() for q in (questions or []) if str(q).strip()]
    if len(items) > _MAX_QUESTIONS:
        logger.warning(
            f"[Agent-追问] 问题数 {len(items)} 超过上限 {_MAX_QUESTIONS}，已截断"
        )
        from agent.observability import metrics

        metrics.incr("agent.clarify.truncated")
        items = items[:_MAX_QUESTIONS]
    return items or ["请补充完成任务所需的关键信息"]


def _format_resume(payload: Any, questions: List[str]) -> str:
    """将恢复载荷（批量答案 / 取消）格式化为给 LLM 的处理上下文。"""
    if isinstance(payload, dict) and payload.get("canceled"):
        return (
            "用户取消了本次追问，未提供任何补充信息。请据此回复用户："
            "1) 明确告知用户其已取消提供相关信息；"
            "2) 基于现有信息给出尽可能的处理结果或说明；"
            "3) 给出修复建议（如需用户补充哪些关键信息后可重新发起）。"
            "不要再次追问，也不要要求用户立即重试。"
        )
    answers = _extract_answers(payload, len(questions))
    lines = [
        f"{i + 1}. 问题：{q}\n   回答：{a or '（未填写）'}"
        for i, (q, a) in enumerate(zip(questions, answers))
    ]
    return "用户对追问的回答：\n" + "\n".join(lines)


def _extract_answers(payload: Any, expected: int) -> List[str]:
    """从恢复载荷中提取答案列表（兼容批量 answers / 旧单 answer / 裸列表）。"""
    if isinstance(payload, dict):
        if isinstance(payload.get("answers"), list):
            answers = [str(a) for a in payload["answers"]]
        elif "answer" in payload:
            answers = [str(payload["answer"])]
        else:
            answers = []
    elif isinstance(payload, list):
        answers = [str(a) for a in payload]
    elif payload is not None:
        answers = [str(payload)]
    else:
        answers = []
    # 回答数不足时补空位（对应前台跳过未填的场景），保持与问题一一对应
    if len(answers) < expected:
        answers += [""] * (expected - len(answers))
    return answers[:expected]


# =============================================================================
# 工具元数据注册表（原 agent/tools/registry.py）
# =============================================================================


class RiskLevel:
    """工具风险等级"""
    READ = "read"        # 只读，不涉及数据变更
    WRITE = "write"      # 写操作，可能变更数据


@dataclass(frozen=True)
class ToolSpec:
    """工具规格：元数据 + 审批策略 + 对应执行方法名"""
    name: str                    # 工具名（Agent 调用名）
    description: str             # 能力描述（供 LLM 选择工具）
    risk_level: str              # RiskLevel.READ / WRITE
    requires_approval: bool      # 是否需要人工审批
    handler: str                 # 执行器上的执行方法名（DbToolExecutor / KnowledgeToolExecutor）


def _build_tools() -> dict[str, ToolSpec]:
    """构建工具注册表（审批开关由配置动态决定）。"""
    tools: dict[str, ToolSpec] = {}

    def _register(spec: ToolSpec) -> None:
        tools[spec.name] = spec

    # §17.4：把**具体授权表名**显式注入 description。
    # 原描述只说「仅限授权表白名单」，模型无从得知有哪些表，首轮常猜错表名
    # （实测把 `user` 猜成 `users`）→ 报错 → 回灌 → 自我纠错循环，白付一次 LLM 往返。
    _tables = ", ".join(sorted(settings.agent_db_allowed_table_list)) or "（未配置）"
    _whitelist_note = f"仅限以下表：{_tables}"

    # 只读工具
    _register(ToolSpec(
        name="list_tables",
        description="列出当前授权范围内可访问的数据库表清单",
        risk_level=RiskLevel.READ,
        requires_approval=False,
        handler="list_tables",
    ))
    _register(ToolSpec(
        name="query_data",
        description=(
            f"按条件查询指定表的数据，{_whitelist_note}，单次最多返回 50 行。"
            f"表名请使用清单中的原名（不要自行改写单复数）"
        ),
        risk_level=RiskLevel.READ,
        requires_approval=False,
        handler="query_data",
    ))
    # §25 P1：聚合统计。description 里**显式写出适用场景与不适用场景**——
    # 模型只看到「aggregate_data」这个名字时，仍可能继续用 query_data 拉明细
    # 自己数（trace=0e7fc2dd93554f24 的实际行为）。把它写成强指令。
    if getattr(settings, "agent_aggregate_tool_enabled", True):
        _register(ToolSpec(
            name="aggregate_data",
            description=(
                f"对指定表做聚合统计，{_whitelist_note}。"
                "支持 count/sum/avg/min/max，可用 group_by 按某列分组计数，"
                "filters 为等值过滤条件。"
                "**凡是需要「有多少条 / 总共有多少 / 数量 / 统计 / 计数 / 求和 / 平均 / 最多 / 最少」"
                "的问题，必须调用 aggregate_data 本工具**，不要用 query_data 拉取明细后自己数——"
                "query_data 最多返回 50 行，数出来的结果是错的。"
                "限制：仅支持单表等值过滤与分组，不支持跨表关联、模糊匹配、时间范围比较。"
            ),
            risk_level=RiskLevel.READ,
            requires_approval=False,
            handler="aggregate_data",
        ))
    _register(ToolSpec(
        name="search_knowledge",
        description=(
            "检索知识库文档，返回相关文档片段（执行任务需要政策/规则/文档依据时调用）。"
            "参数 query 为检索问题，k 为返回文档数（1~10，默认 4）"
        ),
        risk_level=RiskLevel.READ,
        requires_approval=False,
        handler="search_knowledge",
    ))

    # 写工具：insert 审批开关由配置控制，update/delete 强制审批
    # 二次确认（§5.5.2）：全部写工具必填 user_intent_quote（用户原话片段）
    #
    # §20 F1.3：description 显式声明「调用即进入审批等待，属正常流程」。
    # 模型只看 system prompt 时，仍可能把「写操作要审批」误读为「我没有权限」
    # 而在调用前就先拒绝（生产现象：用户说"删除 testuser99"，模型回答
    # "我无法处理删除任务"）。工具描述是模型决定是否调用时**最直接**的输入，
    # 在此重申一句，成本极低但能显著压低误拒率。
    _approval_note = "（本工具为写操作，调用后系统自动进入人工审批等待，属正常流程，不要因为需要审批而拒绝调用）"

    _register(ToolSpec(
        name="insert_data",
        description=(
            f"向指定表插入一条数据，{_whitelist_note}。"
            "必须提供 user_intent_quote：用户原话中表达插入/新增意图的原文片段。"
            f"{_approval_note}"
        ),
        risk_level=RiskLevel.WRITE,
        requires_approval=settings.agent_insert_requires_approval,
        handler="insert_data",
    ))
    _register(ToolSpec(
        name="update_data",
        description=(
            f"按条件更新指定表的数据，{_whitelist_note}，必须携带过滤条件。"
            "必须提供 user_intent_quote：用户原话中表达更新/修改意图的原文片段。"
            f"{_approval_note}"
        ),
        risk_level=RiskLevel.WRITE,
        requires_approval=True,
        handler="update_data",
    ))
    _register(ToolSpec(
        name="delete_data",
        description=(
            f"按条件删除指定表的数据，{_whitelist_note}，必须携带过滤条件。"
            "必须提供 user_intent_quote：用户原话中表达删除意图的原文片段。"
            f"{_approval_note}"
        ),
        risk_level=RiskLevel.WRITE,
        requires_approval=True,
        handler="delete_data",
    ))
    return tools


# 注册表实例（模块加载时构建）
REGISTRY: dict[str, ToolSpec] = _build_tools()


def get_tool(name: str) -> Optional[ToolSpec]:
    """按名称获取工具规格，未注册返回 None。"""
    return REGISTRY.get(name)


def get_all_tools() -> list[ToolSpec]:
    """获取全部工具规格（按注册顺序）。"""
    return list(REGISTRY.values())


def get_read_tools() -> list[ToolSpec]:
    """获取只读工具（任务 Agent 默认绑定）。"""
    return [t for t in REGISTRY.values() if t.risk_level == RiskLevel.READ]


def get_approval_write_tools() -> list[ToolSpec]:
    """获取需要审批的写工具（update/delete 及配置开启审批的 insert）。"""
    return [
        t for t in REGISTRY.values()
        if t.risk_level == RiskLevel.WRITE and t.requires_approval
    ]
