"""
Langfuse 导出期脱敏（设计文档 §31.4 / 迁移方案 §6.9）

**为什么必须做**

本仓的 trace 与「演示项目」不同，它会真实经过**客户业务数据**：

- `agent/tools/agent_tool.py` 的 DB 工具：SQL 语句 + 查询返回行（`user` 表有手机号/邮箱/密码哈希）；
- `agent/approval/approval_service.py` 的审批载荷：`action_requests` 里含**将要写入/删除的字段值**；
- `agent/nodes/knowledge_node.py` 检索到的知识库正文（可能是内部制度、合同条款）；
- RAG 上传的 PDF/图片（媒体上传已在配置里默认关闭，见 `langfuse_media_upload`）。

这些一旦上报就是**不可撤回的数据外泄**。故本模块在**导出期**（span 离开进程前）做最后一道脱敏。

**为什么用 `mask_otel_spans` 而不是 `mask`**

SDK v5 提供两个钩子（源码级核对 `langfuse 5.0.1`）：

| 钩子 | 运行时机 | 能看到什么 |
|---|---|---|
| `mask`（legacy） | SDK 侧创建属性时**同步**执行 | **只见**通过 `start_observation()` / `update()` 设的值 |
| `mask_otel_spans`（推荐） | **导出期**，`should_export_span` 过滤之后 | Langfuse SDK span **以及第三方 instrumentation**（LangChain / OpenAI） |

对本仓只有 `mask_otel_spans` 是有效的：我们**绝大部分内容来自 LangChain 回调自动采集**的
LLM 输入输出与工具入参出参，`mask`（legacy）根本看不到它们 —— 用错钩子会得到「以为脱敏了、其实全裸」的假象。

**三条硬约束（违反任一即事故）**

1. **绝不抛异常**。文档明确规定：钩子抛异常或返回非法结构 → Langfuse **丢弃整批 span**。
   即「脱敏写错」的后果不是「脱敏失效」，而是「观测整体静默消失」——更难发现。
   故本模块所有异常就地吞掉并降级为「不修改」。
2. **同步 + 快**。它跑在 OpenTelemetry 批量导出的 worker 线程上（`flush()`/`shutdown()` 期间可能在调用线程上）。
   禁止：网络请求、异步 IO、读当前 active span、保存请求级状态。慢会堵塞导出队列。
3. **幂等**。同一份数据被处理两次必须得到同样结果（OTel 批次可能重试）。
   本模块的替换结果（`[REDACTED]`、`[PHONE]` 等）不含会被再次命中的字符，截断亦幂等。

**实现取径：按属性值类型统一处理，不枚举 instrumentation 的键名**

LangChain / OpenAI / OpenInference / GenAI 语义约定各自用不同的键名承载 I/O
（`langfuse.observation.input`、`input.value`、`gen_ai.prompt.0.content`…），
枚举必然遗漏。而**它们在 OTel 属性层的形态都是字符串**，故本模块对
「所有字符串属性」统一做正则脱敏 + 超长截断 —— 覆盖完整且不随上游改键名而失效。

唯一的例外是 v5 的 metadata：`langfuse.*.metadata.<key>` 的值是 **JSON 编码**的
（字符串 `prod` 存为 `'"prod"'`，含引号）。直接按纯文本处理会写出双重编码的垃圾，
故该前缀下的值先 `json.loads`、脱敏后再 `json.dumps`。若解析失败则按纯文本降级处理。
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable, Dict, Optional, Sequence

logger = logging.getLogger("agent.observability.mask")

# ---------------------------------------------------------------------------
# 属性键集合
# ---------------------------------------------------------------------------

# v5 的 metadata 属性前缀：值为 JSON 编码
_METADATA_PREFIXES = (
    "langfuse.observation.metadata.",
    "langfuse.trace.metadata.",
)

# I/O 属性键（`capture_io=False` 时整体置空）。
# 已知别名一并列出：Langfuse 原生 / OpenInference / GenAI 语义约定 / MLflow。
_IO_KEYS = frozenset(
    {
        "langfuse.observation.input",
        "langfuse.observation.output",
        "langfuse.trace.input",
        "langfuse.trace.output",
        "input.value",
        "output.value",
        "mlflow.spanInputs",
        "mlflow.spanOutputs",
    }
)

# I/O 键的**前缀**形态（GenAI 语义约定是 gen_ai.prompt.0.content 这种带序号的）
_IO_KEY_PREFIXES = ("gen_ai.prompt", "gen_ai.completion", "gen_ai.input", "gen_ai.output")

# ---------------------------------------------------------------------------
# 脱敏规则
# ---------------------------------------------------------------------------

# 顺序重要：先处理长/严格模式（身份证 18 位）再处理短/宽松模式（银行卡 16-19 位、手机号 11 位），
# 否则「18 位身份证」会被「16-19 位银行卡」抢先匹配成另一类标签（标签错了不影响安全，但会误导排查）。
_RULES: tuple[tuple[re.Pattern, str], ...] = (
    # 邮箱
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]{2,}"), "[EMAIL]"),
    # 中国大陆身份证（18 位，末位可为 X）
    (re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"), "[IDCARD]"),
    # 中国大陆手机号
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), "[PHONE]"),
    # 银行卡号（16~19 位连续数字）
    (re.compile(r"(?<!\d)\d{16,19}(?!\d)"), "[BANKCARD]"),
    # JSON 对象里的敏感字段值：`"password": "xxx"`
    (
        re.compile(
            r'("(?:password|passwd|pwd|secret|token|api_?key|access_?key|private_?key)"\s*:\s*)"[^"]*"',
            re.IGNORECASE,
        ),
        r'\1"[REDACTED]"',
    ),
    # `key = value` / `key : value` 形态（SQL、日志、配置串）。
    # ⚠️ 引号类型必须用**反向引用**统一，不能只写单引号：
    # DB 工具拼出的 SQL 是 `password="secret123"`（双引号），
    # 只匹配单引号会漏掉 —— 这正是本例最容易出的错（实测已踩过一次）。
    (
        re.compile(
            r"\b(password|passwd|pwd|secret|token|api_?key|access_?key|private_?key)\b"
            r"(\s*[:=]\s*)([\"'])([^\"']*)\3",
            re.IGNORECASE,
        ),
        r"\1\2\3[REDACTED]\3",
    ),
    # Bearer / Basic 认证头。**必须排在下面那条之前**：
    # 关键字与凭证之间有空格，通用规则只能吃到 `Bearer` 本身，
    # 会留下 `Authorization = [REDACTED] sk-live-xxxx` 这种**残缺泄漏**。
    (
        re.compile(r"\b(Bearer|Basic)\s+([A-Za-z0-9._\-+/=]{8,})", re.IGNORECASE),
        r"\1 [REDACTED]",
    ),
    # 无引号形态：`token: abcdef123456` / `Authorization: xxx`
    # 为什么需要它：HTTP 头、日志行、shell 风格串里的密钥**通常不打引号**，
    # 只覆盖带引号形态会漏。最小长度 6 是为了避免把 `pwd: on` 这类短词误伤成噪音。
    # 误伤代价（把一个无害值涂掉）远低于漏放代价（密钥进第三方），故取向偏保守。
    #
    # ⚠️ 值字符类**不能排除 `]`**：脱敏占位符本身形如 `[REDACTED]`，
    # 排除 `]` 会让第二次处理时只匹配到 `[REDACTED`、把尾部的 `]` 残留成
    # `[REDACTED]]`，直接破坏幂等性（实测踩过）。
    (
        re.compile(
            r"\b(password|passwd|pwd|secret|token|api_?key|access_?key|private_?key|authorization)\b"
            r"(\s*[:=]\s*)([^\s,;\"'}]{6,})",
            re.IGNORECASE,
        ),
        r"\1\2[REDACTED]",
    ),
)

# 收尾归一：相邻的重复占位符折叠成一个。
# 场景：`Authorization = Bearer sk-xxx` 会先被 Bearer 规则吃成
# `Authorization = Bearer [REDACTED]`，再被无引号规则吃成
# `Authorization = [REDACTED] [REDACTED]` —— 安全性没问题，但可读性差。
# 折叠后仍幂等（单个占位符不匹配本模式）。
_DUP_REDACTED = re.compile(r"\[REDACTED\](?:\s+\[REDACTED\])+")

# 单属性值上限（字符）。超出即截断。
# 为什么必须限：知识库 chunk 单条可达数千字，`hybrid_retrieve` 一次返回 4~10 条，
# 全量上报会让单个 span 轻松上兆，既撑大 ClickHouse 也拖慢导出队列。
_DEFAULT_MAX_CHARS = 4000

_IO_DISABLED_PLACEHOLDER = "[io-capture-disabled]"
_TRUNCATED_SUFFIX = "…[TRUNCATED]"

# 异常只告警一次，避免导出线程刷屏（同时也避免观测自身成为故障源）
_warned = False


def _redact_text(value: str, max_chars: int, rules: Sequence[tuple[Any, str]]) -> str:
    """对单个字符串做脱敏 + 截断（幂等）。

    :param rules: 实际生效的规则集（内置规则 + 业务侧 extra_rules）。
        必须由调用方传入而非直接读模块级 `_RULES` —— 否则 `extra_rules` 会静默失效。
    """
    out = value
    for pattern, repl in rules:
        try:
            out = pattern.sub(repl, out)
        except Exception:
            # 单条规则失败不影响其余规则
            continue
    # 归一重复占位符（见 _DUP_REDACTED 说明）。放在截断之前，
    # 避免「先截断再折叠」导致折叠后长度与实际不符。
    out = _DUP_REDACTED.sub("[REDACTED]", out)
    if max_chars > 0 and len(out) > max_chars:
        out = out[:max_chars] + _TRUNCATED_SUFFIX
    return out


def _redact_metadata_value(raw: Any, max_chars: int, rules: Sequence[tuple[Any, str]]) -> Any:
    """
    处理 v5 的 metadata 值（JSON 编码）。

    v5 起 `langfuse.*.metadata.<key>` 存的是 **JSON 文本**：字符串 `prod` 存为 `'"prod"'`。
    故必须是「解析 → 脱敏内层 → 重新编码」，否则会写出双重编码的垃圾，
    且 Langfuse 侧只会对 Python SDK v5+ 的数据做解码 —— 编码错的值得不到还原。
    解析失败（非 JSON）时按纯文本降级处理。
    """
    if not isinstance(raw, str):
        return raw
    stripped = raw.strip()
    # 只处理「看起来是 JSON 标量/对象」的值；普通长文本直接走文本脱敏
    if stripped[:1] not in ('"', "{", "["):
        return _redact_text(raw, max_chars, rules)
    try:
        decoded = json.loads(stripped)
    except Exception:
        return _redact_text(raw, max_chars, rules)

    def _walk(node: Any) -> Any:
        if isinstance(node, str):
            return _redact_text(node, max_chars, rules)
        if isinstance(node, dict):
            return {k: _walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_walk(v) for v in node]
        return node

    try:
        return json.dumps(_walk(decoded), ensure_ascii=False)
    except Exception:
        return _redact_text(raw, max_chars, rules)


def _is_io_key(key: str) -> bool:
    return key in _IO_KEYS or key.startswith(_IO_KEY_PREFIXES)


def build_mask_otel_spans(
    *,
    capture_io: bool = True,
    max_chars: int = _DEFAULT_MAX_CHARS,
    extra_rules: Optional[Sequence[tuple[Any, str]]] = None,
) -> Optional[Callable[..., Any]]:
    """
    构造 `mask_otel_spans` 钩子（供 `Langfuse(mask_otel_spans=...)` 使用）。

    :param capture_io: False 时把 I/O 属性整体置为占位符（应急：只保留结构不保留内容）
    :param max_chars: 单属性值字符上限，<=0 表示不截断
    :param extra_rules: 额外脱敏规则 `[(compiled_pattern, replacement), ...]`，业务侧补充
    :return: 可直接使用的钩子；构造失败返回 None（调用方跳过脱敏，但**仍应告警**）

    钩子契约（源码级核对 langfuse 5.0.1）：

        def hook(*, params: MaskOtelSpansParams) -> Optional[MaskOtelSpansResult]

    - `params.spans` : `Mapping[OtelSpanIdentifier, OtelSpanData]`，**只读快照**；
    - 返回 `None` 表示「本批不改动」；
    - `OtelSpanPatch` 的 `set_attributes` 与 `delete_attributes` **均为必填**（无默认值），
      故即使只改不删也必须显式传 `delete_attributes=()`；
    - 返回值必须是「OpenTelemetry 合法属性类型」：str / bool / int / float 或它们的同质序列。
    """
    rules = tuple(_RULES) + tuple(extra_rules or ())

    def _hook(*, params: Any) -> Any:
        global _warned
        try:
            from langfuse.types import MaskOtelSpansResult, OtelSpanPatch
        except Exception:
            # SDK 结构变化时不阻断导出（返回 None = 本批不改动）
            if not _warned:
                _warned = True
                logger.warning("[脱敏] 无法导入 langfuse 脱敏类型，跳过本批脱敏（观测不受影响）")
            return None

        try:
            spans = getattr(params, "spans", None) or {}
            patches: Dict[Any, Any] = {}

            for identifier, span in spans.items():
                try:
                    attrs = getattr(span, "attributes", None) or {}
                    set_attrs: Dict[str, Any] = {}
                    delete_attrs: list = []

                    for key, value in attrs.items():
                        if not isinstance(key, str):
                            continue

                        # ① 应急开关：整体不采集 I/O 内容
                        if not capture_io and _is_io_key(key):
                            if value != _IO_DISABLED_PLACEHOLDER:
                                set_attrs[key] = _IO_DISABLED_PLACEHOLDER
                            continue

                        # ② metadata：值可能是 JSON 编码，需解析后脱敏再编码
                        if key.startswith(_METADATA_PREFIXES):
                            new_value = _redact_metadata_value(value, max_chars, rules)
                            if new_value != value:
                                set_attrs[key] = new_value
                            continue

                        # ③ 其余字符串属性：统一脱敏 + 截断（覆盖所有 instrumentation 的 I/O 键）
                        if isinstance(value, str):
                            new_value = _redact_text(value, max_chars, rules)
                            if new_value != value:
                                set_attrs[key] = new_value
                        # 非字符串（bool/int/float 及其序列）不含自由文本，原样保留

                    if set_attrs or delete_attrs:
                        patches[identifier] = OtelSpanPatch(
                            set_attributes=set_attrs,
                            delete_attributes=tuple(delete_attrs),
                        )
                except Exception:
                    # 单个 span 处理失败 → 跳过该 span，不影响同批其它 span
                    continue

            if not patches:
                return None
            return MaskOtelSpansResult(span_patches=patches)
        except Exception as e:
            # ⚠️ 关键：钩子抛异常会导致 Langfuse **丢弃整批 span**，
            # 故此处必须吞掉；返回 None 表示「本批不改动」，让数据照常上报（只是未脱敏）。
            if not _warned:
                _warned = True
                logger.warning(
                    f"[脱敏] 脱敏钩子异常，本批未脱敏但保证上报（仅告警一次）: {type(e).__name__}: {e}"
                )
            return None

    return _hook
