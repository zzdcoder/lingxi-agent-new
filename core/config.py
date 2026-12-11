"""
应用配置

使用 Pydantic Settings 实现类型安全的配置管理
所有敏感信息通过环境变量注入
开发环境可复用 .env.dev，生产环境使用 .env.pro
"""

import os
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env.dev" if os.path.exists(".env.dev") else ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 数据库配置
    # 口令默认留空：真实值只能来自 .env / 环境变量，禁止在代码里落弱口令兜底。
    db_host: str = "localhost"
    db_port: int = 3306
    db_name: str = "lingxi_agent"
    db_user: str = "root"
    db_password: str = ""

    # JWT 认证配置
    # 默认留空：生产（debug=False）未显式注入强密钥时由 _check_secrets 直接拒绝启动，
    # 避免「用示例密钥签出的 token 在线上可用」这类事故。
    jwt_secret_key: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expires_hours: int = 24

    # 验证码配置
    captcha_expires_seconds: int = 120

    # 腾讯云 COS 配置（密钥经 .env.dev / 环境变量注入，禁止硬编码）
    cos_secret_id: str = ""
    cos_secret_key: str = ""
    cos_region: str = "ap-chengdu"
    cos_bucket: str = "lingxi-agent-persistence-1314815866"
    cos_domain: str = "https://lingxi-agent-persistence-1314815866.cos.ap-chengdu.myqcloud.com"

    # 文件处理配置
    file_max_size: int = 52428800  # 50MB
    file_chunk_size: int = 1000  # 默认分块大小
    file_chunk_overlap: int = 200  # 默认分块重叠大小
    file_default_separators: str = "\n\n,\n"  # 默认分隔符
    file_temp_dir: str = "./temp"  # 临时文件目录

    # ============================================================
    # 父子分段（子块检索 / 父块生成，§34）
    # ============================================================
    # 注意两个开关是**解耦**的：
    #   - segment_mode（请求级）决定「怎么写」：是否按父子两层切分并入库；
    #   - parent_child_enabled（全局）决定「怎么读」：检索命中子块后是否回填父块。
    # 这样入库改造可以先行，检索侧按灰度再打开，关闭时与改造前完全等价。
    parent_child_enabled: bool = False       # 检索侧父块回填总开关，默认关闭=零行为变化
    parent_chunk_size: int = 2000            # 默认父块大小（字符）
    parent_chunk_overlap: int = 0            # 默认父块重叠（父块通常按语义边界切，不重叠）
    parent_full_max_chars: int = 10000       # full 模式单父块硬上限，超过退化为按长度切
    child_chunk_size: int = 350              # 默认子块大小（检索单元）
    child_chunk_overlap: int = 50            # 默认子块重叠
    parent_expand_max_chars: int = 8000      # 单次检索回填父块正文总预算，防撑爆 prompt

    # §35：分段表作为父子关系的事实源（MySQL document_segment）
    # 开启后：父块只落 MySQL，向量库只存子块（+ segment_id）；
    # 回填走主键 SQL（含权限二次校验），而不是再去向量库取父块点。
    # 任何异常都降级回向量库回填路径，不影响检索可用性。
    segment_store_enabled: bool = True

    # 通义千问 DashScope API Key（经 .env.dev 的 OPENAI_API_KEY 注入，禁止硬编码）
    api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")

    # Cross-Encoder 重排序配置
    reranker_model: str = "./bge-reranker-base"  # 本地路径
    reranker_device: str = ""  # 运行设备: cuda / mps / cpu，空字符串自动选择
    reranker_max_length: int = 512  # 输入最大 token 长度
    reranker_batch_size: int = 16  # 推理批大小

    # 语义缓存配置（基于 Qdrant）
    cache_enabled: bool = True
    cache_collection_name: str = "lingxi-cache"  # Qdrant 缓存集合名
    cache_similarity_threshold: float = 0.92  # 余弦相似度阈值（越高越严格）
    cache_ttl_seconds: int = 86400  # 缓存过期时间 24h
    cache_max_entries: int = 10000  # 最大缓存条目数

    # 应用配置
    debug: bool = False

    # ============================================================
    # 前台审批（Agent 任务写操作人工审批，设计文档 §5.6）
    # ============================================================
    approval_wait_timeout: int = 7200             # 审批等待超时（秒），超时后 SSE 结束等待、轮询兜底

    # ============================================================
    # 任务执行（Agent 数据库工具）配置
    # ============================================================
    agent_db_allowed_tables: str = "user,conversation,conversation_message"  # 表白名单，逗号分隔
    agent_query_max_rows: int = 50                 # 单次查询最大返回行数
    agent_task_timeout_seconds: int = 120          # 任务执行超时（秒），非审批模式下 Agent 循环整体超时
    agent_insert_requires_approval: bool = False   # 插入操作是否触发审批（默认否）
    agent_tool_timeout_seconds: int = 30           # 单次工具调用总时长上限（秒），统一包裹所有工具
    agent_llm_timeout_seconds: int = 60            # 单次 LLM 推理超时（秒）

    # ============================================================
    # 任务迭代预算与循环防护（设计文档 §25）
    # ============================================================
    # 背景（生产 trace=0e7fc2dd93554f24）：一次「统计某用户有多少条会话消息」
    # 跑到 136s / 24 次 LLM 调用仍未解决 —— 工具能力先天不可达（无 COUNT/GROUP BY、
    # conversation_message 无 user_id），模型却在「报错 → 换参数 → 再报错」里空转。
    # 既有约束全部失效：recursion_limit=100（≈25~50 轮才触发）、审批模式无墙钟上限。
    #
    # 与 recursion_limit 的分工（源码级核对，langchain 1.3.10 / langgraph）：
    # - recursion_limit 计**超步**（model=1 步、tools=1 步），且每次 invoke 都重新
    #   发放一整份预算（pregel/_loop.py:1700 用 checkpoint 的 step 重算 stop），
    #   因此**不是**任务生命周期上限；
    # - ModelCallLimitMiddleware 只计**模型节点调用次数**，严格等于 LLM 调用数，
    #   与工具调用次数无关。两者叠加，前者兜底、后者才是真正的成本闸门。
    agent_model_call_limit_enabled: bool = True    # LLM 调用预算总开关（False 回到无预算旧行为）
    agent_model_call_thread_limit: int = 20        # 同一任务（含审批恢复各轮）累计 LLM 调用上限。
                                                   # 计数落在检查点里，跨 invoke 累积 —— 这是主闸门
    agent_model_call_run_limit: int = 12           # 单次 invoke 内 LLM 调用上限（辅助闸门）。
                                                   # 该计数是 UntrackedValue，每次 invoke 重置，
                                                   # 因此**不能**单独依赖它（审批恢复即清零）
    agent_task_approval_timeout_seconds: int = 180  # 审批模式单次 invoke 墙钟上限（秒）。
                                                   # 只覆盖「模型+工具」的实际执行时间：
                                                   # interrupt 会立刻抛出、协程随即返回，
                                                   # 人类审批等待发生在两次 invoke 之间，不计时
    agent_repeat_call_guard_enabled: bool = True   # 同参重复调用守卫总开关（P0-3）
    agent_repeat_call_max: int = 3                 # 同一 tool+args 累计出现 N 次即强制收尾
                                                   # （ToolCallLimitMiddleware 只计次数、不比参数，治不住空转）

    # ============================================================
    # 工具注册（启动时扫描 @tool 装饰器工具并同步工具注册表
    # ============================================================
    agent_tool_scan_packages: str = "tools"        # 扫描 @tool 装饰器工具的包（逗号分隔，相对项目根目录）
    tool_registry_sync_on_start: bool = True       # 启动时是否自动同步工具注册表（失败降级不阻塞启动）

    # ============================================================
    # 工具熔断器
    # ============================================================
    agent_circuit_failure_threshold: int = 5       # 连续失败阈值：连续失败达此值触发熔断（status=2）
    agent_circuit_failure_ratio: float = 0.5       # 时间窗口失败率阈值：窗口内失败率超过且达到最小调用量时熔断
    agent_circuit_min_calls: int = 10              # 失败率判定所需的最小窗口调用量（防小样本误熔断）
    agent_circuit_window_seconds: int = 60         # 失败率统计窗口（秒）
    agent_circuit_cooldown_seconds: int = 60       # 熔断冷却期（秒），到期后进入半开探测
    agent_circuit_half_open_max_trials: int = 3    # 半开探测最大放行次数（成功即恢复，失败即重新熔断）
    agent_circuit_enabled: bool = True             # 熔断器总开关（false 时仅统计不熔断）
    agent_circuit_flush_interval_seconds: float = 1.0  # 熔断计数批量落库间隔（秒）：后台合并写回，降低每调用一次 DB 写
    agent_probe_enabled: bool = True               # 熔断恢复定时探测总开关（false 时熔断工具只能人工恢复）
    agent_probe_interval_seconds: int = 300        # 熔断工具扫描探测间隔（秒），默认每 5 分钟一轮
    agent_probe_timeout_seconds: float = 30.0      # 单个工具探测调用的超时上限（秒）
    agent_probe_exclude_tools: str = "ask_user"    # 定时探测排除的工具名（逗号分隔）：交互式工具重放会再次触发 interrupt，禁止自动重放

    # ============================================================
    # 观测与加固（阶段 4，设计文档 §15）
    # ============================================================
    trace_id_header: str = "X-Trace-Id"            # 响应头中的链路追踪 ID 字段名
    agent_metrics_enabled: bool = True             # 进程内指标采集总开关
    # 注：原 langsmith_tracing / langsmith_project / langsmith_endpoint 三项已于 §31 下线。
    # 追踪后端统一为 Langfuse（配置见下方 §31 段）。`langsmith` 包仍会作为
    # langchain-core 的传递依赖存在，但只要没有 LANGSMITH_TRACING 环境变量，
    # langchain-core 就不会挂 tracer，不会产生任何上报。

    # 超时体系（三层工具/LLM/任务 之外的补全：整体请求 / 恢复执行）
    # §33：原 `agent_merge_timeout_seconds` / `agent_merge_llm_retries` 已随 merge
    # 节点的 LLM 合并路径一并删除（extra="ignore"，.env 里遗留旧键不会报错）。
    agent_request_timeout_seconds: int = 180       # 单次 /api/agent/chat 主图执行整体超时（秒）
    agent_resume_timeout_seconds: int = 300        # 审批/追问恢复图执行的整体超时（秒）
    agent_graph_recursion_limit: int = 100         # 主图 / 任务 Agent 递归步数上限（防死循环）

    # SSE 背压与丢帧保护（防慢客户端拖垮服务端）
    agent_sse_queue_maxsize: int = 1000            # SSE 事件队列容量（0 表示无界，不推荐）
    agent_sse_put_timeout_seconds: float = 2.0     # 队列满时投递的最长等待时间（超时丢弃并记录）

    # ============================================================
    # Langfuse 链路追踪（§31：唯一追踪后端）
    # ============================================================
    # 迁移动因：LangSmith 只有云版、无法自托管，而本项目的 trace 里**含业务库真实数据**
    # （DB 工具的 SQL 与返回行、审批载荷、知识库正文）→ 需要「导出期脱敏 + 数据不出域」。
    # 部署方式见 `docs/langfuse_deployment_guide.md`；设计要点见 `agent/observability.py` 的 §31 段。
    #
    # 回滚：`langfuse_enabled=False` 即回到「只有本地日志 + 进程内指标」的旧行为，
    # 与已下线的 LangSmith 无关：关闭即回到「仅本地日志 + 进程内指标」的旧行为。
    #
    # 版本要求（源码级核对 langfuse 5.0.1）：SDK v5 需 Python>=3.11（本仓 3.13）且
    # langchain-core>=1（本仓 1.6.1）；服务端需 v4.59.0+ 或 Langfuse Cloud。
    langfuse_enabled: bool = False                 # Langfuse 追踪总开关（默认关闭）
    langfuse_base_url: str = ""                    # Langfuse 服务地址。**必须显式配置**：
                                                   # SDK 的默认值是 https://cloud.langfuse.com，
                                                   # 留空会**静默把 trace 发往云端** ——
                                                   # 故本仓约定「base_url 为空即拒绝启用」，不继承 SDK 默认值
    langfuse_public_key: str = ""                  # 经环境变量 LANGFUSE_PUBLIC_KEY 注入，禁止硬编码
    langfuse_secret_key: str = ""                  # 经环境变量 LANGFUSE_SECRET_KEY 注入，禁止硬编码/落日志
    langfuse_environment: str = "dev"              # 环境维度（LANGFUSE_TRACING_ENVIRONMENT），供控制台按环境过滤
    langfuse_release: str = ""                     # 发布版本（建议 git short sha），用于按版本对比指标
    langfuse_sample_rate: float = 1.0              # 采样率。**默认全采**，理由：本仓价值集中在**低频异常路径**
                                                   # （审批中断 / 恢复错位 / 熔断 / 同参空转），
                                                   # 采样会优先把它们采走；且该参数是客户端**全局 per-trace**，
                                                   # 无法让写操作单独全采 → 宁可全采，等量真压垮 ClickHouse 再降
    langfuse_capture_io: bool = True               # 是否上报输入输出正文。False 时由 mask 整体置空（应急开关）
    langfuse_mask_enabled: bool = True             # 导出期脱敏开关（**生产必须 True**）。见 agent/observability_mask.py
    langfuse_mask_max_chars: int = 8000            # 单个 span 属性的截断上限（mask 的最后一道防线）。
                                                   # ⚠️ 调这个值必须同时满足：> langfuse_retrieval_capture_budget，
                                                   # 否则检索明文会在上报途中被腰斩成非法 JSON。
                                                   # 为什么是 8000 而不是 4000：中文在 OTel 属性里会被转义成
                                                   # `\uXXXX`（1 字 → 6 字符，膨胀 4~6 倍），4000 只够装约
                                                   # 600 个汉字，检索各层的明文预览会被截得没法看。

    # ---- 检索链路分层明文上报（关键词/语义/RRF/重排，各层独立开关与配额）----
    # 为什么单独一套配额：检索是唯一会**成批携带原文**的环节（单次 50+50 候选），
    # 若沿用全局抓取策略，一条 query 就可能上千条文档正文，既撑爆 ClickHouse，
    # 也会让 mask 的单属性截断把 JSON 截成非法结构。故按「篇数 × 单篇字数 × 总预算」三重限流。
    langfuse_retrieval_capture: bool = True        # 检索各层明文上报总开关（关闭后只留条数与耗时）
    langfuse_retrieval_capture_docs: int = 6       # 每层最多上报几篇（按该层排名取前 N，其余仅计数）
    langfuse_retrieval_capture_chars: int = 240    # 单篇正文上报字符数上限（够判断相关性，不是全文镜像）
    langfuse_retrieval_capture_budget: int = 7000  # 单个属性的**总**上限，按**转义后**长度计（中文 ×6）。
                                                   # ⚠️ 必须 < langfuse_mask_max_chars，否则超长 JSON 会被
                                                   # mask 硬截断成 `Invalid \uXXXX escape` 的坏数据。
                                                   # 7000 约合 1100 个汉字，够放 4~5 篇 240 字预览。
    langfuse_media_upload: bool = False            # 是否允许 SDK 检测并上传媒体文件。**默认关闭**：
                                                   # SDK 默认值是开启，而本仓处理 PDF/图片上传，
                                                   # 开启会把文件本体送去 Langfuse —— 我们不需要，且是数据外泄面
    langfuse_flush_at: int = 15                    # 批量导出条数阈值（LANGFUSE_FLUSH_AT）
    langfuse_flush_interval: float = 1.0           # 批量导出间隔（秒，LANGFUSE_FLUSH_INTERVAL）
    langfuse_timeout: float = 5.0                  # SDK API 请求超时（秒，LANGFUSE_TIMEOUT）。
                                                   # **不得放大**：导出跑在 OTel 后台线程上，超时过大会堆积
    langfuse_auth_check_on_start: bool = True      # 启动时做一次连通性校验（auth_check），结果进 /health?detailed
    langfuse_shutdown_flush_timeout: float = 5.0   # 进程退出 flush+shutdown 的上限（秒），防退出挂死

    # ============================================================
    # LLM 思考过程与任务流式输出（设计文档 §21）
    # ============================================================
    # 统一 LLM 服务地址（收敛此前散落在 11 处 ChatOpenAI 实例化里的硬编码字面量）
    llm_base_url: str = "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1"

    # §37 文档摘要：知识库管理台「生成摘要」用的模型。
    # 与对话默认模型（qwen-turbo）分开配置：摘要是一次性内部产物，
    # 既不需要思考过程，也不应该跟着前台切换的模型走（否则同一篇文档
    # 因前台选了不同模型而生成风格不一致的摘要）。
    document_summary_model: str = "qwen-turbo"
    document_summary_max_chars: int = 8000         # 送入摘要的正文上限（防超长 prompt）

    # §38 gold chunk：人工认可的高质量片段
    # 只做「候选内部有界上移」，不参与分数加权 —— 加权需要拿到每一路的原始分数，
    # 而 RRF 与 reranker 的分数尺度不同，同一个权重在两套链路里效果完全不一样。
    # 上移 N 位与尺度无关，且**召回集合一个不变**，因此不可能损害召回率。
    gold_chunk_boost_enabled: bool = True           # gold 上移总开关（False = 纯标注，不影响检索）
    gold_chunk_max_promote: int = 2                 # 最多上移几位（0 = 等于关闭）

    agent_reasoning_enabled: bool = True           # 思考过程总开关（关闭后不请求也不推送）
    # 支持思考过程的模型前缀白名单（逗号分隔，前缀匹配）。
    # 只放白名单是刻意的：非思考模型传 enable_thinking 可能直接报错，
    # 宁可不传（退回改造前行为），也不要为少数模型破坏多数请求。
    agent_reasoning_models: str = "qwen3,qwen-plus,qwen-max,deepseek-r1,glm-4.5,"
    agent_reasoning_max_chars: int = 20000         # 单轮思考过程推送上限（防超长思考刷屏/撑爆前端）

    # 任务分支流式输出（task_node 由 ainvoke 改为 astream）
    agent_task_streaming_enabled: bool = True      # 任务分支是否流式输出（关闭则退回一次性整段推送）
    agent_task_tool_events_enabled: bool = True    # 是否推送工具调用进度事件（tool 帧）

    @property
    def agent_reasoning_model_prefixes(self) -> list[str]:
        """将思考模型白名单解析为小写前缀列表（过滤空项）。"""
        return [
            p.strip().lower()
            for p in (self.agent_reasoning_models or "").split(",")
            if p.strip()
        ]

    # ============================================================
    # 意图识别分层优化（设计文档 §16）
    # ============================================================
    intent_gate_enabled: bool = True               # 规则快速通道总开关（关闭后全部走 LLM 分类）
    intent_slash_enabled: bool = True              # 斜杠命令本地处理总开关（关闭后当普通文本走 LLM）
    intent_slash_shortcut: bool = True             # 斜杠命令是否短路图执行（False 则仍进图但跳过意图 LLM）
    intent_trivial_keywords: str = ""              # 寒暄关键词表覆盖（空串表示用 intent_gate 默认表）
    intent_escalation_model: str = "qwen-plus"     # 低置信度升级重判模型（空串或与主模型相同则跳过）
    intent_llm_cache_confidence: float = 0.85      # LLM 结果进入进程内缓存的置信度门槛
    intent_embed_threshold: float = 0.86           # 向量就近判定阈值（低于则回落 LLM）

    # ============================================================
    # 性能优化（设计文档 §17）
    # ============================================================
    intent_llm_timeout_seconds: int = 15           # 意图判别单独超时（秒）。与 agent_llm_timeout_seconds
                                                   # 解耦：意图只需输出极短结构化对象，等 60s 无意义，
                                                   # 超时即降级 chat。设回 60 即恢复旧行为（§17.3）
    intent_llm_max_tokens: int = 1024              # 意图判别输出上限（§19.1）。
                                                   # 注意：qwen 思考型模型会先消耗 reasoning_tokens 再产出
                                                   # 正文，256 会被思考过程吃满导致 finish_reason=length，
                                                   # 结构化输出解析抛 LengthFinishReasonError。1024 为思考留足余量。
    intent_llm_disable_thinking: bool = True       # 意图判别是否关闭模型思考模式（§19.1）。
                                                   # 分类任务无需长链推理，关掉可省掉全部 reasoning 开销
                                                   # （既避免撑爆 max_tokens，也显著降低首字延迟）。
                                                   # 不支持该参数的模型会忽略它；若出现兼容问题置 False。
    intent_list_patterns_enabled: bool = True      # 「有哪些X / 列出X / X清单」句式强信号开关（§17.3）
    intent_proto_warmup_enabled: bool = True       # 启动时预热原型向量（§17.3）
    agent_merge_cross_turn_guard: bool = True      # 跨轮状态隔离（§17.2 → §33）。
                                                   # True（默认）：由入口节点
                                                   # `intent_router` 每轮**清零**
                                                   # rag_answer / task_answer /
                                                   # final_response / error，
                                                   # 下游读到的一定是本轮产出。
                                                   # False：不清零，退回 finalize 内的
                                                   # executed_branches 兜底判据
                                                   # （仅审计回写受保护，拼接不做防御）。
    agent_db_table_name_fuzzy: bool = True         # DB 工具表名单复数保守归一（§17.4）

    # ---- §25 工具侧可观测性与能力补全（P1/P2）----
    agent_aggregate_tool_enabled: bool = True      # 是否注册并绑定 aggregate_data（聚合统计）工具。
                                                   # False 时回到「只有 query_data 明细查询」旧行为
    agent_tool_error_audit_enabled: bool = True    # 被拒绝/非法的工具调用是否落审计与指标（§25.5）。
                                                   # False 时回到「只有成功调用才留痕」旧行为 ——
                                                   # 那正是 24 次 LLM 调用里 20 次「查不到痕迹」的原因
    agent_circuit_count_non_system_failure: bool = True  # 参数/业务类失败（白名单拒绝、校验不过）
                                                   # 是否计入 total_calls / fail_calls（§25.6.2）。
                                                   # 只影响**统计口径**，不参与连续失败与熔断判定，
                                                   # 因此不会引入误熔断。False 回到 total/fail 不同步的旧行为
    agent_circuit_clear_last_error_on_success: bool = True  # 成功调用是否清空 last_error（§25.6.1）。
                                                   # False 回到「成功后仍残留上一次错误信息」的旧行为
    agent_task_prompt_capability_clause: bool = True  # 任务 Agent 提示词是否追加「工具能力边界」条款
                                                   # （§25.7，治「模型把追问埋在正文里反复重试」）

    # ---- §25.11 连接池健壮性（P2-5 的**缓解**措施，非根治）----
    #
    # ⚠️⚠️ 生产事故（2026-09-23）：`db_pool_pre_ping=True` 在本项目的依赖组合下
    # **直接让所有复用连接的接口 400**。完整链路见 `core/database.py` 的注释，
    # 简述：SQLAlchemy 用 **pymysql** 的 `Connection.ping` 签名去探测
    # `_send_false_to_ping`，而 pymysql>=2.2 把默认值改成了 `reconnect=False`
    # → 探测结果为 False → `do_ping` 改调 `ping()`（不传参）→ 而实际对象是
    # SQLAlchemy 自己的 `AsyncAdapt_aiomysql_connection.ping(self, reconnect)`
    # （**无默认值**）→ TypeError: missing 1 required positional argument。
    # 只在**复用**连接时触发（新建连接不做 pre_ping），故表现为「第一条请求正常、
    # 之后全挂」。默认 False；确要开启必须先开 `db_pool_pre_ping_shim`。
    db_pool_pre_ping: bool = False             # 取出连接前先探活（默认关闭，原因见上）
    db_pool_pre_ping_shim: bool = False        # 兼容补丁：覆盖方言的 `_send_false_to_ping`
                                               # 为 True，使 aiomysql 适配器一定收到 `reconnect`
                                               # 参数。开启后 `db_pool_pre_ping` 才真正可用
    db_pool_recycle_seconds: int = 1800        # 连接复用上限（秒），低于 MySQL wait_timeout，
                                               # 避免服务端单方面断连后客户端还在使用。
                                               # 该选项不经过 ping 路径，无上述兼容性问题
    db_echo: bool = False                      # 是否打印 SQL（默认关闭：trace=0e7fc2dd93554f24
                                               # 的日志里绝大部分是 SQL 回显，淹没真正有用的信息；
                                               # 本地排障时在 .env 里显式置 true）

    # ---- §27 多意图串行化 × 上游上下文注入 ----
    #
    # 三个开关对应改造的三个步骤（详见
    # `docs/multi_intent_serial_and_context_injection_plan.md`），
    # **每一个都可独立回滚**。
    #
    # §33 说明：原 `agent_merge_llm_enabled`（merge 是否调 LLM 合并）已删除 ——
    # merge 节点整体移除，两段产出的拼接固定走 `_concat_answers`（免 LLM）。
    agent_multi_intent_serial: bool = True         # 多意图 {task, knowledge_base} 是否串行（§27.3）。
                                                   # True：先进知识分支，产出落 state 后由
                                                   # `route_after_knowledge` 接力进任务分支；
                                                   # False：恢复并行 fan-out 旧行为
                                                   # （并行时 finalize 会补跑被中断取消的
                                                   #   知识分支，即 `_recover_knowledge_branch`）
    agent_task_kb_context_inject: bool = True      # 是否把上游知识分支的 context_text 注入任务
                                                   # Agent 系统提示（§27.5）。注入后模型不必重复
                                                   # 调 search_knowledge，省「1 次决定调工具的
                                                   # LLM + 1 次 embedding + 1 次检索 + 1 次回灌 LLM」
    agent_task_kb_context_max_chars: int = 3000    # 注入段正文上限（字符）。**必须限长**：
                                                   # `format_context_public` 没有总长度上限
                                                   # （工具侧才有 800/4000 截断），直接注入会与
                                                   # `_load_task_history`（10 条）叠加撑大 prompt

    # ============================================================
    # 缓存治理：语义缓存 × 意图缓存（设计文档 §18）
    # ============================================================
    # 答案缓存阈值独立于 cache_similarity_threshold：答案缓存一旦命中就
    # **跳过整条执行链路**（不再检索、不再生成），因此对相似度要求更严；
    # 0.92 对短中文文本过松（「删除张三」与「删除李四」余弦常在 0.95+）。
    cache_answer_threshold: float = 0.95           # 答案缓存命中阈值（§18.3）
    cache_intent_policy_enabled: bool = True       # 意图驱动的缓存准入开关（§18.2）
                                                   # False 时回到「所有意图都可缓存」旧行为
    cache_entity_check_enabled: bool = True        # 命中实体一致性校验（§18.3）
    cache_ttl_knowledge_seconds: int = 86400       # knowledge_base 单分支答案缓存 TTL
    cache_ttl_short_seconds: int = 900             # chat / 时效类短 TTL

    # 缓存维度版本：任一 bump 后旧条目**自动失配**（逻辑失效，无需删数据）
    cache_schema_version: str = "1"                # 缓存结构版本（字段变更时 bump）
    cache_prompt_version: str = "2"                # 提示词版本（RAG/系统提示变更时 bump）
                                                   # v2: RAG_SYSTEM_PROMPT_WITH_CONTEXT 新增
                                                   #     {intents} 占位符 + 「意图含 task 时
                                                   #     只输出知识内容」约束
    cache_kb_version: str = "v1"                   # 知识库内容版本（§18 P1 改为真实指纹前，
                                                   # 由文档变更处显式 bump）

    cache_embed_prefetch_enabled: bool = True      # 入口预计算 query 双向量并复用（§18.5）
                                                   # 修复 L2 向量层拿不到 embedding 的缺陷

    # ---- §18.13 检索缓存层（P1-2）：缓存检索结果，命中后仍照常走 LLM 生成 ----
    cache_retrieve_enabled: bool = True            # 检索缓存总开关（False 即回到无检索缓存行为）
    cache_retrieve_threshold: float = 0.90         # 检索缓存命中阈值（宽松档：错了只是多检索一次）
    cache_retrieve_collection_name: str = "lingxi-retrieve-cache"  # 独立集合，不与答案缓存混用
    cache_retrieve_ttl_seconds: int = 86400        # 检索结果 TTL（与知识库答案缓存同档）
    cache_retrieve_max_entries: int = 5000         # 独立容量上限（条目比答案缓存大，故更保守）
    cache_retrieve_max_doc_chars: int = 1200       # 单文档 page_content 上限，超出则**不缓存**
                                                   # （宁可不缓存，也不存被截断的上下文）
    cache_retrieve_max_docs: int = 8               # 单条目最多缓存文档数

    # ---- §19 嵌套图检查点隔离 ----
    agent_task_thread_isolate: bool = True         # 任务 Agent（内层图）使用独立 thread_id，
                                                   # 不再与主图共用 conversation_id 检查点。
                                                   # False → 回到「内层图读写主图检查点」旧行为
                                                   # （跨轮串味：本轮 LLM 看到上一轮的问题）

    # ---- §23 任务 Agent 跨轮上下文注入 ----
    agent_task_history_inject: bool = True         # 任务 Agent 是否注入最近历史对话，
                                                   # 供模型消解「这个用户 / 刚才那个」等指代。
                                                   # 内层 thread 隔离后内层图拿不到任何历史，
                                                   # 关闭 → 回到改动前行为（模型可能重复追问
                                                   # 用户已在上一轮给出的实体）。
    agent_task_history_recent_num: int = 10        # 注入的历史条数上限。任务场景的实体通常
                                                   # 出现在紧邻上一轮，10 条足够；再多会被
                                                   # 内层的大段工具结果挤爆上下文预算。

    # ---- §20 收尾补推 ----
    agent_push_final_response: bool = True         # finalize 节点是否补推 final_response。
                                                   # §33 起判据为「SSE 队列是否已推过正文」
                                                   # （`pushed_chars_of`）：分支已推过就跳过，
                                                   # 只在「一条都没推出来」时兜底，避免
                                                   # 降级路径下前端收不到任何内容。
                                                   # False → 完全不补推（回到更早的行为）

    # ---- §20 删除策略（delete_data） ----
    agent_delete_mode: str = "logical"             # physical（真删）| logical（标记删除）
                                                   # 用户答复「逻辑删除合理」→ 默认 logical。
                                                   # 需与 agent_delete_flag_column 配合。
    agent_delete_flag_column: str = ""             # §20 F3.4b：逻辑删除标记列名（仅 logical 模式使用）。
                                                   # **留空 = 让工具按候选集自动探测**
                                                   # （deleted / is_deleted / delete_flag / del_flag…）。
                                                   # 曾默认写死 "is_deleted"，而 `user` 表真实列名是
                                                   # `deleted`（SHOW COLUMNS 确认）→ 逻辑删除静默回落
                                                   # 物理删除。故改为「显式配置优先、探测兜底」。
                                                   # 显式配置但该列不存在时也会转入探测并告警。
    agent_delete_flag_true_value: int = 1          # 标记「已删除」时写入的值（0/1 或时间戳均可配置）

    @property
    def agent_db_allowed_table_list(self) -> list[str]:
        """将逗号分隔的表白名单解析为列表（过滤空项）。"""
        return [t.strip() for t in self.agent_db_allowed_tables.split(",") if t.strip()]

    # ============================================================
    # §39 配置中心（Nacos）连接参数
    # ============================================================
    # ⚠️ 以下连接参数**只能来自环境变量 / .env**（鸡生蛋问题）：
    # 它们既不会从 Nacos 下发，也不得出现在配置中心里。
    # 总开关默认 False：合入后行为与改造前逐字节一致，由各环境显式打开。
    # 白名单内可热更的字段见 core/nacos_config.py::HOT_RELOADABLE_FIELDS。
    nacos_enabled: bool = False                    # 配置中心总开关（False = 完全不连接 Nacos）
    nacos_server_addresses: str = "127.0.0.1:8848" # 地址列表，多个用逗号分隔
    nacos_namespace: str = ""                      # 命名空间 ID（空串 = public）
    nacos_username: str = ""                       # 认证账号
    nacos_password: str = ""                       # 认证口令（禁止落日志）
    nacos_group: str = "DEFAULT_GROUP"             # 配置分组
    nacos_data_id: str = "lingxi-agent.yml"        # 配置项 DataId（YAML 内容）
    nacos_timeout_seconds: float = 3.0             # 单次拉取配置超时（秒）
    nacos_fallback_check_interval_seconds: int = 300  # 兜底轮询间隔（秒）：watcher 不保证自愈时对账 md5
    nacos_snapshot_dir: str = "./data/nacos"       # 快照根目录（内部再按 pid 隔离）

    # ============================================================
    # Redis 连接参数（支持 单机 standalone / 哨兵 sentinel 两种模式）
    # ============================================================
    # 本期接入范围：**连接 + 健康检查**，不迁移验证码、不提前接入限流。
    # 口令同样只能来自环境变量 / Nacos（启动期下发），默认关闭。
    # 模式由 redis_mode 决定：standalone 用 host/port 直连；sentinel 走节点列表 + master 名。
    redis_enabled: bool = False                    # Redis 总开关（False = 完全不连接）
    redis_mode: str = "standalone"                  # 接入模式：standalone | sentinel
    redis_host: str = "127.0.0.1"                   # 单机模式主机
    redis_port: int = 6379                          # 单机模式端口
    redis_database: int = 0                        # 逻辑库编号
    redis_commands_timeout_ms: int = 10000         # 建连 / 命令排队超时（毫秒）→ socket_connect_timeout
    redis_command_timeout_ms: int = 60000          # 单条命令超时（毫秒）→ socket_timeout
    redis_shutdown_timeout_ms: int = 10000         # 连接池关闭等待（毫秒）
    redis_sentinel_master: str = "mymaster"        # 主节点名（Sentinel 中配置的 master）
    redis_password: str = ""                       # 数据节点口令（禁止落日志）
    redis_sentinel_password: str = ""              # Sentinel 节点口令（禁止落日志）
    redis_sentinel_nodes: str = "127.0.0.1:26379"  # Sentinel 节点列表，多个用逗号分隔
    redis_max_connections: int = 50                # 连接池上限

    # ============================================================
    # ============================================================
    # 多模态图片输入（设计文档 §42 / §43）
    # ============================================================
    # 图片统一走「模型网关 OpenAI 兼容的 image_url」形态，不经视觉专用 SDK。
    # 原图只在单次模型调用的内存中存在，不进 state / 检查点 / 历史表 / 日志。
    image_enabled: bool = True                  # 图片输入总开关，默认关闭
    image_allowed_types: str = "image/jpeg,image/png,image/webp"  # 允许的图片 MIME 类型
    image_max_size_mb: int = 20                  # 单张原图大小上限（压缩前）
    image_max_count: int = 4                     # 单条消息最多附几张图
    image_normalize_max_side: int = 2048         # 长边上限（像素），超出等比缩小
    image_jpeg_quality: int = 85                 # JPEG 输出质量
    image_fetch_timeout_seconds: int = 15        # 读取原图超时（秒）
    image_caption_enabled: bool = True           # 知识库 / 任务分支是否先做图片转文字
    image_caption_model: str = ""                # 转文字模型，空 = 复用当前对话模型
    image_caption_max_chars: int = 600           # 单张图的文字提取长度上限
    image_caption_timeout_seconds: int = 8       # 图片转文字超时（秒）
    # 带图任务内层不挂 checkpointer（见 task_node），写操作无法走持久化中断审批，
    # 因此由同步确认中间件依据本轮用户文字决定是否允许执行。
    image_task_sync_write_confirm: bool = True   # 带图任务写操作是否需要同步确认

    # 限流与成本预算（docs/rate_limiting_design.md §15）
    # ============================================================
    # 计数全部落 Redis（8 个 worker 共享），本组只放阈值。除总开关外的字段均在
    # 请求路径上按次读取，可由 Nacos 热更。rate 单位统一为「每秒补充令牌数」。
    rate_limit_enabled: bool = True               # 限流总开关（False = 完全不限流，行为同改造前）
    rate_limit_dry_run: bool = True                # 观察模式：只打点不拒绝（灰度期校准阈值）
    rate_limit_fail_open: bool = True              # Redis 故障时放行；False = 故障即拒绝
    rate_limit_redis_timeout_ms: int = 300         # 单次限流脚本超时（毫秒），须远小于接口超时

    # ---- A 类：对话接口（用户级速率 + 并发流，另有接口级全局限速）----
    rate_limit_api_chat_enabled: bool = True
    rate_limit_api_chat_rate: float = 0.1667       # 10 r/min
    rate_limit_api_chat_burst: int = 5
    rate_limit_api_chat_concurrent: int = 2        # 单用户同时进行的对话流数
    rate_limit_api_chat_global_rate: float = 100.0 # 接口全局速率，保护 LLM 网关
    rate_limit_api_chat_global_burst: int = 50
    rate_limit_global_concurrent: int = 200        # 全站同时进行的对话流数

    # ---- B 类：文件清洗与分块 ----
    rate_limit_file_process_enabled: bool = True
    rate_limit_file_process_rate: float = 0.5      # 30 r/min
    rate_limit_file_process_burst: int = 10

    # ---- F 类：登录防爆破（按客户端 IP）----
    rate_limit_auth_login_enabled: bool = True
    rate_limit_auth_login_rate: float = 0.0833     # 5 r/min
    rate_limit_auth_login_burst: int = 2

    # ---- L2 成本预算：按用户 / 日的 token 配额 ----
    rate_limit_default_tier: str = "free"          # 用户档位：free | pro（暂未落 users 表，统一取默认档）
    rate_limit_daily_token_free: int = 100_000
    rate_limit_daily_token_pro: int = 1_000_000
    rate_limit_budget_mode: str = "warn"           # 超额策略：warn | reject | downgrade
    rate_limit_downgrade_model: str = "qwen-turbo" # downgrade 策略下切换到的轻量模型

    @property
    def redis_sentinel_node_list(self) -> list[tuple[str, int]]:
        """将逗号分隔的 Sentinel 节点串解析为 [(host, port), ...]（跳过非法项）。"""
        nodes: list[tuple[str, int]] = []
        for raw in (self.redis_sentinel_nodes or "").split(","):
            item = raw.strip()
            if not item:
                continue
            host, sep, port_str = item.rpartition(":")
            if not sep or not host:
                continue
            try:
                nodes.append((host, int(port_str)))
            except ValueError:
                continue
        return nodes

    @model_validator(mode="after")
    def _check_secrets(self) -> "Settings":
        """
        生产环境（`debug=False`）必须显式注入强 JWT 密钥。

        密钥只允许来自 `.env` / 环境变量：配置中心不承载任何密钥，代码里也不留
        可用的默认值。校验放在实例化期，让「忘记配」在启动瞬间暴露，而不是等
        线上用示例密钥签出的 token 被长期沿用。
        """
        insecure = {
            "",
            "lingxi-default-secret-key-change-in-production",
            "change-me",
            "secret",
            "123456",
        }
        if not self.debug and (self.jwt_secret_key or "").strip() in insecure:
            raise ValueError(
                "JWT_SECRET_KEY 未配置或仍为示例值：DEBUG=false 时必须通过环境变量注入强密钥"
            )
        return self


settings = Settings()
