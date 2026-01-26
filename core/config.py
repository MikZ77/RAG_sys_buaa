"""
配置文件
"""
import os
from pathlib import Path

# 将BASE_DIR设置为项目根目录（core的上一级），确保DATA_PATH和VECTOR_DB_PATH指向正确位置
BASE_DIR = Path(__file__).resolve().parent.parent

# 支持从.env文件加载配置
_env_file = BASE_DIR / ".env"
if os.path.exists(_env_file):
    with open(_env_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                # 只设置未存在的环境变量
                if key and key not in os.environ:
                    os.environ[key] = value

# 基本路径配置（全部使用绝对路径，便于在不同位置运行）
VECTOR_DB_PATH = os.environ.get("VECTOR_DB_PATH", str(BASE_DIR / "vector_db"))
DATA_PATH = os.environ.get("DATA_PATH", str(BASE_DIR / "data"))
CACHE_PATH = os.environ.get("CACHE_PATH", str(BASE_DIR / "cache"))

# Markdown 输入目录：PDF 转成的 markdown、MinerU 输出等。默认 data/markdown_n，
# 可通过 MARKDOWN_INPUT_DIR 或 DATA_PATH 间接指定，便于接上索引、增强、构建向量库等流程。
MARKDOWN_INPUT_DIR = os.environ.get(
    "MARKDOWN_INPUT_DIR",
    os.path.join(DATA_PATH, "markdown_n")
)

# Ground Truth 输出文件：generate_ground_truth 的默认输出，web_app 也从此路径读取。
# 默认 data/ground_truth.xlsx，可通过 GROUND_TRUTH_OUTPUT 覆盖。
GROUND_TRUTH_OUTPUT = os.environ.get(
    "GROUND_TRUTH_OUTPUT",
    os.path.join(DATA_PATH, "ground_truth.xlsx")
)

# 文档分块配置
CHUNK_STRATEGY = os.environ.get("CHUNK_STRATEGY", "semantic")
CHUNK_TARGET_TOKENS = int(os.environ.get("CHUNK_TARGET_TOKENS", "450"))
CHUNK_OVERLAP_TOKENS = int(os.environ.get("CHUNK_OVERLAP_TOKENS", "120"))
CHUNK_MIN_SENTENCES = int(os.environ.get("CHUNK_MIN_SENTENCES", "3"))
CHUNK_MAX_SENTENCES = int(os.environ.get("CHUNK_MAX_SENTENCES", "12"))
CHUNK_SIMILARITY_THRESHOLD = float(os.environ.get("CHUNK_SIMILARITY_THRESHOLD", "0.35"))

# Embedding配置
# EMBEDDING_BACKEND: local=本地模型(占磁盘) | custom=走 CUSTOM_LLM_API 的 /embeddings，省磁盘、按量付费
EMBEDDING_BACKEND = os.environ.get("EMBEDDING_BACKEND", "local")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
EMBEDDING_DIM = int(os.environ.get("EMBEDDING_DIM", "768"))
# custom 时使用，须与接口返回维度一致，例如 text-embedding-004=768, text-embedding-3-small=1536
CUSTOM_EMBEDDING_MODEL = os.environ.get("CUSTOM_EMBEDDING_MODEL", "text-embedding-004")
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") is not None else "cpu"

# Reranking配置
# huggingface=本地 bge-reranker(约1.1GB) | qwen|zhipu=在线 Rerank API(需对应 Key) | simple=不加载模型、按检索分排序，省磁盘
RERANK_MODEL = os.environ.get("RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_BACKEND = os.environ.get("RERANK_BACKEND", "huggingface")  # huggingface | qwen | zhipu | simple
QWEN_API_KEY = os.environ.get("QWEN_API_KEY") or os.environ.get("DASHSCOPE_API_KEY", "")
QWEN_RERANK_MODEL = os.environ.get("QWEN_RERANK_MODEL", "qwen3-rerank")
# 不设则按模型自动选：qwen3-rerank→国际 /compatible-api/v1/reranks，gte-rerank-v2→国内 /api/v1/services/rerank/text-rerank/text-rerank
QWEN_RERANK_ENDPOINT = os.environ.get("QWEN_RERANK_ENDPOINT", "")
ZHIPU_API_KEY = os.environ.get("ZHIPU_API_KEY", "")
ZHIPU_RERANK_MODEL = os.environ.get("ZHIPU_RERANK_MODEL", "rerank-13b")
ZHIPU_RERANK_ENDPOINT = os.environ.get(
    "ZHIPU_RERANK_ENDPOINT",
    "https://open.bigmodel.cn/api/paas/v4/rerank"
)
TOP_K = 5

# 混合检索：向量 top-k + BM25 top-k 合并去重后再 rerank。USE_HYBRID_RETRIEVAL=1 开启；RRF 的 k 默认 60
USE_HYBRID_RETRIEVAL = os.environ.get("USE_HYBRID_RETRIEVAL", "0") != "0"
RRF_K = int(os.environ.get("RRF_K", "60"))

# Query Rewrite配置
# 默认使用通过 https://api.gpt.ge 的 Gemini OpenAI兼容接口，模型名参考：
# https://api-gpt-ge.apifox.cn/210339408e0
REWRITE_LLM = os.environ.get("REWRITE_LLM", "gemini-2.5-pro")  # 或 "gpt-3.5-turbo", "claude-3-haiku"
REWRITE_PROMPT_TEMPLATE = """
你是一个专业的查询改写助手。请将用户的查询改写为更适合向量检索的形式。

要求：
1. **保持原问题的核心语义和关键信息不变**
2. 提取关键实体、数字、时间等具体信息
3. 使查询更适合语义检索（可以扩展同义词，但不要改变原意）
4. 如果原查询已经很清晰，可以直接返回原查询
5. **直接输出改写后的查询，不要有任何解释、说明或前缀**

原查询：{query}

改写后的查询（只输出查询内容，不要有其他文字）：
"""
REWRITE_WITH_CONTEXT_TEMPLATE = """
你是一个检索工程师。基于原始问题与检索到的内容，生成一个新的、更精准的检索查询。

原始问题：{original_query}
当前查询：{current_query}
检索迭代：第 {iteration} 轮

检索到的内容片段：
{context}

请返回一行没有引号的查询语句，保留关键实体并进一步聚焦于缺失信息。
"""

# Agentic Q&A配置
QA_LLM = os.environ.get("QA_LLM", "gemini-2.5-pro")  # 或 "gpt-4-turbo-preview", "claude-3-opus"
# 拼给 LLM 的上下文长度上限（按字符计）。表格等长 chunk 超长会被截断后保留前段，不再整段丢弃。表多/长文档建议 .env 设 8000～12000
MAX_CONTEXT_LENGTH = int(os.environ.get("MAX_CONTEXT_LENGTH", "4000"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "2000"))

# API配置（支持环境变量和.env文件）
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# 默认使用自定义OpenAI兼容API（指向 https://api.gpt.ge/v1）
# 该服务在 OpenAPI 文档中声明的 server 为 https://api.gpt.ge ，路径为 /v1/chat/completions
# 参考文档： https://api-gpt-ge.apifox.cn/210339408e0
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "custom")  # openai | anthropic | custom | gemini
CUSTOM_LLM_API_KEY = os.environ.get("CUSTOM_LLM_API_KEY", "")
# 默认指向 api.gpt.ge 的 OpenAI 兼容接口
CUSTOM_LLM_API_BASE = os.environ.get("CUSTOM_LLM_API_BASE", "https://api.gpt.ge/v1")
CUSTOM_QA_MODEL = os.environ.get("CUSTOM_QA_MODEL", "gemini-2.5-pro")
CUSTOM_REWRITE_MODEL = os.environ.get("CUSTOM_REWRITE_MODEL", "gemini-2.5-pro")

# Generative RAG配置
ENABLE_GENERATIVE_RAG = os.environ.get("ENABLE_GENERATIVE_RAG", "1") != "0"
GENERATIVE_MAX_LOOPS = int(os.environ.get("GENERATIVE_MAX_LOOPS", "4"))
GENERATIVE_MIN_DOCS = int(os.environ.get("GENERATIVE_MIN_DOCS", "1"))
GENERATIVE_CONFIDENCE_THRESHOLD = float(os.environ.get("GENERATIVE_CONFIDENCE_THRESHOLD", "0.55"))

# 本地LLM配置
USE_LOCAL_LLM = os.environ.get("USE_LOCAL_LLM", "0") != "0"
LOCAL_LLM_MODEL = os.environ.get("LOCAL_LLM_MODEL", "Qwen/Qwen2-0.5B-Instruct")
LOCAL_LLM_LOAD_IN_8BIT = os.environ.get("LOCAL_LLM_LOAD_IN_8BIT", "0") != "0"
LOCAL_LLM_LOAD_IN_4BIT = os.environ.get("LOCAL_LLM_LOAD_IN_4BIT", "0") != "0"

# 知识图谱配置
USE_KNOWLEDGE_GRAPH = os.environ.get("USE_KNOWLEDGE_GRAPH", "0") != "0"

# 实体别名：用于查询扩展与索引增强，使「QatarEnergy」与「QP」等可互相命中
# 格式 {"显示名/常用名": ["别名1", "别名2"]}，检索与 source 匹配时会双向展开
# 可通过 ENTITY_ALIASES_JSON 指向 JSON 文件覆盖（格式相同）
_ENTITY_ALIASES_DEFAULT = {
    "QatarEnergy": ["QP", "Qatar Petroleum"],
    "QP": ["QatarEnergy", "Qatar Petroleum"],
}
_aliases_path = os.environ.get("ENTITY_ALIASES_JSON", "").strip()
if _aliases_path and os.path.isfile(_aliases_path):
    try:
        import json
        with open(_aliases_path, "r", encoding="utf-8") as f:
            ENTITY_ALIASES = json.load(f)
    except Exception:
        ENTITY_ALIASES = _ENTITY_ALIASES_DEFAULT
else:
    ENTITY_ALIASES = _ENTITY_ALIASES_DEFAULT

# 查询扩展时跳过这些 key：若用户已搜「QP」，不再追加 QatarEnergy 等，避免稀释结果、把原本能命中的 QP 文档挤下去
# 仅对「QatarEnergy」等长名做扩展、补上 QP；搜 QP 时保持原查询。逗号分隔，如 QUERY_EXPAND_SKIP_KEYS=QP,ABC；置空则不对任何 key 跳过
_qesk = (os.environ.get("QUERY_EXPAND_SKIP_KEYS") if "QUERY_EXPAND_SKIP_KEYS" in os.environ else None) or "QP"
QUERY_EXPAND_SKIP_KEYS = frozenset() if not (_qesk or "").strip() else frozenset(
    k for k in (_qesk or "").split(",") if (k or "").strip()
) or frozenset({"QP"})

