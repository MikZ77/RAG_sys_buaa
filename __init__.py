"""
RAG系统：完整的检索增强生成系统
"""
# 向后兼容：从app模块导入RAGSystem
from app.main import RAGSystem

# 导出核心组件以便直接使用
from core import (
    EmbeddingModel,
    VectorDB,
    LLMClient,
    LLMSettings,
    LocalLLMClient,
    create_reranker,
    SimpleReranker,
    QueryRewriter,
    SimpleQueryRewriter,
    AgenticQA,
    QAResult,
)

# 导出其他模块
from document import DocumentProcessor
from kg import KnowledgeGraph
from finetuning import (
    EmbeddingFineTuner,
    RerankerFineTuner,
    FineTuningDataset,
)

__all__ = [
    # 主系统
    'RAGSystem',
    # 核心组件
    'EmbeddingModel',
    'VectorDB',
    'LLMClient',
    'LLMSettings',
    'LocalLLMClient',
    'create_reranker',
    'SimpleReranker',
    'QueryRewriter',
    'SimpleQueryRewriter',
    'AgenticQA',
    'QAResult',
    # 文档处理
    'DocumentProcessor',
    # 知识图谱
    'KnowledgeGraph',
    # 微调
    'EmbeddingFineTuner',
    'RerankerFineTuner',
    'FineTuningDataset',
]
