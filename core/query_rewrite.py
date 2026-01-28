"""
Query Rewrite模块：查询重写，优化用户查询以便更好地检索
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from . import config
from .llm_client import LLMClient, LLMSettings


class QueryRewriter:
    def __init__(
        self,
        llm_type: str = None,
        api_key: str = None,
        llm_settings: LLMSettings | None = None,
    ):
        """
        初始化查询重写器
        
        Args:
            llm_type: LLM类型，"openai"、"anthropic"、"gemini"或"custom"
            api_key: API密钥
        """
        self.llm_type = llm_type or config.LLM_PROVIDER
        if llm_settings is None:
            llm_settings = LLMSettings(
                provider=self.llm_type,
                model=self._resolve_model_name(),
                api_key=api_key,
                max_tokens=config.REWRITE_MAX_TOKENS,
                temperature=0.3,
            )
        self.client = LLMClient(llm_settings)
        # 保存 max_tokens 以便在调用时使用
        self.max_tokens = llm_settings.max_tokens or config.REWRITE_MAX_TOKENS
    
    def rewrite(self, query: str, context: Dict = None) -> str:
        """
        重写查询
        
        Args:
            query: 原始查询
            context: 可选的上下文信息
            
        Returns:
            重写后的查询
        """
        prompt = self._build_prompt(query, context)
        
        response = self.client.chat(
            messages=[
                {
                    "role": "system",
                    "content": "你是一个专业的查询改写助手。直接输出改写后的查询，不要有任何解释、说明或前缀。只输出查询内容本身。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=self.max_tokens,
        )
        rewritten_query = response["content"].strip()
        
        # 清理可能的解释性前缀
        # 移除常见的解释性开头
        prefixes_to_remove = [
            "为了获得更精准的检索结果，",
            "为了获得更精准的搜索结果，",
            "为了获得更精准的检索结果",
            "为了获得更精准的搜索结果",
            "改写后的查询：",
            "改写后的查询是：",
            "改写为：",
            "改写为：",
        ]
        for prefix in prefixes_to_remove:
            if rewritten_query.startswith(prefix):
                rewritten_query = rewritten_query[len(prefix):].strip()
        
        # 如果结果为空或太短，返回原查询
        if not rewritten_query or len(rewritten_query) < 3:
            return query.strip()
        
        return rewritten_query

    def rewrite_with_context(
        self,
        original_query: str,
        current_query: str,
        retrieved_docs: List[Tuple[str, float, Dict]],
        iteration: int,
    ) -> str:
        """
        在生成式RAG循环中基于上下文进行新的检索查询
        """
        context_preview = []
        for idx, (doc, score, meta) in enumerate(retrieved_docs, 1):
            section = meta.get("section") if isinstance(meta, dict) else ""
            context_preview.append(
                f"片段{idx} (相似度 {score:.3f}) [{section or '未知章节'}]: {doc[:400]}"
            )
        prompt = config.REWRITE_WITH_CONTEXT_TEMPLATE.format(
            original_query=original_query,
            current_query=current_query,
            iteration=iteration + 1,
            context="\n".join(context_preview),
        )
        response = self.client.chat(
            messages=[
                {
                    "role": "system",
                    "content": "你是一个检索工程师。直接输出新的检索查询，不要有任何解释、说明或前缀。只输出查询内容本身，不要包含引号。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=self.max_tokens,
        )
        new_query = response["content"].strip().strip('"').strip("'")
        
        # 清理可能的解释性前缀
        prefixes_to_remove = [
            "为了获得更精准的检索结果，",
            "为了获得更精准的搜索结果，",
            "新的检索查询：",
            "新的检索查询是：",
            "生成的新查询：",
        ]
        for prefix in prefixes_to_remove:
            if new_query.startswith(prefix):
                new_query = new_query[len(prefix):].strip()
        
        # 如果结果为空或太短，返回当前查询
        if not new_query or len(new_query) < 3:
            return current_query.strip()
        
        return new_query
    
    def _build_prompt(self, query: str, context: Dict = None) -> str:
        """
        构建提示词
        
        Args:
            query: 原始查询
            context: 上下文信息
            
        Returns:
            完整的提示词
        """
        base_prompt = config.REWRITE_PROMPT_TEMPLATE.format(query=query)
        
        if context:
            context_str = "\n\n上下文信息:\n" + str(context)
            return base_prompt + context_str
        
        return base_prompt

    @staticmethod
    def _resolve_model_name() -> str:
        if config.LLM_PROVIDER == "custom":
            return config.CUSTOM_REWRITE_MODEL or config.REWRITE_LLM
        return config.REWRITE_LLM


class SimpleQueryRewriter:
    """
    简单的查询重写器，无需调用LLM
    """
    
    def rewrite(self, query: str, **kwargs) -> str:
        """
        简单的查询处理
        
        Args:
            query: 原始查询
            **kwargs: 其他参数
            
        Returns:
            处理后的查询
        """
        # 去除多余空格
        query = " ".join(query.split())
        
        # 可以在这里添加更多简单处理
        # 例如：添加同义词、去除停用词等
        
        return query
    
    def expand(self, query: str) -> list:
        """
        查询扩展
        
        Args:
            query: 原始查询
            
        Returns:
            扩展后的查询列表
        """
        # 简单的查询扩展
        expanded_queries = [query]
        
        # 可以添加更多扩展策略
        # 例如：添加相关术语、生成不同表达方式等
        
        return expanded_queries


if __name__ == "__main__":
    # 测试代码
    print("测试Simple Query Rewriter...")
    simple_rewriter = SimpleQueryRewriter()
    
    query = "  如何学习  Python 编程  "
    rewritten = simple_rewriter.rewrite(query)
    print(f"原始查询: {query}")
    print(f"重写后: {rewritten}")
    
    expanded = simple_rewriter.expand(query)
    print(f"\n扩展查询:")
    for i, q in enumerate(expanded, 1):
        print(f"{i}. {q}")
    
    # 如果配置了API密钥，可以测试LLM版本
    if config.OPENAI_API_KEY or config.ANTHROPIC_API_KEY:
        print("\n\n测试LLM Query Rewriter...")
        llm_type = "openai" if config.OPENAI_API_KEY else "anthropic"
        rewriter = QueryRewriter(llm_type=llm_type)
        
        query = "我想知道机器学习"
        rewritten = rewriter.rewrite(query)
        print(f"原始查询: {query}")
        print(f"重写后: {rewritten}")

