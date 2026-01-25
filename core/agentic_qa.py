"""
Agentic Q&A模块：代理式问答，基于检索结果生成答案
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import json

from . import config
from .llm_client import LLMClient, LLMSettings


@dataclass
class QAResult:
    """LLM返回的结构化结果"""

    answer: str
    answerable: bool
    confidence: float
    followup_query: str | None = None


class AgenticQA:
    def __init__(
        self,
        llm_type: str = None,
        api_key: str = None,
        llm_settings: LLMSettings | None = None,
    ):
        """
        初始化代理式问答系统
        
        Args:
            llm_type: LLM类型，"openai"、"anthropic"、"gemini"或"custom"
            api_key: API密钥
        """
        self.llm_type = llm_type or config.LLM_PROVIDER
        self.max_context_length = config.MAX_CONTEXT_LENGTH
        self.max_tokens = config.MAX_TOKENS

        if llm_settings is None:
            llm_settings = LLMSettings(
                provider=self.llm_type,
                model=self._resolve_model_name(),
                api_key=api_key,
                max_tokens=self.max_tokens,
            )

        self.client = LLMClient(settings=llm_settings)
    
    def generate_answer(
        self, query: str, retrieved_docs: List[Tuple[str, float, Dict]]
    ) -> QAResult:
        """
        基于检索文档生成答案
        
        Args:
            query: 用户查询
            retrieved_docs: 检索到的文档列表，每个元素为(文档, 分数, 元数据)
            
        Returns:
            生成的答案
        """
        # 构建上下文
        context = self._build_context(retrieved_docs)
        
        # 构建提示词
        prompt = self._build_prompt(query, context)
        
        # 调用LLM生成答案
        response = self.client.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一个专业的企业年报分析助手。"
                        "请严格依据提供的文档片段回答问题。"
                        "回答要求："
                        "1. 详略得当：关键信息要详细，次要信息可简要概括"
                        "2. 结构清晰：使用段落、列表等方式组织答案"
                        "3. 数据准确：引用具体数字、表格内容时要准确"
                        "4. 来源明确：在答案中适当提及信息来源"
                        "5. 当信息不足时，返回 answerable=false，并提供 followup_query 以便重新检索"
                        "输出JSON，包含: answerable(bool), answer(str), confidence(float,0-1), followup_query(str|可为空)。"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.4,
            max_tokens=self.max_tokens,
        )

        return self._parse_response(response["content"])
    
    def _build_context(self, retrieved_docs: List[Tuple[str, float, Dict]]) -> str:
        """
        构建上下文字符串
        
        Args:
            retrieved_docs: 检索到的文档列表
            
        Returns:
            上下文字符串
        """
        context_parts = []
        tokens_budget = self.max_context_length

        for i, (doc, score, metadata) in enumerate(retrieved_docs, 1):
            snippet = doc.strip()
            meta_str = self._format_metadata(metadata)
            block = f"文档 {i} (相似度 {score:.4f}) {meta_str}\n{snippet}\n"
            if len(block) > tokens_budget:
                # 表格等长 chunk 原逻辑会直接 break 丢弃；改为截断后塞入，至少把表头/前几行送给 LLM
                if tokens_budget > 200:
                    take = tokens_budget - 100
                    trunc = block[:take]
                    last_n = trunc.rfind("\n")
                    if last_n > take * 0.5:
                        trunc = trunc[: last_n + 1]
                    context_parts.append(trunc + "\n[因上下文长度限制，此处有截断]\n")
                break
            tokens_budget -= len(block)
            context_parts.append(block)

        return "\n---\n".join(context_parts)
    
    def _build_prompt(self, query: str, context: str) -> str:
        """
        构建提示词
        
        Args:
            query: 用户查询
            context: 检索到的文档上下文
            
        Returns:
            完整的提示词
        """
        prompt = f"""请基于以下检索到的文档回答用户的问题。

要求：
1. 答案要详略得当：核心信息详细说明，辅助信息简要概括
2. 如果文档中包含表格数据，请准确提取并呈现
3. 如果文档中包含图片描述，请一并说明
4. 使用清晰的段落结构和列表组织答案
5. 在答案中适当引用数据来源（如"根据文档X"）

检索到的相关文档：
{context}

用户问题：{query}

如果信息不足，请设置 answerable=false，并在 followup_query 中给出更好的检索查询建议。

请仅返回JSON，例如：
{{
  "answerable": true,
  "answer": "根据检索到的文档，...\\n\\n主要信息：\\n1. ...\\n2. ...\\n\\n详细说明：...",
  "confidence": 0.82,
  "followup_query": ""
}}"""

        return prompt

    def _parse_response(self, content: str) -> QAResult:
        """解析LLM返回的JSON"""
        cleaned = content.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`").strip()
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()

        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            # 回退：直接返回文本，但标记为不可置信
            return QAResult(
                answer=cleaned,
                answerable=True,
                confidence=0.5,
            )

        return QAResult(
            answer=payload.get("answer", "").strip(),
            answerable=bool(payload.get("answerable", False)),
            confidence=float(payload.get("confidence", 0.0)),
            followup_query=payload.get("followup_query"),
        )

    @staticmethod
    def _format_metadata(metadata: Dict) -> str:
        if not metadata:
            return ""
        source = metadata.get("source") or metadata.get("file_path") or ""
        section = metadata.get("section") or metadata.get("title") or ""
        extra = f" | 来源: {source}" if source else ""
        extra += f" | 节点: {section}" if section else ""
        return extra

    @staticmethod
    def _resolve_model_name() -> str:
        if config.LLM_PROVIDER == "custom":
            return config.CUSTOM_QA_MODEL or config.QA_LLM
        return config.QA_LLM


if __name__ == "__main__":
    # 测试代码
    if config.OPENAI_API_KEY or config.ANTHROPIC_API_KEY:
        print("测试Agentic Q&A...")
        
        llm_type = "openai" if config.OPENAI_API_KEY else "anthropic"
        qa = AgenticQA(llm_type=llm_type)
        
        query = "什么是深度学习"
        retrieved_docs = [
            ("深度学习是机器学习的一个子领域，使用神经网络进行学习。", 0.95, {}),
            ("神经网络由多个层组成，每一层处理不同的特征。", 0.88, {}),
            ("深度学习在图像识别、自然语言处理等领域有广泛应用。", 0.82, {})
        ]
        
        answer = qa.generate_answer(query, retrieved_docs)
        print(f"问题: {query}")
        print(f"\n答案:\n{answer}")
    else:
        print("请配置API密钥以测试Agentic Q&A功能")

