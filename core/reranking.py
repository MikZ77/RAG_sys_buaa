"""
Reranking模块：对检索结果进行重排序
"""
from __future__ import annotations

import json
from typing import List, Tuple

import requests
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import config


class HuggingFaceReranker:
    def __init__(self, model_name: str = None, device: str = None):
        """
        初始化reranking模型
        
        Args:
            model_name: 模型名称，默认使用config中的配置
            device: 设备，默认使用config中的配置
        """
        self.model_name = model_name or config.RERANK_MODEL
        self.device = device or config.DEVICE
        
        # 加载模型和tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        
    def rerank(self, query: str, documents: List[str], top_k: int = None) -> List[Tuple[str, float]]:
        """
        对文档进行重排序
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回top k个结果，None表示返回所有
            
        Returns:
            重排序后的结果列表，每个元素为(文档, 分数)
        """
        top_k = top_k or len(documents)
        
        # 计算每个文档的分数
        scores = []
        with torch.no_grad():
            for doc in documents:
                inputs = self.tokenizer.encode_plus(
                    query,
                    doc,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                ).to(self.device)

                score = self.model(**inputs).logits[0][0].item()
                scores.append(score)
        
        # 按分数排序
        doc_scores = list(zip(documents, scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        
        return doc_scores[:top_k]


class QwenAPIReranker:
    """
    调用千问DashScope Rerank API
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        endpoint: str | None = None,
    ):
        self.api_key = api_key or config.QWEN_API_KEY
        self.model_name = model_name or config.QWEN_RERANK_MODEL
        ep = endpoint or config.QWEN_RERANK_ENDPOINT
        if ep:
            self.endpoint = ep
        elif (self.model_name or "").lower() == "gte-rerank-v2":
            self.endpoint = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
        else:
            # qwen3-rerank 仅在国际(新加坡)，需对应区域的 API Key
            self.endpoint = "https://dashscope-intl.aliyuncs.com/compatible-api/v1/reranks"
        if not self.api_key:
            raise ValueError("缺少 Qwen Rerank API Key")

    def rerank(self, query: str, documents: List[str], top_k: int = None) -> List[Tuple[str, float]]:
        top_k = top_k or len(documents)
        # qwen3-rerank: query/documents/top_n 与 model 同级，无 input、无 parameters；gte-rerank-v2: 用 input + parameters
        use_input = (self.model_name or "").lower() == "gte-rerank-v2"
        if use_input:
            payload = {
                "model": self.model_name,
                "input": {"query": query, "documents": documents},
                "parameters": {"top_n": top_k},
            }
        else:
            payload = {
                "model": self.model_name or "qwen3-rerank",
                "query": query,
                "documents": documents,
                "top_n": top_k,
            }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response = requests.post(
            self.endpoint,
            headers=headers,
            data=json.dumps(payload),
            timeout=60,
        )
        if response.status_code != 200:
            try:
                err = response.json()
            except Exception:
                err = response.text
            raise RuntimeError(
                f"Qwen Rerank API 请求失败 {response.status_code}，model={self.model_name}，响应: {err}"
            ) from None
        data = response.json()

        results = data.get("output", {}).get("results") or data.get("results") or []
        scored = []
        for result in results:
            text = result.get("text")
            if not text:
                doc = result.get("document")
                text = doc.get("text") if isinstance(doc, dict) else (doc if isinstance(doc, str) else None)
            if not text:
                idx = result.get("index")
                if idx is not None and 0 <= idx < len(documents):
                    text = documents[idx]
            score = result.get("score") or result.get("relevance_score") or 0.0
            if text:
                scored.append((text, float(score)))

        if not scored:
            return list(zip(documents, [0.0] * len(documents)))[:top_k]

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class ZhipuAPIReranker:
    """
    调用智谱AI官方Rerank API
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        endpoint: str | None = None,
    ):
        self.api_key = api_key or config.ZHIPU_API_KEY
        self.model_name = model_name or config.ZHIPU_RERANK_MODEL
        self.endpoint = endpoint or config.ZHIPU_RERANK_ENDPOINT
        if not self.api_key:
            raise ValueError("缺少 Zhipu Rerank API Key")

    def rerank(self, query: str, documents: List[str], top_k: int = None) -> List[Tuple[str, float]]:
        top_k = top_k or len(documents)
        payload = {
            "model": self.model_name,
            "query": query,
            "documents": [{"id": str(i), "text": doc} for i, doc in enumerate(documents)],
            "top_n": top_k,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response = requests.post(
            self.endpoint,
            headers=headers,
            data=json.dumps(payload),
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()

        results = (
            data.get("data")
            or data.get("output", {}).get("results")
            or data.get("results")
            or []
        )
        scored = []
        for result in results:
            idx = result.get("index") or result.get("id")
            if isinstance(idx, str) and idx.isdigit():
                idx = int(idx)
            score = result.get("relevance_score") or result.get("score") or 0.0
            if idx is not None and 0 <= int(idx) < len(documents):
                scored.append((documents[int(idx)], float(score)))

        if not scored:
            return list(zip(documents, [0.0] * len(documents)))[:top_k]

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class SimpleReranker:
    """
    简单的重排序器，基于原始相似度分数
    """
    def __init__(self, alpha: float = 1.0):
        """
        初始化
        
        Args:
            alpha: 调整系数，用于微调重排序强度
        """
        self.alpha = alpha
    
    def rerank(self, results: List[Tuple[str, float, dict]], top_k: int = None) -> List[Tuple[str, float, dict]]:
        """
        简单重排序（基于已有分数）
        
        Args:
            results: 搜索结果列表，每个元素为(文档, 分数, 元数据)
            top_k: 返回top k个结果
            
        Returns:
            重排序后的结果
        """
        top_k = top_k or len(results)
        
        # 按分数排序并返回top_k
        sorted_results = sorted(results, key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]


def create_reranker():
    backend = config.RERANK_BACKEND.lower()
    if backend == "qwen":
        try:
            return QwenAPIReranker()
        except ValueError as exc:
            print(f"Qwen rerank初始化失败，回退到HuggingFace: {exc}")
    elif backend == "zhipu":
        try:
            return ZhipuAPIReranker()
        except ValueError as exc:
            print(f"Zhipu rerank初始化失败，回退到HuggingFace: {exc}")
    elif backend == "simple":
        return SimpleReranker()

    try:
        return HuggingFaceReranker()
    except Exception as exc:
        print(f"HuggingFace reranker初始化失败，改用SimpleReranker: {exc}")
        return SimpleReranker()


class Reranker(HuggingFaceReranker):
    """向后兼容"""

    pass


if __name__ == "__main__":
    # 测试代码
    query = "什么是机器学习"
    documents = [
        "机器学习是人工智能的技术之一",
        "人工智能包括机器学习",
        "深度学习是机器学习的一个分支",
        "自然语言处理使用机器学习的算法"
    ]
    
    # 测试Reranker
    print("使用BERT-based Reranker...")
    reranker = Reranker()
    ranked_docs = reranker.rerank(query, documents, top_k=3)
    
    print(f"\n查询: {query}")
    print("\n重排序结果:")
    for i, (doc, score) in enumerate(ranked_docs, 1):
        print(f"{i}. {doc} (分数: {score:.4f})")
    
    # 测试SimpleReranker
    print("\n\n使用Simple Reranker...")
    simple_reranker = SimpleReranker()
    results = [(doc, 0.5 + i*0.1, {}) for i, doc in enumerate(documents)]
    ranked_results = simple_reranker.rerank(results, top_k=2)
    
    print(f"\n查询: {query}")
    print("\n重排序结果:")
    for i, (doc, score, meta) in enumerate(ranked_results, 1):
        print(f"{i}. {doc} (分数: {score:.4f})")

