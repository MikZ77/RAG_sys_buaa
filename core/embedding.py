"""
Embedding模块：用于将文本转换为向量
支持 local（本地 SentenceTransformer）和 custom（走 CUSTOM_LLM_API 的 /embeddings，省磁盘）
"""
from __future__ import annotations

import numpy as np
from typing import List, Union

from . import config

try:
    import requests
    _HAS_REQUESTS = True
except ImportError:
    _HAS_REQUESTS = False


class CustomAPIEmbedding:
    """
    通过 CUSTOM_LLM_API_BASE 的 /embeddings 接口做向量化，与 CUSTOM_LLM_API_KEY 等统一配置。
    要求 API 兼容 OpenAI /v1/embeddings；若使用 api.gpt.ge，需支持对应 embedding 模型名。
    """

    def __init__(self):
        if not _HAS_REQUESTS:
            raise RuntimeError("custom embedding 需要 requests，请安装: pip install requests")
        if not (config.CUSTOM_LLM_API_KEY and config.CUSTOM_LLM_API_BASE):
            raise ValueError(
                "EMBEDDING_BACKEND=custom 时需设置 CUSTOM_LLM_API_KEY、CUSTOM_LLM_API_BASE；"
                "且 EMBEDDING_DIM 须与接口返回维度一致（如 text-embedding-004=768）"
            )
        self._api_key = config.CUSTOM_LLM_API_KEY
        base = config.CUSTOM_LLM_API_BASE.rstrip("/")
        self._url = base + "/embeddings" if "/embeddings" not in base.lower() else base
        self._model = config.CUSTOM_EMBEDDING_MODEL
        self.embedding_dim = config.EMBEDDING_DIM

    def _post(self, inp: Union[str, List[str]]) -> np.ndarray:
        payload = {"model": self._model, "input": inp}
        # text-embedding-v4 等支持 64–2048 自定义维度，按 EMBEDDING_DIM 传入
        if 64 <= self.embedding_dim <= 2048:
            payload["dimensions"] = self.embedding_dim
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        r = requests.post(self._url, json=payload, headers=headers, timeout=120)
        if r.status_code != 200:
            body = r.text
            try:
                j = r.json()
                body = j.get("error", j) if isinstance(j, dict) else j
            except Exception:
                pass
            raise RuntimeError(
                f"Embedding API 请求失败 {r.status_code}，url={self._url}，model={self._model}，响应: {body}"
            ) from None
        data = r.json()
        items = data.get("data") or []
        out = np.array([x["embedding"] for x in items], dtype="float32")
        if out.size and self.embedding_dim != out.shape[1]:
            self.embedding_dim = out.shape[1]
        return out

    def encode(
        self,
        texts: Union[str, List[str]],
        convert_to_numpy: bool = True,
        **kwargs,
    ) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype="float32")
        # 分批；api.gpt.ge / Qwen embedding 单次 input 条数上限 10
        batch_size = 10
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            all_embs.append(self._post(batch))
        return np.vstack(all_embs)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode(query, convert_to_numpy=True)

    def encode_documents(self, documents: List[str]) -> np.ndarray:
        return self.encode(documents, convert_to_numpy=True)


class EmbeddingModel:
    def __init__(self, model_name: str = None, device: str = None):
        """
        初始化本地 embedding 模型（SentenceTransformer）
        """
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.device = device or config.DEVICE
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
    def encode(self, texts: Union[str, List[str]], convert_to_numpy: bool = True) -> np.ndarray:
        """
        将文本编码为向量
        
        Args:
            texts: 单个文本或文本列表
            convert_to_numpy: 是否转换为numpy数组
            
        Returns:
            向量数组
        """
        if isinstance(texts, str):
            texts = [texts]
        
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=convert_to_numpy
        )
        
        return embeddings
    
    def encode_query(self, query: str) -> np.ndarray:
        """
        编码查询文本
        
        Args:
            query: 查询文本
            
        Returns:
            查询向量
        """
        return self.encode(query, convert_to_numpy=True)
    
    def encode_documents(self, documents: List[str]) -> np.ndarray:
        """
        编码文档列表
        
        Args:
            documents: 文档列表
            
        Returns:
            文档向量矩阵
        """
        return self.encode(documents, convert_to_numpy=True)


def get_embedding_model(model_name: str = None, device: str = None):
    """
    按 config.EMBEDDING_BACKEND 返回 local（EmbeddingModel）或 custom（CustomAPIEmbedding）。
    统一入口，便于省磁盘时切到在线 API。
    """
    if (getattr(config, "EMBEDDING_BACKEND", "local") or "local").strip().lower() == "custom":
        return CustomAPIEmbedding()
    return EmbeddingModel(model_name=model_name, device=device)


if __name__ == "__main__":
    embedding_model = get_embedding_model()
    
    # 测试单个文本
    text = "这是一个测试文本"
    vector = embedding_model.encode(text)
    print(f"文本: {text}")
    print(f"向量维度: {vector.shape}")
    print(f"向量前5维: {vector[0][:5]}")
    
    # 测试多个文本
    texts = [
        "第一个文档",
        "第二个文档",
        "第三个文档"
    ]
    vectors = embedding_model.encode(texts)
    print(f"\n多个文本向量形状: {vectors.shape}")

