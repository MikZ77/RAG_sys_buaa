"""
Embedding模块：用于将文本转换为向量
"""
from sentence_transformers import SentenceTransformer
import torch
import numpy as np
from typing import List, Union
from . import config


class EmbeddingModel:
    def __init__(self, model_name: str = None, device: str = None):
        """
        初始化embedding模型
        
        Args:
            model_name: 模型名称，默认使用config中的配置
            device: 设备，默认使用config中的配置
        """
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


if __name__ == "__main__":
    # 测试代码
    embedding_model = EmbeddingModel()
    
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

