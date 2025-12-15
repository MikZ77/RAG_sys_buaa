"""
模型微调模块：支持对embedding模型和reranker模型进行微调
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from sentence_transformers import InputExample, SentenceTransformer, losses
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from torch.utils.data import DataLoader

import sys
import os
# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from core import config


@dataclass
class FineTuningDataset:
    """微调数据集"""
    
    queries: List[str]
    documents: List[str]
    labels: List[int]  # 每个query对应的相关document索引列表
    metadata: Optional[List[Dict]] = None
    
    def to_examples(self) -> List[InputExample]:
        """转换为SentenceTransformers的InputExample格式"""
        examples = []
        for query_idx, query in enumerate(self.queries):
            for doc_idx in self.labels[query_idx]:
                if doc_idx < len(self.documents):
                    examples.append(
                        InputExample(
                            texts=[query, self.documents[doc_idx]],
                            label=1.0,
                        )
                    )
        return examples


class EmbeddingFineTuner:
    """Embedding模型微调器"""
    
    def __init__(
        self,
        base_model: str = None,
        output_path: str = None,
        device: str = None,
    ):
        """
        初始化微调器
        
        Args:
            base_model: 基础模型名称
            output_path: 微调后模型保存路径
            device: 设备
        """
        self.base_model = base_model or config.EMBEDDING_MODEL
        self.output_path = output_path or os.path.join(
            config.CACHE_PATH, "fine_tuned_embedding"
        )
        self.device = device or config.DEVICE
        
        os.makedirs(self.output_path, exist_ok=True)
    
    def fine_tune(
        self,
        dataset: FineTuningDataset,
        epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        warmup_steps: int = 100,
    ):
        """
        微调embedding模型
        
        Args:
            dataset: 微调数据集
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            warmup_steps: warmup步数
        """
        print(f"正在加载基础模型: {self.base_model}")
        model = SentenceTransformer(self.base_model, device=self.device)
        
        # 准备数据
        examples = dataset.to_examples()
        print(f"训练样本数: {len(examples)}")
        
        # 创建数据加载器
        train_dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)
        
        # 定义损失函数（使用对比学习）
        train_loss = losses.CosineSimilarityLoss(model)
        
        # 训练
        print("开始微调...")
        model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=warmup_steps,
            output_path=self.output_path,
            show_progress_bar=True,
        )
        
        print(f"✓ 微调完成，模型已保存到 {self.output_path}")
        return model
    
    def load_fine_tuned_model(self) -> SentenceTransformer:
        """加载微调后的模型"""
        if not os.path.exists(self.output_path):
            raise ValueError(f"微调模型不存在: {self.output_path}")
        
        return SentenceTransformer(self.output_path, device=self.device)


class RerankerFineTuner:
    """Reranker模型微调器"""
    
    def __init__(
        self,
        base_model: str = None,
        output_path: str = None,
        device: str = None,
    ):
        """
        初始化微调器
        
        Args:
            base_model: 基础模型名称
            output_path: 微调后模型保存路径
            device: 设备
        """
        self.base_model = base_model or config.RERANK_MODEL
        self.output_path = output_path or os.path.join(
            config.CACHE_PATH, "fine_tuned_reranker"
        )
        self.device = device or config.DEVICE
        
        os.makedirs(self.output_path, exist_ok=True)
    
    def fine_tune(
        self,
        dataset: FineTuningDataset,
        epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        warmup_steps: int = 100,
    ):
        """
        微调reranker模型
        
        Args:
            dataset: 微调数据集
            epochs: 训练轮数
            batch_size: 批次大小
            learning_rate: 学习率
            warmup_steps: warmup步数
        """
        print(f"正在加载基础模型: {self.base_model}")
        model = SentenceTransformer(self.base_model, device=self.device)
        
        # 准备数据
        examples = dataset.to_examples()
        print(f"训练样本数: {len(examples)}")
        
        # 创建数据加载器
        train_dataloader = DataLoader(examples, shuffle=True, batch_size=batch_size)
        
        # 定义损失函数（使用对比学习）
        train_loss = losses.CosineSimilarityLoss(model)
        
        # 训练
        print("开始微调...")
        model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=warmup_steps,
            output_path=self.output_path,
            show_progress_bar=True,
        )
        
        print(f"✓ 微调完成，模型已保存到 {self.output_path}")
        return model
    
    def load_fine_tuned_model(self):
        """加载微调后的模型"""
        if not os.path.exists(self.output_path):
            raise ValueError(f"微调模型不存在: {self.output_path}")
        
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        tokenizer = AutoTokenizer.from_pretrained(self.output_path)
        model = AutoModelForSequenceClassification.from_pretrained(self.output_path)
        model.to(self.device)
        model.eval()
        
        return model, tokenizer


def create_finetuning_dataset_from_qa_pairs(
    qa_pairs: List[Tuple[str, str, List[str]]],
) -> FineTuningDataset:
    """
    从问答对创建微调数据集
    
    Args:
        qa_pairs: 问答对列表，每个元素为(问题, 答案, [相关文档列表])
        
    Returns:
        微调数据集
    """
    queries = []
    documents = []
    labels = []
    
    # 构建文档索引
    doc_to_idx = {}
    for query, answer, relevant_docs in qa_pairs:
        queries.append(query)
        doc_indices = []
        
        for doc in relevant_docs:
            if doc not in doc_to_idx:
                doc_to_idx[doc] = len(documents)
                documents.append(doc)
            doc_indices.append(doc_to_idx[doc])
        
        labels.append(doc_indices)
    
    return FineTuningDataset(queries=queries, documents=documents, labels=labels)


def load_finetuning_dataset_from_file(file_path: str) -> FineTuningDataset:
    """
    从文件加载微调数据集
    
    文件格式：JSON，包含queries, documents, labels
    """
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    return FineTuningDataset(
        queries=data["queries"],
        documents=data["documents"],
        labels=data["labels"],
        metadata=data.get("metadata"),
    )


if __name__ == "__main__":
    # 测试代码
    print("测试微调模块...")
    
    # 创建测试数据集
    qa_pairs = [
        (
            "中国石油2024年的储量是多少？",
            "根据年报，中国石油2024年的储量为...",
            ["文档1内容", "文档2内容"],
        ),
        (
            "中石化的产量情况如何？",
            "中石化2024年产量为...",
            ["文档3内容"],
        ),
    ]
    
    dataset = create_finetuning_dataset_from_qa_pairs(qa_pairs)
    print(f"数据集: {len(dataset.queries)} 个查询，{len(dataset.documents)} 个文档")
    
    # 注意：实际微调需要GPU和较长时间，这里仅演示接口
    print("微调接口已就绪，可以使用 fine_tune() 方法进行微调")

