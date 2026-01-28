"""
VectorDB模块：向量数据库，使用 ChromaDB（HNSW 索引）实现持久化检索
"""
from __future__ import annotations

import os
import uuid
from typing import Dict, List, Tuple

import chromadb
import numpy as np
from chromadb.config import Settings

from . import config


class VectorDB:
    def __init__(self, db_path: str = None, embedding_dim: int = None, collection_name: str = "rag_documents"):
        """
        初始化向量数据库（ChromaDB 持久化，HNSW 近似最近邻）
        """
        self.db_path = os.path.abspath(db_path or config.VECTOR_DB_PATH)
        os.makedirs(self.db_path, exist_ok=True)

        self.embedding_dim = embedding_dim or config.EMBEDDING_DIM
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(
            path=self.db_path,
            settings=Settings(
                anonymized_telemetry=False,
            ),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        # 旧实现用自增 doc_{n} 作为 id；在发生 delete 后，count() 会回退，
        # 再用 doc_{count} 继续 add 会与历史 id 撞车，导致 add 失败或行为异常。
        # 这里保留字段仅用于兼容，但 add 时不再依赖它。
        self._id_counter = self.collection.count()
    
    def delete_by_file_path(self, file_path: str) -> int:
        """
        根据文件路径删除所有相关的文档
        
        Args:
            file_path: 文件路径（可以是完整路径或部分路径）
            
        Returns:
            删除的文档数量
        """
        try:
            # 获取所有文档的ID和metadata
            all_data = self.collection.get(include=["metadatas"])
            ids_to_delete = []
            
            file_path_lower = file_path.lower()
            for i, meta in enumerate(all_data.get("metadatas", [])):
                if not isinstance(meta, dict):
                    continue
                meta_file_path = (meta.get("file_path") or "").lower()
                if file_path_lower in meta_file_path or meta_file_path in file_path_lower:
                    # 需要获取对应的ID
                    all_ids = all_data.get("ids", [])
                    if i < len(all_ids):
                        ids_to_delete.append(all_ids[i])
            
            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                return len(ids_to_delete)
            return 0
        except Exception as e:
            print(f"删除文档时出错: {e}")
            return 0
    
    def delete_by_source(self, source: str) -> int:
        """
        根据source删除所有相关的文档
        
        Args:
            source: 来源名称
            
        Returns:
            删除的文档数量
        """
        try:
            # 获取所有文档的ID和metadata
            all_data = self.collection.get(include=["metadatas"])
            ids_to_delete = []
            
            source_lower = source.lower()
            for i, meta in enumerate(all_data.get("metadatas", [])):
                if not isinstance(meta, dict):
                    continue
                meta_source = (meta.get("source") or "").lower()
                if source_lower == meta_source:
                    all_ids = all_data.get("ids", [])
                    if i < len(all_ids):
                        ids_to_delete.append(all_ids[i])
            
            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                return len(ids_to_delete)
            return 0
        except Exception as e:
            print(f"删除文档时出错: {e}")
            return 0
        
    def add_documents(self, embeddings: np.ndarray, documents: List[str], metadata: List[Dict] = None):
        """
        添加文档到向量数据库
        
        Args:
            embeddings: 文档向量
            documents: 文档列表
            metadata: 元数据列表
        """
        embeddings = embeddings.astype("float32")
        total = len(documents)
        # 使用 UUID 避免在 delete 后出现 id 撞车（Chroma add 要求 id 全局唯一）
        ids = [uuid.uuid4().hex for _ in range(total)]

        metadatas = metadata or [{} for _ in documents]

        # Chroma Rust 后端对 batch 大小有上限，这里做安全分批（可通过环境变量调整）
        max_batch_size = int(os.environ.get("VECTOR_DB_MAX_BATCH_SIZE", "4000"))
        if max_batch_size <= 0:
            max_batch_size = total

        for start in range(0, total, max_batch_size):
            end = min(start + max_batch_size, total)
            batch_ids = ids[start:end]
            batch_embeddings = embeddings[start:end].tolist()
            batch_docs = documents[start:end]
            batch_metas = metadatas[start:end]

            self.collection.add(
                ids=batch_ids,
                embeddings=batch_embeddings,
                documents=batch_docs,
                metadatas=batch_metas,
            )
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5, 
               source_filter: str = None) -> List[Tuple[str, float, Dict]]:
        """
        搜索相似文档
        
        Args:
            query_embedding: 查询向量
            top_k: 返回top k个结果
            source_filter: 筛选特定来源的文档（可选）
            
        Returns:
            结果列表，每个元素为(文档, 相似度分数, 元数据)
        """
        query_embedding = query_embedding.astype("float32").flatten().tolist()
        # 检索参数：当有source_filter时需要检索更多以应对过滤后的结果不足
        # 恢复原来的逻辑，避免引入不稳定性
        search_k = top_k * 3 if source_filter else top_k

        response = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=search_k,
            include=["documents", "metadatas", "distances"],
        )

        docs = response.get("documents", [[]])[0]
        metas = response.get("metadatas", [[]])[0]
        dists = response.get("distances", [[]])[0]

        results: List[Tuple[str, float, Dict]] = []
        for doc, dist, meta in zip(docs, dists, metas):
            if source_filter and not self._match_source(meta, source_filter):
                continue
            score = self._distance_to_score(dist)
            results.append((doc, score, meta or {}))
            if len(results) >= top_k:
                break
        return results
    
    def save(self, filename: str = "vectordb.index"):
        """
        保存向量数据库（兼容不同版本的 Chroma）
        """
        # 旧版本 chromadb.PersistentClient 需要显式调用 persist()
        # 新版本 Client 已自动持久化且可能没有 persist 方法
        if hasattr(self.client, "persist"):
            try:
                self.client.persist()
                print(f"向量数据库已保存到 {self.db_path} (Chroma, persist())")
            except Exception as e:
                print(f"调用 Chroma persist() 失败，但不影响后续使用: {e}")
        else:
            # 无 persist 方法时，仅打印日志
            print(f"当前 Chroma 客户端不提供 persist()，数据会自动持久化到 {self.db_path}")
    
    def load(self, filename: str = "vectordb.index"):
        """
        加载向量数据库
        """
        # 对于Chroma，初始化时已自动加载，此处仅输出日志
        self.client = chromadb.PersistentClient(path=self.db_path)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._id_counter = self.collection.count()
        print(f"向量数据库已加载，当前集合【{self.collection_name}】包含 {self._id_counter} 条记录")
    
    def get_stats(self) -> Dict:
        """
        获取数据库统计信息
        """
        return {
            "total_documents": self.collection.count(),
            "embedding_dim": self.embedding_dim,
            "index_backend": "ChromaDB",
            "persist_directory": self.db_path,
        }

    def list_sources(self) -> List[str]:
        """
        从向量库中列出已索引文档的来源标识（source 字段），用于前端筛选。
        """
        try:
            metadatas = self.collection.get(include=["metadatas"]).get("metadatas", [])
        except Exception:
            return []

        sources = set()
        for meta in metadatas:
            if not isinstance(meta, dict):
                continue
            source = (meta.get("source") or "").strip()
            if source:
                sources.add(source)
        return sorted(sources)

    @staticmethod
    def _distance_to_score(distance: float) -> float:
        if distance is None:
            return 0.0
        # 对cosine距离做简单转换
        score = 1 - distance
        return max(min(score, 1.0), -1.0)

    @staticmethod
    def _match_source(meta: Dict, source_filter: str) -> bool:
        if not meta:
            return False
        source = (meta.get("source") or "").lower()
        file_path = (meta.get("file_path") or "").lower()
        return source_filter.lower() in source or source_filter.lower() in file_path


if __name__ == "__main__":
    from core.embedding import get_embedding_model

    embedding_model = get_embedding_model()
    vectordb = VectorDB(embedding_dim=embedding_model.embedding_dim)
    
    # 准备测试文档
    documents = [
        "人工智能是计算机科学的一个分支",
        "机器学习是人工智能的重要技术",
        "深度学习使用神经网络进行学习",
        "自然语言处理是AI的重要应用领域"
    ]
    
    # 生成向量
    embeddings = embedding_model.encode(documents)
    
    # 添加到数据库
    vectordb.add_documents(embeddings, documents)
    
    # 测试搜索
    query = "什么是深度学习"
    query_embedding = embedding_model.encode(query)
    results = vectordb.search(query_embedding, top_k=2)
    
    print(f"\n查询: {query}")
    print("\n搜索结果:")
    for i, (doc, score, meta) in enumerate(results, 1):
        print(f"{i}. 文档: {doc}")
        print(f"   相似度: {score:.4f}\n")
    
    # 保存数据库
    vectordb.save()
    
    # 测试加载
    print("\n测试加载...")
    vectordb2 = VectorDB()
    vectordb2.load()
    stats = vectordb2.get_stats()
    print(f"统计信息: {stats}")

