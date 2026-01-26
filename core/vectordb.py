"""
VectorDB模块：向量数据库，使用 ChromaDB（HNSW 索引）实现持久化检索；
可选 BM25 稀疏检索，用于与向量结果做混合检索（RRF 合并后 rerank）。
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Tuple

import chromadb
import numpy as np
from chromadb.config import Settings

from . import config

try:
    from rank_bm25 import BM25Okapi
    _HAS_BM25 = True
except ImportError:
    BM25Okapi = None
    _HAS_BM25 = False


def _bm25_tokenize(text: str) -> List[str]:
    """中文字符单独、英文/数字成词，供 BM25 使用。"""
    if not (text or "").strip():
        return []
    return re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+", (text or "").lower())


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
        self._id_counter = self.collection.count()
        self._bm25_data = None  # 懒加载：{bm25, documents, metadatas} 或从 pkl 读

    def _bm25_pkl_path(self) -> str:
        safe = re.sub(r'[^\w\-]', '_', self.collection_name)
        return os.path.join(self.db_path, f"bm25_{safe}.pkl")

    def _rebuild_bm25(self) -> None:
        """从 Chroma 全量拉取 (documents, metadatas)，构建 BM25 并落盘。"""
        if not _HAS_BM25 or BM25Okapi is None:
            return
        try:
            n = self.collection.count()
            if n == 0:
                self._bm25_data = None
                return
            res = self.collection.get(include=["documents", "metadatas"])
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            if not docs:
                self._bm25_data = None
                return
            corpus = [_bm25_tokenize(d) for d in docs]
            bm = BM25Okapi(corpus)
            self._bm25_data = {"bm25": bm, "documents": docs, "metadatas": metas}
            import pickle
            pkl = self._bm25_pkl_path()
            with open(pkl, "wb") as f:
                pickle.dump(self._bm25_data, f)
        except Exception as e:
            self._bm25_data = None
            import warnings
            warnings.warn(f"BM25 构建或保存失败: {e}")

    def _ensure_bm25(self) -> bool:
        """有 BM25 则 True；否则尝试从 pkl 加载或从 Chroma 重建。"""
        if self._bm25_data is not None:
            return True
        if not _HAS_BM25:
            return False
        pkl = self._bm25_pkl_path()
        if os.path.isfile(pkl):
            try:
                import pickle
                with open(pkl, "rb") as f:
                    self._bm25_data = pickle.load(f)
                return True
            except Exception:
                pass
        self._rebuild_bm25()
        return self._bm25_data is not None

    def bm25_search(
        self, query: str, top_k: int = 5, source_filter: str = None
    ) -> List[Tuple[str, float, Dict]]:
        """
        BM25 稀疏检索，与 search() 同格式：(doc, score, meta)。
        若未安装 rank_bm25 或索引为空，返回 []。
        """
        if not _HAS_BM25 or not self._ensure_bm25():
            return []
        data = self._bm25_data
        bm, docs, metas = data["bm25"], data["documents"], data["metadatas"]
        q_tok = _bm25_tokenize(query)
        if not q_tok:
            return []
        scores = bm.get_scores(q_tok)
        out: List[Tuple[str, float, Dict]] = []
        for i, sc in enumerate(scores):
            if i >= len(docs):
                break
            meta = metas[i] if i < len(metas) else {}
            if source_filter and not self._match_source(meta, source_filter):
                continue
            out.append((docs[i], float(sc), meta or {}))
        out.sort(key=lambda x: -x[1])
        return out[:top_k]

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
        ids = [f"doc_{self._id_counter + i}" for i in range(total)]
        self._id_counter += total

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
        if _HAS_BM25:
            self._rebuild_bm25()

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
        if not meta or not source_filter:
            return bool(meta and source_filter)
        source = (meta.get("source") or "").lower()
        file_path = (meta.get("file_path") or "").lower()
        ef = source_filter.lower()
        # 实体别名：筛选「QatarEnergy」时也命中 source 中含「QP」的文档
        effective = [ef]
        for k, v in (getattr(config, "ENTITY_ALIASES", {}) or {}).items():
            if k and (k.lower() in ef):
                effective.extend((x or "").lower() for x in (v or []) if x)
        return any(f in source or f in file_path for f in effective)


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

