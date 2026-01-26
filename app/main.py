"""
RAG系统主入口：集成所有模块
"""
import os
import sys
import argparse
from typing import List, Dict, Tuple, Optional

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from core import config
from core.embedding import get_embedding_model
from core.vectordb import VectorDB
from core.reranking import create_reranker, SimpleReranker
from core.query_rewrite import QueryRewriter, SimpleQueryRewriter
from core.query_expansion import expand_query_with_synonyms
from core.agentic_qa import AgenticQA, QAResult


def _get_mem_mb():
    """当前进程常驻内存 MB，仅在 Linux 下可用；无权限或非 Linux 返回 None。"""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024  # kB -> MB
    except Exception:
        pass
    return None

# 可选组件


def _merge_rrf(
    vec: List[Tuple[str, float, Dict]],
    bm25: List[Tuple[str, float, Dict]],
    k: int = 60,
    top_n: int = 20,
) -> List[Tuple[str, float, Dict]]:
    """向量 top-k 与 BM25 top-k 按 RRF 合并去重，返回 (doc, rrf_score, meta) 依 rrf 降序前 top_n。"""
    # doc_text -> (doc, meta, rrf)
    acc: Dict[str, tuple] = {}

    for rank, (doc, _, meta) in enumerate(vec, 1):
        key = (doc or "").strip()
        if not key:
            continue
        rrf = 1.0 / (k + rank)
        if key not in acc:
            acc[key] = (doc, meta or {}, rrf)
        else:
            _, m, r = acc[key]
            acc[key] = (doc, m, r + rrf)

    for rank, (doc, _, meta) in enumerate(bm25, 1):
        key = (doc or "").strip()
        if not key:
            continue
        rrf = 1.0 / (k + rank)
        if key not in acc:
            acc[key] = (doc, meta or {}, rrf)
        else:
            d, m, r = acc[key]
            acc[key] = (d, m, r + rrf)

    out = [(d, s, m) for d, m, s in acc.values()]
    out.sort(key=lambda x: -x[1])
    return out[:top_n]


# 可选组件
try:
    from kg.knowledge_graph import KnowledgeGraph
    HAS_KNOWLEDGE_GRAPH = True
except ImportError:
    HAS_KNOWLEDGE_GRAPH = False
    KnowledgeGraph = None


class RAGSystem:
    """
    完整的RAG系统
    """
    
    def __init__(self):
        """
        初始化RAG系统
        """
        print("正在初始化RAG系统...")
        
        # 初始化各个组件
        self.embedding_model = get_embedding_model()
        self.vectordb = VectorDB(embedding_dim=self.embedding_model.embedding_dim)
        
        # 可选组件（根据配置选择）
        use_llm = bool(
            config.OPENAI_API_KEY or config.ANTHROPIC_API_KEY or config.CUSTOM_LLM_API_KEY
        )
        
        self.query_rewriter = QueryRewriter() if use_llm else SimpleQueryRewriter()
        self.reranker = create_reranker()
        self.use_llm_components = use_llm
        
        # 如果有API密钥，初始化QA组件
        if use_llm:
            self.qa_system = AgenticQA()
            self.use_agentic_qa = True
        else:
            self.qa_system = None
            self.use_agentic_qa = False
        
        # 初始化知识图谱（可选）
        if HAS_KNOWLEDGE_GRAPH and config.USE_KNOWLEDGE_GRAPH:
            self.knowledge_graph = KnowledgeGraph()
            self.use_knowledge_graph = True
        else:
            self.knowledge_graph = None
            self.use_knowledge_graph = False
        
        print("RAG系统初始化完成！")
    
    def index_documents(self, documents: List[str], metadata: List[Dict] = None, save: bool = True, build_kg: bool = True):
        """
        索引文档
        
        Args:
            documents: 文档列表
            metadata: 元数据列表
            save: 是否保存到磁盘
            build_kg: 是否构建知识图谱
        """
        print(f"正在索引 {len(documents)} 个文档...")
        
        # 生成向量
        mem = _get_mem_mb()
        mem_s = f"{mem:.0f}" if mem is not None else "N/A"
        print(f"  [mem: {mem_s} MB] 生成 embedding...", flush=True)
        embeddings = self.embedding_model.encode_documents(documents)
        
        # 添加到向量数据库（可能瞬时峰值）
        mem = _get_mem_mb()
        mem_s = f"{mem:.0f}" if mem is not None else "N/A"
        print(f"  [mem: {mem_s} MB] 写入 Chroma (add_documents)...", flush=True)
        self.vectordb.add_documents(embeddings, documents, metadata)
        
        if save:
            mem = _get_mem_mb()
            mem_s = f"{mem:.0f}" if mem is not None else "N/A"
            print(f"  [mem: {mem_s} MB] 持久化 (save)...", flush=True)
            self.vectordb.save()
            mem = _get_mem_mb()
            mem_s = f"{mem:.0f}" if mem is not None else "N/A"
            print(f"  [mem: {mem_s} MB] save 完成", flush=True)
        
        # 构建知识图谱（如果启用）
        if build_kg and self.use_knowledge_graph:
            print("正在构建知识图谱...")
            self.knowledge_graph.build_from_documents(documents, metadata)
            self.knowledge_graph.save()
        
        print(f"文档索引完成！")
    
    def search(self, query: str, top_k: int = config.TOP_K, use_rerank: bool = True, 
               use_rewrite: bool = True, source_filter: str = None, use_kg: bool = True) -> List[Tuple[str, float, Dict]]:
        """
        搜索相关文档
        
        Args:
            query: 用户查询
            top_k: 返回的文档数量
            use_rerank: 是否使用重排序
            use_rewrite: 是否使用查询重写
            source_filter: 筛选特定来源的文档（可选）
            use_kg: 是否使用知识图谱增强查询
            
        Returns:
            检索到的文档列表
        """
        working_query = query
        
        # 使用知识图谱增强查询
        if use_kg and self.use_knowledge_graph:
            enhanced_query = self.knowledge_graph.enhance_query(query)
            if enhanced_query != query:
                print(f"知识图谱增强查询: {query} -> {enhanced_query}")
                working_query = enhanced_query
        
        # 查询重写
        if use_rewrite and self.use_llm_components:
            rewritten_query = self.query_rewriter.rewrite(working_query)
            print(f"查询重写: {working_query} -> {rewritten_query}")
            working_query = rewritten_query
        
        return self._retrieve(working_query, top_k, use_rerank, source_filter)
    
    def answer(self, query: str, top_k: int = config.TOP_K, source_filter: str = None) -> Dict:
        """
        回答问题（完整流程）
        
        Args:
            query: 用户查询
            top_k: 检索的文档数量
            source_filter: 筛选特定来源的文档（可选）
            
        Returns:
            包含答案和相关文档的字典
        """
        original_query = query
        # 查询重写：如果启用，尝试优化查询；如果重写失败或结果无效，使用原查询
        if self.use_llm_components and config.ENABLE_GENERATIVE_RAG:
            try:
                rewritten = self.query_rewriter.rewrite(query)
                # 验证重写后的查询是否有效（不能为空，不能只是解释性文本）
                if rewritten and len(rewritten.strip()) >= 3 and rewritten.strip() != query.strip():
                    # 如果重写后的查询与原查询差异太大，可能丢失了语义，使用原查询
                    # 简单检查：如果重写后的查询长度小于原查询的50%，可能有问题
                    if len(rewritten.strip()) >= len(query.strip()) * 0.5:
                        working_query = rewritten
                    else:
                        working_query = query  # 重写后太短，可能丢失信息，使用原查询
                else:
                    working_query = query  # 重写失败，使用原查询
            except Exception as e:
                # 重写出错，使用原查询
                working_query = query
        else:
            working_query = query
        used_queries = [working_query]
        iteration_results = []

        max_loops = config.GENERATIVE_MAX_LOOPS if config.ENABLE_GENERATIVE_RAG else 1
        final_answer = None
        final_docs: List[Tuple[str, float, Dict]] = []
        qa_meta: Optional[QAResult] = None

        for iteration in range(max_loops):
            retrieved_docs = self._retrieve(
                working_query,
                top_k=top_k,
                use_rerank=True,
                source_filter=source_filter,
            )
            iteration_results.append(
                {
                    "query": working_query,
                    "documents": retrieved_docs,
                }
            )

            if not self.use_agentic_qa or not retrieved_docs:
                final_docs = retrieved_docs
                final_answer = self._fallback_answer(retrieved_docs)
                break

            qa_meta = self.qa_system.generate_answer(original_query, retrieved_docs)
            final_docs = retrieved_docs
            final_answer = qa_meta.answer

            if (
                not config.ENABLE_GENERATIVE_RAG
                or qa_meta.answerable
                or qa_meta.confidence >= config.GENERATIVE_CONFIDENCE_THRESHOLD
                or iteration == max_loops - 1
            ):
                break

            # 根据LLM反馈生成新的检索查询
            if qa_meta.followup_query:
                working_query = qa_meta.followup_query
            else:
                working_query = self.query_rewriter.rewrite_with_context(
                    original_query=original_query,
                    current_query=working_query,
                    retrieved_docs=retrieved_docs,
                    iteration=iteration,
                )
            used_queries.append(working_query)

        return {
            "query": original_query,
            "answer": final_answer or "未能生成答案。",
            "documents": [doc for doc, _, _ in final_docs],
            "scores": [score for _, score, _ in final_docs],
            "sources": [meta.get("source", "") for _, _, meta in final_docs],
            "iterations": iteration_results,
            "followup_queries": used_queries,
            "answer_confidence": qa_meta.confidence if qa_meta else None,
        }

    def _retrieve(
        self,
        query: str,
        top_k: int,
        use_rerank: bool = True,
        source_filter: Optional[str] = None,
    ) -> List[Tuple[str, float, Dict]]:
        # 按实体别名扩展查询，使「QatarEnergy」与「QP」等可互相命中
        query = expand_query_with_synonyms(query)
        query_embedding = self.embedding_model.encode_query(query)
        fetch_k = top_k * 2 if use_rerank else top_k

        if getattr(config, "USE_HYBRID_RETRIEVAL", False) and hasattr(
            self.vectordb, "bm25_search"
        ):
            vec = self.vectordb.search(
                query_embedding, top_k=fetch_k, source_filter=source_filter
            )
            bm25 = self.vectordb.bm25_search(query, top_k=fetch_k, source_filter=source_filter)
            raw_results = _merge_rrf(
                vec, bm25, k=getattr(config, "RRF_K", 60), top_n=fetch_k
            )
        else:
            raw_results = self.vectordb.search(
                query_embedding, top_k=fetch_k, source_filter=source_filter
            )

        if not use_rerank:
            return raw_results[:top_k]

        if isinstance(self.reranker, SimpleReranker):
            return self.reranker.rerank(raw_results, top_k=top_k)

        documents = [doc for doc, _, _ in raw_results]
        reranked_pairs = self.reranker.rerank(query, documents, top_k=top_k)

        ranked_results: List[Tuple[str, float, Dict]] = []
        for doc, score in reranked_pairs:
            for orig_doc, _, meta in raw_results:
                if orig_doc == doc:
                    ranked_results.append((doc, score, meta))
                    break

        if not ranked_results:
            return raw_results[:top_k]
        return ranked_results[:top_k]

    @staticmethod
    def _fallback_answer(retrieved_docs: List[Tuple[str, float, Dict]]) -> str:
        if not retrieved_docs:
            return "未能在指定文档中找到相关信息。"
        preview = "\n".join(
            [f"- {doc[:200]}..." for doc, _, _ in retrieved_docs[:2]]
        )
        return f"未启用LLM，返回检索片段供参考：\n{preview}"


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='RAG系统')
    parser.add_argument('--mode', choices=['index', 'search', 'qa'], default='qa',
                       help='运行模式')
    parser.add_argument('--data', type=str, help='数据文件路径')
    parser.add_argument('--query', type=str, help='查询文本')
    parser.add_argument('--topk', type=int, default=5, help='返回的文档数量')
    parser.add_argument('--source', type=str, help='筛选特定来源的文档')
    
    args = parser.parse_args()
    
    # 初始化系统
    rag = RAGSystem()
    
    if args.mode == 'index':
        # 索引模式
        if args.data and os.path.exists(args.data):
            with open(args.data, 'r', encoding='utf-8') as f:
                documents = [line.strip() for line in f if line.strip()]
            rag.index_documents(documents)
        else:
            print("请提供数据文件路径")
    
    elif args.mode == 'search':
        # 搜索模式
        if args.query:
            results = rag.search(args.query, top_k=args.topk, source_filter=args.source)
            print(f"\n查询: {args.query}")
            if args.source:
                print(f"筛选来源: {args.source}")
            print("\n检索结果:")
            for i, (doc, score, meta) in enumerate(results, 1):
                print(f"{i}. [分数: {score:.4f}] 来源: {meta.get('source', 'N/A')}")
                print(f"   {doc}\n")
        else:
            print("请提供查询文本")
    
    elif args.mode == 'qa':
        # 问答模式
        if args.query:
            result = rag.answer(args.query, top_k=args.topk, source_filter=args.source)
            print(f"\n问题: {result['query']}")
            if args.source:
                print(f"筛选来源: {args.source}")
            print(f"\n答案:\n{result['answer']}")
            print(f"\n参考文档:")
            for i, (doc, source) in enumerate(zip(result['documents'], result['sources']), 1):
                print(f"{i}. [{source}] {doc}")
        else:
            print("请提供查询文本")
            print("\n交互式模式:")
            print("输入 'quit' 退出")
            print("输入 'filter:<来源>' 来筛选特定来源的文档")
            
            current_filter = args.source
            while True:
                query = input("\n请输入问题（或 'filter:来源名称' 来设置筛选）: ")
                if query.lower() in ['quit', 'exit', '退出']:
                    break
                
                # 检查是否是设置筛选命令
                if query.startswith('filter:'):
                    current_filter = query.split(':', 1)[1].strip()
                    print(f"已设置来源筛选: {current_filter}")
                    continue
                
                result = rag.answer(query, top_k=args.topk, source_filter=current_filter)
                print(f"\n答案:\n{result['answer']}")
                if current_filter:
                    print(f"\n（当前筛选: {current_filter}）")


if __name__ == "__main__":
    main()

