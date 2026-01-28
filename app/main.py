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
from core.agentic_qa import AgenticQA, QAResult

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
        embeddings = self.embedding_model.encode_documents(documents)
        
        # 添加到向量数据库
        self.vectordb.add_documents(embeddings, documents, metadata)
        
        if save:
            self.vectordb.save()
        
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
            try:
                rewritten_query = self.query_rewriter.rewrite(working_query)
                # 验证重写后的查询：不能为空，不能与原查询完全相同，长度不能太短
                if (rewritten_query and 
                    len(rewritten_query.strip()) >= 3 and 
                    rewritten_query.strip() != working_query.strip() and
                    len(rewritten_query.strip()) >= len(working_query.strip()) * 0.6):
                    print(f"查询重写: {working_query} -> {rewritten_query}")
                    working_query = rewritten_query
                else:
                    # 重写无效，使用原查询
                    if rewritten_query and rewritten_query.strip() != working_query.strip():
                        print(f"查询重写被跳过（可能改变语义）: {working_query} -> {rewritten_query}")
            except Exception as e:
                # 重写出错，使用原查询
                print(f"查询重写失败，使用原查询: {e}")
        
        return self._retrieve(working_query, top_k, use_rerank, source_filter)
    
    def answer(self, query: str, top_k: int = config.TOP_K, source_filter: str = None,
                use_rewrite: bool = None, use_rerank: bool = None) -> Dict:
        """
        回答问题（完整流程）
        
        Args:
            query: 用户查询
            top_k: 检索的文档数量
            source_filter: 筛选特定来源的文档（可选）
            use_rewrite: 是否使用查询重写（None时使用配置默认值）
            use_rerank: 是否使用重排序（None时使用配置默认值）
            
        Returns:
            包含答案和相关文档的字典
        """
        # 确定是否使用查询重写和重排序
        if use_rewrite is None:
            use_rewrite = self.use_llm_components and config.ENABLE_GENERATIVE_RAG
        if use_rerank is None:
            use_rerank = True  # 默认启用重排序
        
        original_query = query
        # 查询重写：如果启用，尝试优化查询；如果重写失败或结果无效，使用原查询
        # 注意：查询重写可能会改变语义，导致检索不到之前能检索到的内容
        # 如果遇到搜索不稳定问题，可以尝试禁用查询重写（设置use_rewrite=False或ENABLE_GENERATIVE_RAG=False）
        if use_rewrite and self.use_llm_components:
            try:
                rewritten = self.query_rewriter.rewrite(query)
                # 更严格的验证：确保重写后的查询不会丢失关键信息
                # 1. 不能为空
                # 2. 长度不能太短（至少是原查询的60%）
                # 3. 不能与原查询完全相同
                if (rewritten and 
                    len(rewritten.strip()) >= 3 and 
                    rewritten.strip() != query.strip() and
                    len(rewritten.strip()) >= len(query.strip()) * 0.6):
                    working_query = rewritten
                else:
                    # 重写无效，使用原查询
                    working_query = query
            except Exception as e:
                # 重写出错，使用原查询
                print(f"查询重写失败，使用原查询: {e}")
                working_query = query
        else:
            working_query = query
        used_queries = [working_query]
        iteration_results = []

        # 只有在启用查询重写时才进行多轮迭代
        max_loops = config.GENERATIVE_MAX_LOOPS if (use_rewrite and config.ENABLE_GENERATIVE_RAG) else 1
        final_answer = None
        final_docs: List[Tuple[str, float, Dict]] = []
        qa_meta: Optional[QAResult] = None

        for iteration in range(max_loops):
            retrieved_docs = self._retrieve(
                working_query,
                top_k=top_k,
                use_rerank=use_rerank,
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

            # 判断是否继续迭代
            should_continue = (
                use_rewrite and 
                config.ENABLE_GENERATIVE_RAG and
                not qa_meta.answerable and
                qa_meta.confidence < config.GENERATIVE_CONFIDENCE_THRESHOLD and
                iteration < max_loops - 1
            )
            
            if not should_continue:
                break

            # 根据LLM反馈生成新的检索查询（仅在启用查询重写时）
            if use_rewrite and self.use_llm_components:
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
        query_embedding = self.embedding_model.encode_query(query)
        # 为了重排序，需要检索更多候选结果
        # 但即使不使用重排序，也检索更多结果以提高稳定性（vectordb内部会处理）
        search_top_k = top_k * 2 if use_rerank else top_k
        raw_results = self.vectordb.search(
            query_embedding,
            top_k=search_top_k,
            source_filter=source_filter,
        )

        if not use_rerank:
            return raw_results[:top_k]

        if isinstance(self.reranker, SimpleReranker):
            return self.reranker.rerank(raw_results, top_k=top_k)

        documents = [doc for doc, _, _ in raw_results]
        reranked_pairs = self.reranker.rerank(query, documents, top_k=top_k)

        # 创建文档到原始结果的映射（使用前200个字符作为key，处理rerank可能截断的情况）
        doc_to_result = {}
        for i, (orig_doc, orig_score, meta) in enumerate(raw_results):
            # 使用索引作为主要key
            doc_to_result[i] = (orig_doc, orig_score, meta)
            # 也使用文档前缀作为key（处理文本匹配）
            if orig_doc:
                prefix = orig_doc[:200].strip()
                if prefix:
                    doc_to_result[prefix] = (orig_doc, orig_score, meta)

        ranked_results: List[Tuple[str, float, Dict]] = []
        for doc, score in reranked_pairs:
            matched = None
            
            # 方法1: 尝试精确文本匹配
            if doc in doc_to_result:
                matched = doc_to_result[doc]
            else:
                # 方法2: 尝试前缀匹配
                doc_prefix = doc[:200].strip() if doc else ""
                if doc_prefix and doc_prefix in doc_to_result:
                    matched = doc_to_result[doc_prefix]
                else:
                    # 方法3: 在原始结果中查找最相似的文档
                    best_match_idx = None
                    best_similarity = 0.7  # 至少70%相似才匹配
                    
                    for i, (orig_doc, _, _) in enumerate(raw_results):
                        if not orig_doc or not doc:
                            continue
                        # 计算前100个字符的相似度
                        orig_snippet = orig_doc[:100].strip()
                        doc_snippet = doc[:100].strip()
                        if orig_snippet and doc_snippet:
                            common = sum(1 for a, b in zip(orig_snippet, doc_snippet) if a == b)
                            similarity = common / max(len(orig_snippet), len(doc_snippet), 1)
                            if similarity > best_similarity:
                                best_similarity = similarity
                                best_match_idx = i
                    
                    if best_match_idx is not None:
                        matched = doc_to_result[best_match_idx]
            
            # 如果匹配成功，添加到结果中
            if matched:
                ranked_results.append((matched[0], score, matched[2]))
            # 如果匹配失败，至少保留原始结果（避免完全丢失）
            elif not ranked_results and raw_results:
                # 只在完全没有结果时才添加，避免重复
                ranked_results.append((raw_results[0][0], score, raw_results[0][2]))

        # 如果rerank后完全没有结果，fallback到原始结果
        if not ranked_results:
            return raw_results[:top_k]
        
        # 去重（基于文档内容）
        seen_docs = set()
        unique_results = []
        for doc, score, meta in ranked_results:
            doc_key = doc[:100] if doc else ""
            if doc_key not in seen_docs:
                seen_docs.add(doc_key)
                unique_results.append((doc, score, meta))
        
        return unique_results[:top_k]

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

