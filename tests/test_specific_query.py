#!/usr/bin/env python3
"""
测试特定查询"公司资源可持续性策略"
"""
import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

def test_query():
    """测试查询"""
    print("=" * 60)
    print("测试查询: 公司资源可持续性策略")
    print("=" * 60)
    
    try:
        from core.vectordb import VectorDB
        from core.embedding import get_embedding_model
        from core import config
        
        # 1. 检查向量数据库
        print("\n1. 检查向量数据库...")
        vectordb = VectorDB()
        stats = vectordb.get_stats()
        print(f"   总文档数: {stats['total_documents']}")
        
        if stats['total_documents'] == 0:
            print("\n❌ 向量数据库为空！")
            print("   需要先索引文档:")
            print("   python index_markdown.py --dir data/markdown_n")
            return
        
        # 2. 测试embedding
        print("\n2. 测试查询embedding...")
        embedding_model = get_embedding_model()
        query = "公司资源可持续性策略"
        query_embedding = embedding_model.encode_query(query)
        print(f"   查询: '{query}'")
        print(f"   向量维度: {query_embedding.shape}")
        
        # 3. 直接检索
        print("\n3. 直接检索（top_k=10）...")
        results = vectordb.search(query_embedding, top_k=10)
        print(f"   检索结果数: {len(results)}")
        
        if not results:
            print("\n❌ 未检索到任何文档！")
            print("\n可能的原因:")
            print("1. 文档embedding与查询embedding不匹配")
            print("2. 相似度阈值过高")
            print("3. 需要重新索引文档")
            
            # 尝试更简单的查询
            print("\n4. 尝试简化查询...")
            simple_queries = ["资源", "策略", "可持续", "公司"]
            for sq in simple_queries:
                sq_emb = embedding_model.encode_query(sq)
                sq_results = vectordb.search(sq_emb, top_k=3)
                print(f"   查询 '{sq}': {len(sq_results)} 个结果")
                if sq_results:
                    print(f"     最高相似度: {sq_results[0][1]:.4f}")
        else:
            print("\n✓ 检索到文档:")
            for i, (doc, score, meta) in enumerate(results[:5], 1):
                source = meta.get('source', '未知') if isinstance(meta, dict) else '未知'
                print(f"\n   [{i}] 相似度: {score:.4f}")
                print(f"       来源: {source}")
                print(f"       文档片段: {doc[:150]}...")
        
        # 4. 测试RAG系统
        print("\n5. 测试RAG系统...")
        try:
            from main import RAGSystem
            rag = RAGSystem()
            
            # 测试search方法
            print("   使用RAG.search()方法...")
            rag_results = rag.search(query, top_k=5, use_rewrite=False)
            print(f"   检索结果数: {len(rag_results)}")
            
            if rag_results:
                print("   前3个结果:")
                for i, (doc, score, meta) in enumerate(rag_results[:3], 1):
                    source = meta.get('source', '未知') if isinstance(meta, dict) else '未知'
                    print(f"     [{i}] {source} (相似度: {score:.4f})")
            
            # 测试完整answer方法
            print("\n   使用RAG.answer()方法...")
            answer_result = rag.answer(query, top_k=5)
            print(f"   答案: {answer_result['answer'][:200]}...")
            print(f"   参考文档数: {len(answer_result.get('documents', []))}")
            
        except Exception as e:
            print(f"   ❌ RAG系统测试失败: {e}")
            import traceback
            traceback.print_exc()
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_query()













