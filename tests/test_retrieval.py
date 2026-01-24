#!/usr/bin/env python3
"""
测试检索功能，找出为什么检索不到文档
"""
import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

def test_retrieval():
    """测试检索功能"""
    print("=" * 60)
    print("测试检索功能")
    print("=" * 60)
    
    try:
        from app.main import RAGSystem
        from core.vectordb import VectorDB
        from core import config
        
        # 1. 检查向量数据库
        print("\n1. 检查向量数据库...")
        vectordb = VectorDB()
        stats = vectordb.get_stats()
        print(f"   总文档数: {stats['total_documents']}")
        
        if stats['total_documents'] == 0:
            print("\n❌ 向量数据库为空！需要先索引文档。")
            print("   运行: python index_markdown.py")
            return
        
        # 2. 测试简单查询
        print("\n2. 测试简单查询...")
        rag = RAGSystem()
        
        test_queries = [
            "储量",
            "产量",
            "2024",
            "中海洋",
            "中国海油 2024 年报 储量 产量 可持续性",
        ]
        
        for query in test_queries:
            print(f"\n   查询: '{query}'")
            try:
                results = rag.search(query, top_k=3, use_rewrite=False)
                if results:
                    print(f"   ✓ 检索到 {len(results)} 个文档")
                    for i, (doc, score, meta) in enumerate(results[:2], 1):
                        source = meta.get('source', '未知') if isinstance(meta, dict) else '未知'
                        print(f"      [{i}] {source} (相似度: {score:.3f})")
                        print(f"         {doc[:80]}...")
                else:
                    print(f"   ❌ 未检索到文档")
            except Exception as e:
                print(f"   ❌ 检索失败: {e}")
        
        # 3. 测试完整问答
        print("\n3. 测试完整问答...")
        query = "中国海油 2024 年报 储量 产量 可持续性"
        print(f"   查询: '{query}'")
        
        try:
            result = rag.answer(query, top_k=5)
            print(f"\n   答案: {result['answer']}")
            
            if result.get('documents'):
                print(f"\n   参考文档数: {len(result['documents'])}")
            else:
                print("\n   ⚠️  未检索到参考文档")
                
            if result.get('followup_queries'):
                print(f"\n   查询链条: {' → '.join(result['followup_queries'])}")
                
        except Exception as e:
            print(f"   ❌ 问答失败: {e}")
            import traceback
            traceback.print_exc()
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_retrieval()













