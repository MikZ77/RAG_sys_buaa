#!/usr/bin/env python3
"""
诊断RAG系统问题：检查向量数据库状态和检索功能
"""
import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from core import config
from core.vectordb import VectorDB
from core.embedding import EmbeddingModel
from app.main import RAGSystem


def check_vectordb_status():
    """检查向量数据库状态"""
    print("=" * 60)
    print("1. 检查向量数据库状态")
    print("=" * 60)
    
    try:
        vectordb = VectorDB()
        stats = vectordb.get_stats()
        
        print(f"✓ 向量数据库路径: {stats['persist_directory']}")
        print(f"✓ 总文档数: {stats['total_documents']}")
        print(f"✓ 向量维度: {stats['embedding_dim']}")
        print(f"✓ 索引后端: {stats['index_backend']}")
        
        if stats['total_documents'] == 0:
            print("\n⚠️  警告: 向量数据库为空！")
            print("   需要先索引文档才能进行查询。")
            return False
        else:
            print(f"\n✓ 向量数据库中有 {stats['total_documents']} 个文档")
            return True
            
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_search(query: str, top_k: int = 5):
    """测试搜索功能"""
    print("\n" + "=" * 60)
    print(f"2. 测试搜索查询: '{query}'")
    print("=" * 60)
    
    try:
        rag = RAGSystem()
        results = rag.search(query, top_k=top_k, use_rewrite=False)
        
        if not results:
            print("❌ 未检索到任何文档")
            return False
        
        print(f"\n✓ 检索到 {len(results)} 个文档:")
        for i, (doc, score, meta) in enumerate(results, 1):
            source = meta.get('source', '未知') if isinstance(meta, dict) else '未知'
            print(f"\n  [{i}] 相似度: {score:.4f} | 来源: {source}")
            print(f"      文档预览: {doc[:150]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ 搜索失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_answer(query: str):
    """测试问答功能"""
    print("\n" + "=" * 60)
    print(f"3. 测试问答功能: '{query}'")
    print("=" * 60)
    
    try:
        rag = RAGSystem()
        result = rag.answer(query, top_k=5)
        
        print(f"\n查询: {result['query']}")
        print(f"\n答案: {result['answer']}")
        
        if result.get('documents'):
            print(f"\n参考文档数: {len(result['documents'])}")
            for i, (doc, source) in enumerate(zip(result['documents'][:3], result['sources'][:3]), 1):
                print(f"\n  [{i}] 来源: {source}")
                print(f"      文档: {doc[:150]}...")
        else:
            print("\n⚠️  未检索到参考文档")
        
        if result.get('followup_queries'):
            print(f"\n使用的查询链条: {' → '.join(result['followup_queries'])}")
        
        return result['answer'] != "未能在指定文档中找到相关信息。"
        
    except Exception as e:
        print(f"❌ 问答失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_markdown_files():
    """检查markdown文件是否存在（支持嵌套目录结构）"""
    print("\n" + "=" * 60)
    print("4. 检查markdown文件")
    print("=" * 60)
    
    markdown_dir = os.path.join(config.DATA_PATH, "markdown_n")
    
    if not os.path.exists(markdown_dir):
        print(f"❌ Markdown目录不存在: {markdown_dir}")
        return False
    
    # 递归查找所有 .md 文件（支持 markdown_n/文件名/auto/文件名.md 结构）
    from pathlib import Path
    md_files = list(Path(markdown_dir).rglob("*.md"))
    print(f"✓ 找到 {len(md_files)} 个markdown文件")
    
    # 查找中国海油相关文件
    haiyang_files = [f for f in md_files if '海洋' in f.name or '海油' in f.name]
    if haiyang_files:
        print(f"\n✓ 找到中国海油相关文件:")
        for f in haiyang_files:
            size = f.stat().st_size
            print(f"  - {f.name} ({size/1024:.1f} KB)")
    else:
        print("\n⚠️  未找到中国海油相关文件")
    
    return len(md_files) > 0


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("RAG系统诊断工具")
    print("=" * 60)
    
    # 1. 检查向量数据库
    has_docs = check_vectordb_status()
    
    # 2. 检查markdown文件
    has_md_files = check_markdown_files()
    
    if not has_docs and has_md_files:
        print("\n" + "=" * 60)
        print("建议: 需要先索引markdown文件")
        print("=" * 60)
        print("\n可以运行以下命令索引文档:")
        print("  python index_markdown.py")
        print("  或")
        print("  python main.py --mode index --data data/markdown_n/9中海洋2024/auto/9中海洋2024.md")
        return
    
    # 3. 测试搜索
    test_query = "中国海油 2024 年报 储量 产量 可持续性"
    if has_docs:
        test_search(test_query, top_k=5)
        test_answer(test_query)
    
    print("\n" + "=" * 60)
    print("诊断完成")
    print("=" * 60)


if __name__ == "__main__":
    main()













