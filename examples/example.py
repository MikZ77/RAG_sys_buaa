"""
RAG系统使用示例
"""
import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from app.main import RAGSystem


def main():
    """
    示例：如何使用RAG系统
    """
    
    # ========== 步骤1: 准备文档 ==========
    documents = [
        "人工智能（AI）是计算机科学的一个分支，旨在创建能够执行通常需要人类智能的任务的系统。",
        "机器学习是人工智能的核心技术，使计算机能够从数据中学习而无需显式编程。",
        "深度学习是机器学习的一个子集，使用人工神经网络来模拟人脑的学习过程。",
        "自然语言处理（NLP）是计算机科学与人工智能的一个分支，研究如何使计算机理解、处理和生成人类语言。",
        "计算机视觉是人工智能的另一个重要领域，专注于使机器能够解释和理解视觉世界。",
        "神经网络由相互连接的节点或神经元组成，模仿生物大脑的结构。",
        "Transformer架构是自然语言处理领域的重要突破，广泛应用于GPT、BERT等模型。",
        "强化学习是一种机器学习方法，智能体通过与环境交互来学习最优策略。",
        "卷积神经网络（CNN）专门用于处理图像数据，在图像识别领域表现优异。",
        "递归神经网络（RNN）适合处理序列数据，如文本和时间序列数据。"
    ]
    
    # ========== 步骤2: 初始化RAG系统 ==========
    print("=" * 60)
    print("初始化RAG系统...")
    rag = RAGSystem()
    print("=" * 60)
    
    # ========== 步骤3: 索引文档 ==========
    print("\n索引文档到向量数据库...")
    rag.index_documents(documents, save=True)
    print(f"成功索引 {len(documents)} 个文档\n")
    
    # ========== 步骤4: 进行检索测试 ==========
    print("=" * 60)
    print("测试1: 简单检索")
    print("=" * 60)
    
    query1 = "什么是深度学习"
    results = rag.search(query1, top_k=3)
    
    print(f"\n查询: {query1}")
    print("\n检索到的文档:")
    for i, (doc, score, meta) in enumerate(results, 1):
        print(f"\n{i}. 相似度: {score:.4f}")
        print(f"   {doc}")
    
    # ========== 步骤5: 问答测试 ==========
    print("\n" + "=" * 60)
    print("测试2: 问答")
    print("=" * 60)
    
    query2 = "神经网络是如何工作的？"
    result = rag.answer(query2, top_k=3)
    
    print(f"\n问题: {result['query']}")
    print(f"\n答案: {result['answer']}")
    print(f"\n参考文档:")
    for i, doc in enumerate(result['documents'][:2], 1):
        print(f"{i}. {doc}")
    
    # ========== 步骤6: 更多测试 ==========
    test_queries = [
        "机器学习和深度学习有什么区别？",
        "自然语言处理有哪些应用？",
        "什么是卷积神经网络？"
    ]
    
    print("\n" + "=" * 60)
    print("测试3: 批量问答")
    print("=" * 60)
    
    for query in test_queries:
        print(f"\n问题: {query}")
        result = rag.answer(query, top_k=2)
        print(f"答案: {result['answer']}")
        print("-" * 60)
    
    # ========== 步骤7: 保存和加载 ==========
    print("\n" + "=" * 60)
    print("测试4: 数据库持久化")
    print("=" * 60)
    
    # 获取统计信息
    stats = rag.vectordb.get_stats()
    print(f"\n数据库统计: {stats}")
    
    # 测试加载
    print("\n测试加载功能...")
    rag2 = RAGSystem()
    if os.path.exists("vector_db/vectordb.index"):
        rag2.vectordb.load()
        print("成功加载数据库")
        
        # 在加载的数据库上测试
        test_result = rag2.search("人工智能", top_k=2)
        print(f"\n测试查询结果: 找到 {len(test_result)} 个相关文档")
    
    print("\n" + "=" * 60)
    print("所有测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

