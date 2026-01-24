"""
高级使用示例：展示如何在特定文档中查询、处理PDF/Web文件、多语言支持
"""
import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from app.main import RAGSystem
from document.document_processor import DocumentProcessor


def example_1_basic_usage():
    """示例1: 基础使用 - 在特定文档中查询"""
    print("\n" + "="*60)
    print("示例1: 基础使用 - 在特定文档中查询")
    print("="*60)
    
    # 初始化系统
    rag = RAGSystem()
    
    # 准备来自不同来源的文档
    documents = [
        "深度学习是机器学习的一个分支，使用神经网络进行学习。",
        "Python是一门优秀的编程语言，广泛用于数据科学。",
        "机器学习算法可以自动从数据中学习模式。",
        "深度学习在图像识别任务上取得了巨大成功。",
        "TensorFlow是Google开发的深度学习框架。",
    ]
    
    # 为每个文档添加元数据，标识来源
    metadata = [
        {'source': 'AI文档', 'file_path': 'ai_docs.txt'},
        {'source': '编程文档', 'file_path': 'python_docs.txt'},
        {'source': 'AI文档', 'file_path': 'ml_docs.txt'},
        {'source': 'AI文档', 'file_path': 'dl_docs.txt'},
        {'source': '编程文档', 'file_path': 'tensorflow_docs.txt'},
    ]
    
    # 索引文档
    rag.index_documents(documents, metadata=metadata, save=True)
    
    # 1. 在所有文档中查询
    print("\n1. 在所有文档中查询:")
    result = rag.answer("什么是深度学习？")
    print(f"答案: {result['answer']}")
    
    # 2. 只在AI文档中查询
    print("\n2. 只在AI文档中查询:")
    result = rag.answer("什么是深度学习？", source_filter="AI文档")
    print(f"答案: {result['answer']}")
    
    # 3. 只在编程文档中查询
    print("\n3. 只在编程文档中查询:")
    result = rag.answer("介绍一个深度学习框架", source_filter="编程文档")
    print(f"答案: {result['answer']}")
    
    # 4. 显示查询到的文档及其来源
    print("\n4. 查询结果及来源:")
    for i, (doc, source) in enumerate(zip(result['documents'], result['sources']), 1):
        print(f"  {i}. [{source}] {doc}")


def example_2_process_pdf_and_web():
    """示例2: 处理PDF和Web文件"""
    print("\n" + "="*60)
    print("示例2: 处理PDF和Web文件")
    print("="*60)
    
    # 初始化文档处理器
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    
    # 初始化RAG系统
    rag = RAGSystem()
    
    # 示例：处理PDF文件
    print("\n1. 处理PDF文件:")
    print("   processor.process_file('document.pdf', source_name='PDF文档')")
    
    # 示例：处理Web URL
    print("\n2. 处理Web URL:")
    print("   processor.process_file('https://example.com', source_name='Web文档')")
    
    # 处理文本文件并索引
    print("\n3. 处理文本文件:")
    if os.path.exists("data/sample_documents.txt"):
        chunks = processor.process_file("data/sample_documents.txt", source_name="示例文档")
        
        documents = [chunk['text'] for chunk in chunks]
        metadata = [chunk['metadata'] for chunk in chunks]
        
        rag.index_documents(documents, metadata=metadata)
        print(f"  已索引 {len(chunks)} 个文档块")
    else:
        print("  未找到示例文档")
    
    # 处理整个目录
    print("\n4. 处理整个目录:")
    print("   processor.process_directory('my_docs/', file_pattern='**/*.txt')")
    
    # 使用处理后的文档进行查询
    print("\n5. 查询示例文档:")
    result = rag.answer("文档中提到了哪些概念？")
    print(f"答案: {result['answer']}")
    print(f"来源: {result['sources']}")


def example_3_multilingual_support():
    """示例3: 多语言支持"""
    print("\n" + "="*60)
    print("示例3: 多语言支持")
    print("="*60)
    
    # 初始化系统
    rag = RAGSystem()
    
    # 准备中英文混合文档
    documents = [
        "Deep learning is a subset of machine learning that uses neural networks.",
        "深度学习是机器学习的一个子领域，使用神经网络。",
        "Machine learning algorithms can learn from data automatically.",
        "机器学习算法可以自动从数据中学习。",
        "Natural language processing (NLP) is an important AI application.",
        "自然语言处理（NLP）是人工智能的重要应用。",
    ]
    
    metadata = [
        {'source': '英文文档', 'language': 'en'},
        {'source': '中文文档', 'language': 'zh'},
        {'source': '英文文档', 'language': 'en'},
        {'source': '中文文档', 'language': 'zh'},
        {'source': '英文文档', 'language': 'en'},
        {'source': '中文文档', 'language': 'zh'},
    ]
    
    # 索引文档
    rag.index_documents(documents, metadata=metadata)
    
    print("\n已索引中英文混合文档")
    print("使用的Embedding模型支持多语言（paraphrase-multilingual-mpnet-base-v2）")
    
    # 用中文查询
    print("\n1. 中文查询:")
    result = rag.answer("什么是深度学习？")
    print(f"答案: {result['answer']}")
    print(f"找到的文档: {len(result['documents'])} 个")
    
    # 用英文查询
    print("\n2. English query:")
    result = rag.answer("What is deep learning?")
    print(f"Answer: {result['answer']}")
    print(f"Found documents: {len(result['documents'])}")
    
    # 显示找到的中英文文档
    print("\n3. 检索到的文档:")
    for i, (doc, source) in enumerate(zip(result['documents'][:2], result['sources'][:2]), 1):
        print(f"  {i}. [{source}] {doc}")


def example_4_command_line_usage():
    """示例4: 命令行使用"""
    print("\n" + "="*60)
    print("示例4: 命令行使用")
    print("="*60)
    
    print("\n1. 索引文档:")
    print("   python main.py --mode index --data data/documents.txt")
    
    print("\n2. 在所有文档中搜索:")
    print("   python main.py --mode search --query '你的问题' --topk 5")
    
    print("\n3. 在特定来源的文档中搜索:")
    print("   python main.py --mode search --query '你的问题' --source '文档来源' --topk 5")
    
    print("\n4. 在特定文档中回答问题:")
    print("   python main.py --mode qa --query '你的问题' --source '文档来源'")
    
    print("\n5. 交互式模式（支持动态切换文档来源）:")
    print("   python main.py")
    print("   然后输入问题，或输入 'filter:来源' 来设置筛选")


def example_5_programmatic_usage():
    """示例5: 编程接口使用"""
    print("\n" + "="*60)
    print("示例5: 编程接口使用")
    print("="*60)
    
    print("\n```python")
    print("from main import RAGSystem")
    print("from document_processor import DocumentProcessor")
    print()
    print("# 1. 初始化")
    print("rag = RAGSystem()")
    print("processor = DocumentProcessor()")
    print()
    print("# 2. 处理并索引文档")
    print("chunks = processor.process_file('document.pdf', source_name='PDF文档')")
    print("documents = [chunk['text'] for chunk in chunks]")
    print("metadata = [chunk['metadata'] for chunk in chunks]")
    print("rag.index_documents(documents, metadata=metadata)")
    print()
    print("# 3. 在特定文档中查询")
    print("result = rag.answer('你的问题', source_filter='PDF文档')")
    print("print(result['answer'])")
    print()
    print("# 4. 查看来源")
    print("for doc, source in zip(result['documents'], result['sources']):")
    print("    print(f'[{source}] {doc}')")
    print("```")


if __name__ == "__main__":
    print("\n高级使用示例")
    print("="*60)
    print("\n本示例展示如何使用RAG系统在特定文档中查询、处理PDF/Web文件、以及多语言支持")
    
    # 运行示例
    try:
        example_1_basic_usage()
    except Exception as e:
        print(f"\n示例1运行出错: {e}")
    
    try:
        example_2_process_pdf_and_web()
    except Exception as e:
        print(f"\n示例2运行出错: {e}")
    
    try:
        example_3_multilingual_support()
    except Exception as e:
        print(f"\n示例3运行出错: {e}")
    
    # 这些示例只是展示用法，不实际运行
    example_4_command_line_usage()
    example_5_programmatic_usage()
    
    print("\n" + "="*60)
    print("更多信息请参考使用说明.md")
    print("="*60)
