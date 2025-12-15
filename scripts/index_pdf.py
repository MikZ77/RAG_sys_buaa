"""
索引PDF文件的脚本
"""
import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from app.main import RAGSystem
from document.document_processor import DocumentProcessor

def index_pdf(pdf_path: str, source_name: str = None):
    """
    索引PDF文件
    
    Args:
        pdf_path: PDF文件路径
        source_name: 来源名称（可选）
    """
    print(f"正在索引PDF文件: {pdf_path}")
    
    # 检查文件是否存在
    if not os.path.exists(pdf_path):
        print(f"错误: 文件不存在: {pdf_path}")
        return False
    
    # 初始化文档处理器
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    
    # 处理PDF文件
    chunks = processor.process_file(pdf_path, source_name=source_name)
    
    if not chunks:
        print(f"错误: 无法从PDF中提取内容")
        return False
    
    print(f"成功提取 {len(chunks)} 个文本块")
    
    # 初始化RAG系统
    print("\n正在初始化RAG系统...")
    rag = RAGSystem()
    
    # 准备文档和元数据
    documents = [chunk['text'] for chunk in chunks]
    metadata = [chunk['metadata'] for chunk in chunks]
    
    # 索引文档
    print("\n正在索引文档...")
    rag.index_documents(documents, metadata=metadata, save=True)
    
    print(f"\n✓ 成功索引PDF文件: {pdf_path}")
    print(f"  来源名称: {source_name or os.path.splitext(os.path.basename(pdf_path))[0]}")
    print(f"  文本块数量: {len(chunks)}")
    
    return True

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='索引PDF文件')
    parser.add_argument('--pdf', type=str, required=True, help='PDF文件路径')
    parser.add_argument('--source', type=str, help='来源名称（可选）')
    
    args = parser.parse_args()
    
    index_pdf(args.pdf, args.source)

