"""
测试PDF处理功能：验证文字、图片和表格解析
"""
import os
import sys

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from document.document_processor import DocumentProcessor


def test_pdf_processing(pdf_path: str):
    """
    测试PDF处理
    
    Args:
        pdf_path: PDF文件路径
    """
    print(f"正在测试PDF处理: {pdf_path}")
    print("=" * 60)
    
    if not os.path.exists(pdf_path):
        print(f"错误: 文件不存在: {pdf_path}")
        return
    
    # 初始化处理器
    processor = DocumentProcessor(chunk_size=1000, chunk_overlap=200)
    
    # 处理PDF
    try:
        chunks = processor.process_file(pdf_path)
        
        print(f"\n✓ 成功处理PDF，生成 {len(chunks)} 个文本块\n")
        
        # 显示前3个块的内容预览
        for i, chunk in enumerate(chunks[:3], 1):
            print(f"--- 文本块 {i} ---")
            print(f"来源: {chunk.get('source', 'N/A')}")
            print(f"文件路径: {chunk.get('file_path', 'N/A')}")
            if 'metadata' in chunk:
                print(f"章节: {chunk['metadata'].get('section', 'N/A')}")
            
            text = chunk.get('text', '')
            # 检查是否包含表格标记
            if '|' in text and '\n' in text:
                print("✓ 包含表格内容")
            # 检查是否包含图片描述
            if '图片' in text or '图' in text or 'image' in text.lower():
                print("✓ 包含图片相关信息")
            
            print(f"内容预览（前200字符）:\n{text[:200]}...\n")
        
        # 统计信息
        total_chars = sum(len(chunk.get('text', '')) for chunk in chunks)
        avg_chunk_size = total_chars / len(chunks) if chunks else 0
        
        print("=" * 60)
        print(f"统计信息:")
        print(f"  文本块数量: {len(chunks)}")
        print(f"  总字符数: {total_chars:,}")
        print(f"  平均块大小: {avg_chunk_size:.0f} 字符")
        
        return chunks
        
    except Exception as e:
        print(f"处理PDF时出错: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # 测试PDF文件路径
    test_pdfs = [
        "/baai-cwm-vepfs/cwm/hong.li/code/face/rag_system/data/7中国石油.pdf",
        "/baai-cwm-vepfs/cwm/hong.li/code/face/rag_system/pic5/7中国石油.pdf",
    ]
    
    # 查找存在的PDF文件
    pdf_to_test = None
    for pdf_path in test_pdfs:
        if os.path.exists(pdf_path):
            pdf_to_test = pdf_path
            break
    
    if pdf_to_test:
        test_pdf_processing(pdf_to_test)
    else:
        print("未找到测试PDF文件，请提供PDF路径:")
        print("用法: python test_pdf_processing.py <pdf_path>")
        
        if len(sys.argv) > 1:
            test_pdf_processing(sys.argv[1])

