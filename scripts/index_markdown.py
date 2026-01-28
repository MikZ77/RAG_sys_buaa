#!/usr/bin/env python3
"""
索引markdown文件到向量数据库
"""
import os
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from core import config
from app.main import RAGSystem
from document.document_processor import DocumentProcessor


def index_markdown_file(md_path: str, source_name: str = None, replace: bool = True):
    """
    索引单个markdown文件
    
    Args:
        md_path: markdown文件路径
        source_name: 来源名称（可选）
        replace: 是否先删除旧数据再索引（默认True，避免重复）
    """
    md_path = Path(md_path)
    
    if not md_path.exists():
        print(f"❌ 文件不存在: {md_path}")
        return False
    
    print(f"\n正在处理: {md_path.name}")
    
    # 初始化RAG系统（需要先初始化以访问vectordb）
    rag = RAGSystem()
    
    # 如果replace=True，先删除该文件的旧数据
    if replace:
        file_path_str = str(md_path.resolve())
        deleted_count = rag.vectordb.delete_by_file_path(file_path_str)
        if deleted_count > 0:
            print(f"  🗑️  删除了 {deleted_count} 个旧文档")
        else:
            print(f"  ℹ️  未找到旧数据，将新增")
    
    # 初始化文档处理器
    processor = DocumentProcessor()
    
    # 处理文件
    try:
        chunks = processor.process_file(str(md_path), source_name=source_name or md_path.stem)
        print(f"  ✓ 提取了 {len(chunks)} 个文本块")
    except Exception as e:
        print(f"  ❌ 处理失败: {e}")
        return False
    
    if not chunks:
        print(f"  ⚠️  未提取到内容")
        return False
    
    # 准备文档和元数据
    documents = [chunk['text'] for chunk in chunks]
    metadata = [chunk.get('metadata', {}) for chunk in chunks]
    
    # 索引文档
    try:
        rag.index_documents(documents, metadata=metadata, save=True)
        print(f"  ✓ 成功索引到向量数据库")
        return True
    except Exception as e:
        print(f"  ❌ 索引失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def index_markdown_directory(md_dir: str = None, pattern: str = "*.md"):
    """批量索引markdown目录（支持嵌套目录结构）"""
    if md_dir is None:
        md_dir = config.MARKDOWN_INPUT_DIR
    
    md_dir = Path(md_dir)
    
    if not md_dir.exists():
        print(f"❌ 目录不存在: {md_dir}")
        return
    
    print(f"正在索引目录: {md_dir}")
    print(f"文件模式: {pattern}\n")
    
    # 递归查找所有markdown文件（支持嵌套目录结构，如 markdown_n/文件名/auto/文件名.md）
    md_files = list(md_dir.rglob(pattern))
    
    if not md_files:
        print(f"⚠️  未找到匹配的文件")
        return
    
    print(f"找到 {len(md_files)} 个文件\n")
    
    success_count = 0
    for md_file in md_files:
        if index_markdown_file(str(md_file)):
            success_count += 1
    
    print(f"\n" + "=" * 60)
    print(f"索引完成: {success_count}/{len(md_files)} 个文件成功")
    print("=" * 60)


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='索引markdown文件到向量数据库')
    parser.add_argument('--file', type=str, help='单个markdown文件路径')
    parser.add_argument('--dir', type=str, help='markdown目录路径（默认: 从 MARKDOWN_INPUT_DIR 或 data/markdown_n 读取）')
    parser.add_argument('--pattern', type=str, default='*.md', help='文件匹配模式（默认: *.md）')
    parser.add_argument('--source', type=str, help='指定来源名称（可选）')
    parser.add_argument('--no-replace', action='store_true', help='不删除旧数据，直接新增（默认会先删除旧数据）')
    
    args = parser.parse_args()
    
    if args.file:
        # 索引单个文件
        index_markdown_file(args.file, args.source, replace=not args.no_replace)
    else:
        # 索引目录
        index_markdown_directory(args.dir, args.pattern)


if __name__ == "__main__":
    main()













