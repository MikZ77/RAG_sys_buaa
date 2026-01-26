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


def index_markdown_file(md_path: str, source_name: str = None):
    """索引单个markdown文件"""
    md_path = Path(md_path)
    
    if not md_path.exists():
        print(f"❌ 文件不存在: {md_path}")
        return False
    
    print(f"\n正在处理: {md_path.name}")
    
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
    
    # 初始化RAG系统
    rag = RAGSystem()
    
    # 准备文档和元数据
    documents = [chunk['text'] for chunk in chunks]
    metadata = [chunk.get('metadata', {}) for chunk in chunks]
    
    # 索引文档（在关键步骤前后打印内存，定位瞬时峰值）
    try:
        mem_before = _get_mem_mb()
        mem_s_before = f"{mem_before:.0f}" if mem_before is not None else "N/A"
        print(f"  [mem: {mem_s_before} MB] 开始索引 {len(documents)} 个 chunk...", flush=True)
        
        rag.index_documents(documents, metadata=metadata, save=True)
        
        mem_after = _get_mem_mb()
        mem_s_after = f"{mem_after:.0f}" if mem_after is not None else "N/A"
        print(f"  ✓ 成功索引到向量数据库  [mem: {mem_s_after} MB]", flush=True)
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
    mem = _get_mem_mb()
    mem_s = f"{mem:.0f}" if mem is not None else "N/A"
    print(f"[mem: {mem_s} MB] 开始索引 (若中途被 kill，可据此判断是否 OOM)\n", flush=True)

    success_count = 0
    for i, md_file in enumerate(md_files):
        mem = _get_mem_mb()
        mem_s = f"{mem:.0f}" if mem is not None else "N/A"
        print(f"[{i + 1}/{len(md_files)}]  [mem: {mem_s} MB] ", end="", flush=True)
        try:
            if index_markdown_file(str(md_file)):
                success_count += 1
        except MemoryError as e:
            print(f"\n❌ MemoryError（疑似 OOM）: {e}", flush=True)
            raise
        except Exception as e:
            print(f"\n❌ 未预期异常: {e}", flush=True)
            raise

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
    
    args = parser.parse_args()
    
    if args.file:
        # 索引单个文件
        index_markdown_file(args.file, args.source)
    else:
        # 索引目录
        index_markdown_directory(args.dir, args.pattern)


if __name__ == "__main__":
    main()













