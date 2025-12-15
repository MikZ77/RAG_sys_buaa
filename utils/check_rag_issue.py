#!/usr/bin/env python3
"""
快速检查RAG系统问题
"""
import os
import sys

# 添加路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def check_files():
    """检查文件结构"""
    print("=" * 60)
    print("检查文件结构")
    print("=" * 60)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    markdown_dir = os.path.join(data_dir, "markdown")
    vector_db_dir = os.path.join(base_dir, "vector_db")
    
    print(f"\n1. 数据目录: {data_dir}")
    print(f"   存在: {os.path.exists(data_dir)}")
    
    print(f"\n2. Markdown目录: {markdown_dir}")
    print(f"   存在: {os.path.exists(markdown_dir)}")
    
    if os.path.exists(markdown_dir):
        md_files = [f for f in os.listdir(markdown_dir) if f.endswith('.md')]
        print(f"   Markdown文件数: {len(md_files)}")
        
        # 查找中国海油文件
        haiyang_files = [f for f in md_files if '海洋' in f or '海油' in f]
        print(f"   中国海油相关文件: {len(haiyang_files)}")
        if haiyang_files:
            for f in sorted(haiyang_files):
                file_path = os.path.join(markdown_dir, f)
                size = os.path.getsize(file_path) / 1024
                print(f"     - {f} ({size:.1f} KB)")
    
    print(f"\n3. 向量数据库目录: {vector_db_dir}")
    print(f"   存在: {os.path.exists(vector_db_dir)}")
    
    if os.path.exists(vector_db_dir):
        files = os.listdir(vector_db_dir)
        print(f"   文件数: {len(files)}")
        for f in files:
            file_path = os.path.join(vector_db_dir, f)
            if os.path.isfile(file_path):
                size = os.path.getsize(file_path) / 1024
                print(f"     - {f} ({size:.1f} KB)")


def check_config():
    """检查配置"""
    print("\n" + "=" * 60)
    print("检查配置")
    print("=" * 60)
    
    try:
        import config
        
        print(f"\n向量数据库路径: {config.VECTOR_DB_PATH}")
        print(f"数据路径: {config.DATA_PATH}")
        print(f"Top K: {config.TOP_K}")
        print(f"Embedding模型: {config.EMBEDDING_MODEL}")
        print(f"启用Generative RAG: {config.ENABLE_GENERATIVE_RAG}")
        print(f"最大循环数: {config.GENERATIVE_MAX_LOOPS}")
        print(f"信心阈值: {config.GENERATIVE_CONFIDENCE_THRESHOLD}")
        
        # 检查API密钥
        has_openai = bool(config.OPENAI_API_KEY)
        has_anthropic = bool(config.ANTHROPIC_API_KEY)
        has_custom = bool(config.CUSTOM_LLM_API_KEY)
        
        print(f"\nAPI密钥配置:")
        print(f"  OpenAI: {'✓' if has_openai else '✗'}")
        print(f"  Anthropic: {'✓' if has_anthropic else '✗'}")
        print(f"  Custom: {'✓' if has_custom else '✗'}")
        
        if not (has_openai or has_anthropic or has_custom):
            print("\n⚠️  警告: 未配置API密钥，将使用简化模式")
        
    except Exception as e:
        print(f"❌ 配置检查失败: {e}")


def analyze_query():
    """分析查询问题"""
    print("\n" + "=" * 60)
    print("分析查询问题")
    print("=" * 60)
    
    query = "中国海油 2024 年报 储量 产量 可持续性"
    
    print(f"\n原始查询: {query}")
    print(f"查询长度: {len(query)} 字符")
    
    # 分析关键词
    keywords = ["中国海油", "海油", "2024", "年报", "储量", "产量", "可持续性", "可持续"]
    print(f"\n关键词: {', '.join(keywords)}")
    
    print("\n可能的问题:")
    print("1. 向量数据库可能为空（未索引文档）")
    print("2. 查询与文档的语义不匹配")
    print("3. 查询重写可能改变了查询意图")
    print("4. 文档中可能使用的是'中海洋'而不是'中国海油'")
    
    print("\n建议:")
    print("1. 检查向量数据库是否已索引文档")
    print("2. 尝试更简单的查询，如'储量'或'产量'")
    print("3. 检查文档中实际使用的术语（可能是'中海洋'）")
    print("4. 如果向量数据库为空，运行索引脚本")


def check_sample_content():
    """检查示例文档内容"""
    print("\n" + "=" * 60)
    print("检查示例文档内容")
    print("=" * 60)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    markdown_dir = os.path.join(base_dir, "data", "markdown")
    
    # 查找中国海油2024文件
    target_file = None
    if os.path.exists(markdown_dir):
        for f in os.listdir(markdown_dir):
            if '海洋' in f and '2024' in f:
                target_file = os.path.join(markdown_dir, f)
                break
    
    if target_file and os.path.exists(target_file):
        print(f"\n找到文件: {os.path.basename(target_file)}")
        
        # 读取前几行，查找关键词
        try:
            with open(target_file, 'r', encoding='utf-8') as f:
                content = f.read(5000)  # 读取前5000字符
                
            keywords = ["储量", "产量", "可持续", "2024"]
            found_keywords = []
            for kw in keywords:
                if kw in content:
                    found_keywords.append(kw)
            
            print(f"找到的关键词: {', '.join(found_keywords) if found_keywords else '无'}")
            
            # 查找包含关键词的句子
            lines = content.split('\n')
            relevant_lines = []
            for line in lines[:50]:  # 检查前50行
                if any(kw in line for kw in keywords):
                    relevant_lines.append(line.strip()[:100])
                    if len(relevant_lines) >= 3:
                        break
            
            if relevant_lines:
                print("\n相关内容片段:")
                for i, line in enumerate(relevant_lines, 1):
                    print(f"  {i}. {line}...")
        except Exception as e:
            print(f"读取文件失败: {e}")
    else:
        print("\n未找到中国海油2024文件")


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("RAG系统问题诊断")
    print("=" * 60)
    
    check_files()
    check_config()
    analyze_query()
    check_sample_content()
    
    print("\n" + "=" * 60)
    print("诊断完成")
    print("=" * 60)
    
    print("\n下一步操作建议:")
    print("1. 如果向量数据库为空，运行: python index_markdown.py")
    print("2. 如果已索引但检索不到，尝试简化查询")
    print("3. 检查文档中使用的实际术语")


if __name__ == "__main__":
    main()













