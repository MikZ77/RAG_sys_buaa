import os
import pathlib
import pymupdf4llm

# ================= 配置区域 =================
# 输入文件夹：存放 PDF 的地方
INPUT_FOLDER = '/baai-cwm-vepfs/cwm/hong.li/code/face/rag_system/pic5'

# 输出文件夹：存放生成的 Markdown (如果留空，默认在输入文件夹下创建 'markdown_output' 目录)
OUTPUT_FOLDER = '/baai-cwm-vepfs/cwm/hong.li/code/face/rag_system/data/markdown' 
# ===========================================

def convert_pdfs_to_markdown(input_dir, output_dir):
    # 1. 处理路径
    if not output_dir:
        output_dir = os.path.join(input_dir, 'markdown_output')
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"已创建输出目录: {output_dir}")

    # 获取所有 PDF 文件
    files = [f for f in os.listdir(input_dir) if f.lower().endswith('.pdf')]
    total = len(files)
    
    print(f"共找到 {total} 个 PDF 文件，准备开始转换...\n")

    for index, filename in enumerate(files):
        pdf_path = os.path.join(input_dir, filename)
        
        # 构建输出文件名 (将 .pdf 换成 .md)
        md_filename = os.path.splitext(filename)[0] + ".md"
        md_path = os.path.join(output_dir, md_filename)
        
        print(f"[{index+1}/{total}] 正在转换: {filename} ...", end="", flush=True)
        
        try:
            # 核心转换代码
            # pymupdf4llm 会自动识别标题、表格并转为 markdown 格式
            md_text = pymupdf4llm.to_markdown(pdf_path)
            
            # 写入文件
            with open(md_path, 'w', encoding='utf-8') as f:
                f.write(md_text)
                
            print(" 完成")
            
        except Exception as e:
            print(f" 失败! 错误信息: {e}")

    print(f"\n全部处理完毕。结果保存在: {output_dir}")

if __name__ == "__main__":
    # 检查输入路径是否存在
    if os.path.exists(INPUT_FOLDER):
        convert_pdfs_to_markdown(INPUT_FOLDER, OUTPUT_FOLDER)
    else:
        print(f"错误：输入路径不存在 - {INPUT_FOLDER}")