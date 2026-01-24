#!/usr/bin/env python3
"""
使用Gemini模型为每个文档生成3个高质量的问答对作为Ground Truth
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple

import pandas as pd
import requests

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# 加载配置
try:
    from core import config
    CUSTOM_LLM_API_KEY = config.CUSTOM_LLM_API_KEY
    CUSTOM_LLM_API_BASE = config.CUSTOM_LLM_API_BASE
    CUSTOM_QA_MODEL = config.CUSTOM_QA_MODEL
    DATA_PATH = config.DATA_PATH
    MARKDOWN_INPUT_DIR = config.MARKDOWN_INPUT_DIR
    GROUND_TRUTH_OUTPUT = config.GROUND_TRUTH_OUTPUT
except ImportError:
    # 如果无法导入，从环境变量读取
    BASE_DIR = project_root
    _env_file = BASE_DIR / ".env"
    if _env_file.exists():
        with open(_env_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value
    
    CUSTOM_LLM_API_KEY = os.environ.get("CUSTOM_LLM_API_KEY", "")
    CUSTOM_LLM_API_BASE = os.environ.get("CUSTOM_LLM_API_BASE", "https://api.gpt.ge/v1")
    CUSTOM_QA_MODEL = os.environ.get("CUSTOM_QA_MODEL", "gemini-3-flash-preview")
    DATA_PATH = os.environ.get("DATA_PATH", str(BASE_DIR / "data"))
    MARKDOWN_INPUT_DIR = os.environ.get("MARKDOWN_INPUT_DIR", str(Path(DATA_PATH) / "markdown_n"))
    GROUND_TRUTH_OUTPUT = os.environ.get("GROUND_TRUTH_OUTPUT", str(Path(DATA_PATH) / "ground_truth.xlsx"))


def call_llm_api(prompt: str, model: str = None, max_tokens: int = 2000) -> str:
    """
    调用LLM API生成内容
    
    Args:
        prompt: 提示词
        model: 模型名称
        max_tokens: 最大token数
    
    Returns:
        API返回的文本内容
    """
    if not CUSTOM_LLM_API_KEY:
        raise ValueError("CUSTOM_LLM_API_KEY未设置")
    
    url = f"{CUSTOM_LLM_API_BASE.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {CUSTOM_LLM_API_KEY}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": model or CUSTOM_QA_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.3  # 较低温度以获得更准确的结果
    }
    
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=120)
        response.raise_for_status()
        result = response.json()
        return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"  ⚠️  API调用失败: {e}")
        raise


def generate_qa_pairs(document_content: str, document_name: str) -> List[Tuple[str, str]]:
    """
    为文档生成3个高质量的问答对
    
    Args:
        document_content: 文档内容（markdown格式）
        document_name: 文档名称
    
    Returns:
        问答对列表，每个元素为(问题, 回答)的元组
    """
    # 限制文档长度，避免超出token限制
    max_content_length = 50000  # 约50000字符
    if len(document_content) > max_content_length:
        document_content = document_content[:max_content_length] + "\n\n[文档内容已截断...]"
    
    prompt = f"""你是一位专业的文档分析专家。请仔细阅读以下文档内容，为这份文档生成3个高质量的问答对。

文档名称：{document_name}

文档内容：
{document_content}

要求：
1. **问题质量**：
   - 问题要准确、具体、有意义
   - 问题应该能够从文档中找到明确的答案
   - 避免过于宽泛或模糊的问题
   - 问题应该涵盖文档的不同重要方面（如财务数据、业务情况、战略规划等）

2. **答案质量**：
   - 答案必须基于文档内容，准确无误
   - 答案要完整、清晰、有逻辑
   - 如果涉及数据，要包含具体数字和单位
   - 答案要能够直接回答对应的问题

3. **多样性**：
   - 3个问题应该覆盖文档的不同主题和方面
   - 避免问题过于相似或重复

4. **输出格式**：
   请严格按照以下JSON格式输出，不要添加任何其他内容：
   {{
     "qa_pairs": [
       {{
         "question": "问题1",
         "answer": "回答1"
       }},
       {{
         "question": "问题2",
         "answer": "回答2"
       }},
       {{
         "question": "问题3",
         "answer": "回答3"
       }}
     ]
   }}

请开始生成："""

    try:
        response_text = call_llm_api(prompt, max_tokens=3000)
        
        # 尝试解析JSON响应
        # 有时模型会在JSON前后添加markdown代码块标记
        response_text = response_text.strip()
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        response_text = response_text.strip()
        
        # 解析JSON
        result = json.loads(response_text)
        qa_pairs = result.get("qa_pairs", [])
        
        if len(qa_pairs) != 3:
            print(f"    ⚠️  警告：生成了 {len(qa_pairs)} 个问答对，期望3个")
        
        # 提取问答对
        pairs = []
        for qa in qa_pairs[:3]:  # 只取前3个
            question = qa.get("question", "").strip()
            answer = qa.get("answer", "").strip()
            if question and answer:
                pairs.append((question, answer))
        
        if len(pairs) < 3:
            print(f"    ⚠️  警告：有效问答对数量不足（{len(pairs)}/3）")
        
        return pairs
        
    except json.JSONDecodeError as e:
        print(f"    ❌ JSON解析失败: {e}")
        print(f"    响应内容: {response_text[:500]}")
        return []
    except Exception as e:
        print(f"    ❌ 生成问答对失败: {e}")
        return []


def process_all_documents(markdown_dir: Path, output_file: Path) -> pd.DataFrame:
    """
    处理所有文档，生成Ground Truth
    
    Args:
        markdown_dir: markdown文件目录
        output_file: 输出Excel文件路径
    
    Returns:
        生成的DataFrame
    """
    # 查找所有markdown文件（优先使用enhanced版本）
    md_files = []
    for md_file in markdown_dir.rglob("*.md"):
        # 跳过enhanced文件（我们会单独处理）
        if "_enhanced.md" in md_file.name:
            continue
        md_files.append(md_file)
    
    # 按文件名排序
    md_files.sort(key=lambda x: x.name)
    
    print(f"找到 {len(md_files)} 个文档需要处理\n")
    
    all_data = []
    
    for idx, md_file in enumerate(md_files, 1):
        # 检查是否有enhanced版本
        enhanced_file = md_file.parent / f"{md_file.stem}_enhanced.md"
        if enhanced_file.exists():
            content_file = enhanced_file
            print(f"[{idx}/{len(md_files)}] 处理: {md_file.stem} (使用enhanced版本)")
        else:
            content_file = md_file
            print(f"[{idx}/{len(md_files)}] 处理: {md_file.stem}")
        
        # 读取文档内容
        try:
            with open(content_file, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            print(f"  ❌ 读取文件失败: {e}")
            continue
        
        if not content.strip():
            print(f"  ⚠️  文件为空，跳过")
            continue
        
        # 生成问答对
        print(f"  正在生成问答对...")
        qa_pairs = generate_qa_pairs(content, md_file.stem)
        
        if len(qa_pairs) < 3:
            print(f"  ⚠️  生成的问答对不足3个，跳过此文档")
            continue
        
        # 构建数据行
        row = {
            "文件名": md_file.stem,  # 使用文件名（不含扩展名）
            "问题1": qa_pairs[0][0],
            "回答1": qa_pairs[0][1],
            "问题2": qa_pairs[1][0],
            "回答2": qa_pairs[1][1],
            "问题3": qa_pairs[2][0],
            "回答3": qa_pairs[2][1]
        }
        
        all_data.append(row)
        print(f"  ✓ 成功生成3个问答对\n")
    
    # 创建DataFrame
    df = pd.DataFrame(all_data)
    return df


def main():
    parser = argparse.ArgumentParser(description="生成Ground Truth问答对")
    parser.add_argument(
        "--input_dir",
        type=str,
        default=MARKDOWN_INPUT_DIR,
        help="markdown 文件目录（默认: MARKDOWN_INPUT_DIR）"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=GROUND_TRUTH_OUTPUT,
        help="输出 Excel 路径（默认: GROUND_TRUTH_OUTPUT 或 data/ground_truth.xlsx）"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=CUSTOM_QA_MODEL,
        help="使用的模型名称"
    )
    
    args = parser.parse_args()
    
    markdown_dir = Path(args.input_dir)
    output_file = Path(args.output)
    
    if not markdown_dir.exists():
        print(f"❌ 输入目录不存在: {markdown_dir}")
        sys.exit(1)
    
    # 检查API配置
    if not CUSTOM_LLM_API_KEY:
        print("❌ CUSTOM_LLM_API_KEY未设置")
        sys.exit(1)
    
    print("=" * 60)
    print("Ground Truth生成工具")
    print("=" * 60)
    print(f"输入目录: {markdown_dir}")
    print(f"输出文件: {output_file}")
    print(f"使用模型: {args.model}")
    print(f"API Base: {CUSTOM_LLM_API_BASE}")
    print("=" * 60)
    print()
    
    # 处理所有文档
    df = process_all_documents(markdown_dir, output_file)
    
    if df.empty:
        print("❌ 没有生成任何数据")
        sys.exit(1)
    
    # 保存到Excel
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(output_file, index=False, engine='openpyxl')
    
    print("=" * 60)
    print("生成完成！")
    print(f"共生成 {len(df)} 个文档的Ground Truth")
    print(f"输出文件: {output_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()
