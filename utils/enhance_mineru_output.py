#!/usr/bin/env python3
"""
增强MinerU输出：使用视觉模型识别图片和表格内容
使用配置的gemini-3-flash-preview模型来识别MinerU标注的图片和表格位置，
并将识别结果填充到markdown中
"""
import json
import base64
import re
from pathlib import Path
from typing import Dict, List, Optional
import sys
import os

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# 直接读取配置，避免导入整个core模块
import os
from pathlib import Path as PathBase

# 读取.env文件
BASE_DIR = PathBase(__file__).resolve().parent.parent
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

# 读取配置值
CUSTOM_LLM_API_KEY = os.environ.get("CUSTOM_LLM_API_KEY", "")
CUSTOM_LLM_API_BASE = os.environ.get("CUSTOM_LLM_API_BASE", "https://api.gpt.ge/v1")
CUSTOM_QA_MODEL = os.environ.get("CUSTOM_QA_MODEL", "gemini-3-flash-preview")

# 使用requests直接调用API，避免openai库依赖问题
try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    print("警告: requests库未安装，请使用 'pip install requests' 安装")


def encode_image(image_path: Path) -> str:
    """将图片编码为base64"""
    with open(image_path, 'rb') as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def get_image_mime_type(image_path: Path) -> str:
    """获取图片的MIME类型"""
    ext = image_path.suffix.lower()
    mime_types = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.webp': 'image/webp'
    }
    return mime_types.get(ext, 'image/jpeg')


def analyze_image_with_vision_model(
    openai_client,
    image_path: Path,
    prompt: str,
    model: str = None
) -> str:
    """
    使用视觉模型分析图片
    
    Args:
        openai_client: API配置（api_key, api_base）
        image_path: 图片路径
        prompt: 提示词
        model: 模型名称（如果支持视觉）
    
    Returns:
        模型返回的文本描述
    """
    if not HAS_REQUESTS:
        print("  ⚠️  requests库未安装")
        return ""
    
    try:
        # 读取图片并编码
        image_data = encode_image(image_path)
        mime_type = get_image_mime_type(image_path)
        
        # 使用OpenAI兼容API的视觉功能
        # 直接使用requests调用API
        api_key, api_base = openai_client
        
        url = f"{api_base.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": model or CUSTOM_QA_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{image_data}"
                            }
                        }
                    ]
                }
            ],
            # 可通过环境变量调整，避免大图表/长表格输出被截断
            "max_tokens": _safe_int_env("MINERU_ENHANCE_MAX_TOKENS", 2000),
            "temperature": 0.3
        }
        
        response = requests.post(url, json=payload, headers=headers, timeout=60)
        response.raise_for_status()
        result = response.json()
        
        return result["choices"][0]["message"]["content"].strip()
            
    except Exception as e:
        print(f"  ⚠️  图片分析失败: {e}")
        return ""


def _safe_int_env(name: str, default: int) -> int:
    v = os.environ.get(name, "").strip()
    if not v:
        return default
    try:
        n = int(v)
        return n if n > 0 else default
    except Exception:
        return default


def _extract_fenced_block(text: str, fence_lang: str) -> str:
    """
    提取 ```lang ... ``` 代码块内容（若不存在则返回空字符串）
    """
    if not text:
        return ""
    pattern = rf"```{re.escape(fence_lang)}\s*\n(.*?)\n```"
    m = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    return (m.group(1).strip() if m else "")


def _tsv_to_markdown(rows: List[List[str]]) -> str:
    if not rows:
        return ""
    # 规范化列数：按最大列数补齐
    col_n = max(len(r) for r in rows)
    norm = []
    for r in rows:
        r2 = (r + [""] * (col_n - len(r)))[:col_n]
        norm.append([c.replace("\n", " ").strip() for c in r2])

    header = norm[0]
    body = norm[1:] if len(norm) > 1 else []

    def esc(cell: str) -> str:
        return cell.replace("|", "\\|")

    lines = []
    lines.append("| " + " | ".join(esc(c) for c in header) + " |")
    lines.append("| " + " | ".join(":---:" if i > 0 else ":---" for i in range(col_n)) + " |")
    for r in body:
        lines.append("| " + " | ".join(esc(c) for c in r) + " |")
    return "\n".join(lines)


def _parse_tsv(tsv: str) -> List[List[str]]:
    lines = [ln.strip("\r") for ln in (tsv or "").splitlines() if ln.strip()]
    return [ln.split("\t") for ln in lines]


def extract_table_from_image(
    openai_client,
    image_path: Path,
    model: str = None
) -> str:
    """
    从表格图片中提取表格内容
    
    Args:
        openai_client: OpenAI客户端（兼容API）
        image_path: 表格图片路径
        model: 模型名称
    
    Returns:
        提取的表格内容（Markdown格式）
    """
    prompt = """请仔细分析这张图片中的表格，提取所有表格内容并输出为 TSV（用制表符分隔），以便我能稳定地转换成 Markdown 表格。

要求：
1. 识别表格的所有行和列
2. 保持表格的结构和层次关系
3. 提取所有文本内容，包括数字、单位、符号等
4. 先输出一个 TSV：每一行代表表格一行；单元格之间用 **Tab** 分隔（\\t）；不要在单元格内使用 Tab
5. 如果表格有标题或说明，请在表格前添加

输出格式示例（必须包含 tsv 代码块）：
## 表格标题（如果有）

```tsv
列1\t列2\t列3
数据1\t数据2\t数据3
```

注意：
- 空单元格请留空（两个 Tab 之间为空）
- 数字中的逗号/括号保留原样
- 不要省略任何列（哪怕整列为空也要保留占位）
"""
    retries = _safe_int_env("MINERU_ENHANCE_TABLE_RETRIES", 1)
    raw = analyze_image_with_vision_model(openai_client, image_path, prompt, model)
    tsv = _extract_fenced_block(raw, "tsv")
    if tsv:
        rows = _parse_tsv(tsv)
        md = _tsv_to_markdown(rows)
        if md:
            return md
    # 可选：明显不合格时重试一次（比如模型没输出 tsv）
    if retries > 0:
        retry_prompt = prompt + "\n\n你刚才没有按要求输出 ```tsv``` 代码块。请严格按格式重新输出（只要标题+tsv 代码块即可）。"
        raw2 = analyze_image_with_vision_model(openai_client, image_path, retry_prompt, model)
        tsv2 = _extract_fenced_block(raw2, "tsv")
        if tsv2:
            rows2 = _parse_tsv(tsv2)
            md2 = _tsv_to_markdown(rows2)
            if md2:
                return md2
    # 兜底：如果模型没按要求给 tsv，就返回原始文本（后续仍会插入 md 里，便于人工修）
    return raw.strip()


def describe_image_content(
    openai_client,
    image_path: Path,
    model: str = None
) -> str:
    """
    描述图片内容
    
    Args:
        openai_client: OpenAI客户端（兼容API）
        image_path: 图片路径
        model: 模型名称
    
    Returns:
        图片内容描述
    """
    prompt = """请仔细分析这张图片，并用 Markdown 输出“可检索、可复述”的解析结果。

要求：
1. 先用 1-2 句概括图片是什么（图表/流程图/示意图/照片等）
2. 尽可能识别图片中的关键文字（标题、图例、轴标签、单位、注释）
3. 如果是图表（折线/柱状/饼图等）：
   - 给出图表类型
   - 写明横轴/纵轴含义与单位
   - 总结趋势与对比（上升/下降/拐点/最大最小/异常点）
   - 尽量列出 3-8 个关键数值（若能明确读到）
4. 如果不是图表，也请描述其结构、要点与含义
5. 仅输出 Markdown（允许列表/小标题），不要输出无关解释
6. 用中文输出，语言简洁准确

请提供详细的描述："""
    return analyze_image_with_vision_model(openai_client, image_path, prompt, model)


def _should_force_describe_image(image_item: Dict, image_path: Path, force_images: bool) -> bool:
    """
    MinerU 往往会给图片填一个 caption（比如 "Fig. 3 ..."），但这对图表类内容通常不够。
    这里做一个启发式判断：caption 太短/过于模板化/图片较大时，仍然走视觉模型生成可检索描述。
    """
    if force_images:
        return True

    caps = image_item.get("image_caption") or []
    caption = " ".join([c for c in caps if isinstance(c, str)]).strip()
    if not caption:
        return True

    if len(caption) < 30:
        return True
    if re.match(r"^\s*(fig(\.|ure)?|figure)\b", caption, flags=re.IGNORECASE):
        return True
    if re.match(r"^\s*图\s*\d+", caption):
        return True

    try:
        # 大图表往往更需要“看图说话”
        if image_path.exists() and image_path.stat().st_size >= 2_000_000:  # >= 2MB
            return True
    except Exception:
        pass

    return False


def enhance_mineru_markdown(
    markdown_dir: Path,
    enhance_images: bool = True,
    enhance_tables: bool = True,
    model: str = None,
    force_images: bool = False,
) -> bool:
    """
    增强MinerU输出的markdown文件
    
    Args:
        markdown_dir: MinerU输出目录（包含.md、content_list.json、images等）
        enhance_images: 是否增强图片描述
        enhance_tables: 是否增强表格内容
        model: 使用的模型名称
    
    Returns:
        是否成功
    """
    markdown_dir = Path(markdown_dir)
    
    # 查找markdown文件
    md_files = list(markdown_dir.glob("*.md"))
    if not md_files:
        print(f"❌ 未找到markdown文件: {markdown_dir}")
        return False
    
    md_file = md_files[0]  # 通常只有一个
    content_list_file = markdown_dir / f"{md_file.stem}_content_list.json"
    images_dir = markdown_dir / "images"
    
    if not content_list_file.exists():
        print(f"❌ 未找到content_list.json: {content_list_file}")
        return False
    
    if not images_dir.exists():
        print(f"❌ 未找到images目录: {images_dir}")
        return False
    
    print(f"正在处理: {md_file.name}")
    print(f"输出目录: {markdown_dir}\n")
    
    # 读取content_list.json
    with open(content_list_file, 'r', encoding='utf-8') as f:
        content_list = json.load(f)
    
    # 初始化API配置
    if not HAS_REQUESTS:
        print("❌ requests库未安装，请使用 'pip install requests' 安装")
        return False
    
    if not CUSTOM_LLM_API_KEY:
        print("❌ CUSTOM_LLM_API_KEY未设置")
        return False
    
    try:
        # 使用元组存储API配置
        openai_client = (CUSTOM_LLM_API_KEY, CUSTOM_LLM_API_BASE)
        used_model = model or CUSTOM_QA_MODEL
        print(f"✓ API客户端初始化成功")
        print(f"✓ API Base: {CUSTOM_LLM_API_BASE}")
        print(f"✓ 使用模型: {used_model}\n")
    except Exception as e:
        print(f"❌ API客户端初始化失败: {e}")
        return False
    
    # 读取markdown内容
    with open(md_file, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # 处理图片
    if enhance_images:
        images = [item for item in content_list if item.get('type') == 'image']
        print(f"找到 {len(images)} 个图片，开始处理...\n")
        
        for idx, image_item in enumerate(images, 1):
            img_path = images_dir / Path(image_item['img_path']).name
            
            if not img_path.exists():
                print(f"  [{idx}/{len(images)}] ⚠️  图片不存在: {img_path.name}")
                continue
            
            print(f"  [{idx}/{len(images)}] 处理图片: {img_path.name}")
            
            # MinerU 的 image_caption 往往只是 "Fig. x ..."，对大图表不够；必要时强制重新描述
            if not _should_force_describe_image(image_item, img_path, force_images):
                print(f"    ⏭️  已有描述且较完整，跳过")
                continue
            
            # 使用视觉模型描述图片
            description = describe_image_content(openai_client, img_path, model or CUSTOM_QA_MODEL)
            
            if description:
                # 更新content_list中的描述
                image_item['image_caption'] = [description]
                
                # 在 markdown 中注入“完整描述块”，避免只放在 alt 文本里被截断（不利于检索）
                # 兼容两种情况：![](path) 或 ![alt](path)
                md_img_path = image_item["img_path"]
                img_markdown_pattern = rf"!\[[^\]]*\]\({re.escape(md_img_path)}\)"
                short_alt = re.sub(r"\s+", " ", description.strip())[:100]
                replacement = (
                    f"![{short_alt}]({md_img_path})"
                    f"\n\n**图片解析**：\n{description.strip()}\n"
                )
                md_content = re.sub(img_markdown_pattern, replacement, md_content, count=1)
                
                print(f"    ✓ 已生成描述: {description[:80]}...")
            else:
                print(f"    ⚠️  未能生成描述")
    
    # 处理表格
    if enhance_tables:
        tables = [item for item in content_list if item.get('type') == 'table']
        print(f"\n找到 {len(tables)} 个表格，开始处理...\n")
        
        for idx, table_item in enumerate(tables, 1):
            img_path = images_dir / Path(table_item['img_path']).name
            
            if not img_path.exists():
                print(f"  [{idx}/{len(tables)}] ⚠️  表格图片不存在: {img_path.name}")
                continue
            
            print(f"  [{idx}/{len(tables)}] 处理表格: {img_path.name}")
            
            # 检查现有table_body是否完整
            existing_body = table_item.get('table_body', '')
            # 如果已有表格内容，可以选择是否重新提取（用于增强）
            # 这里我们总是尝试提取，以便获得更完整的内容
            print(f"    现有表格内容长度: {len(existing_body)}字符")
            
            # 使用视觉模型提取表格
            table_content = extract_table_from_image(openai_client, img_path, model or CUSTOM_QA_MODEL)
            
            if table_content:
                # 更新table_body（使用新提取的内容）
                table_item['table_body'] = table_content
                
                # 在markdown中查找并替换表格
                # 方法1: 查找表格图片标记
                table_img_pattern = re.escape(f"![]({table_item['img_path']})")
                
                # 方法2: 查找HTML表格标签（如果存在）
                if existing_body and existing_body.startswith('<table'):
                    # 替换现有的HTML表格
                    md_content = re.sub(
                        re.escape(existing_body),
                        table_content,
                        md_content,
                        count=1
                    )
                else:
                    # 在表格图片后插入新的表格内容
                    # 查找图片标记后的位置
                    img_match = re.search(table_img_pattern, md_content)
                    if img_match:
                        # 在图片后插入表格内容
                        insert_pos = img_match.end()
                        # 检查是否已有表格内容
                        next_lines = md_content[insert_pos:insert_pos+200]
                        if '<table' not in next_lines:
                            # 插入新表格
                            md_content = (
                                md_content[:insert_pos] + 
                                f"\n\n{table_content}\n\n" + 
                                md_content[insert_pos:]
                            )
                    else:
                        # 如果找不到图片，尝试在caption后插入
                        table_caption = ' '.join(table_item.get('table_caption', []))
                        if table_caption:
                            caption_pattern = re.escape(table_caption)
                            md_content = re.sub(
                                f"({caption_pattern})",
                                f"\\1\n\n{table_content}\n\n",
                                md_content,
                                count=1
                            )
                
                print(f"    ✓ 已提取表格内容: {len(table_content)}字符")
            else:
                print(f"    ⚠️  未能提取表格内容")
    
    # 保存更新后的文件
    # 保存markdown
    output_md = markdown_dir / f"{md_file.stem}_enhanced.md"
    with open(output_md, 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"\n✓ 已保存增强后的markdown: {output_md.name}")
    
    # 保存更新后的content_list.json
    output_json = markdown_dir / f"{md_file.stem}_content_list_enhanced.json"
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(content_list, f, ensure_ascii=False, indent=2)
    print(f"✓ 已保存增强后的content_list: {output_json.name}")
    
    return True


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='使用视觉模型增强MinerU输出的图片和表格内容'
    )
    parser.add_argument(
        '--dir',
        type=str,
        required=True,
        help='MinerU输出目录（包含.md、content_list.json、images等）'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help=f'使用的模型（默认: {CUSTOM_QA_MODEL}）'
    )
    parser.add_argument(
        '--no-images',
        action='store_true',
        help='不处理图片'
    )
    parser.add_argument(
        '--force-images',
        action='store_true',
        help='强制对所有图片做视觉描述（即使MinerU已有image_caption）'
    )
    parser.add_argument(
        '--no-tables',
        action='store_true',
        help='不处理表格'
    )
    
    args = parser.parse_args()
    
    success = enhance_mineru_markdown(
        markdown_dir=Path(args.dir),
        enhance_images=not args.no_images,
        enhance_tables=not args.no_tables,
        model=args.model,
        force_images=args.force_images
    )
    
    if success:
        print("\n✓ 处理完成！")
    else:
        print("\n❌ 处理失败")
        sys.exit(1)


if __name__ == "__main__":
    main()
