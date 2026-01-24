# MinerU输出增强工具使用说明

## 功能概述

MinerU能够识别PDF中的图片和表格位置，但不会深入解析其内容。本工具使用配置的视觉模型（gemini-3-flash-preview）来：

1. **识别图片内容**：为MinerU标注的图片生成详细的文字描述
2. **提取表格内容**：从表格图片中提取完整的表格数据，转换为Markdown格式

## 工具位置

- **单文件处理**：`utils/enhance_mineru_output.py`
- **批量处理**：`scripts/enhance_all_mineru_outputs.py`

## 使用方法

### 1. 处理单个MinerU输出目录

```bash
cd /baai-cwm-vepfs/cwm/hong.li/code/face/rag_system

# 处理指定目录
python utils/enhance_mineru_output.py --dir data/markdown_n/10\ rosneft2024/auto

# 只处理图片，不处理表格
python utils/enhance_mineru_output.py --dir data/markdown_n/10\ rosneft2024/auto --no-tables

# 只处理表格，不处理图片
python utils/enhance_mineru_output.py --dir data/markdown_n/10\ rosneft2024/auto --no-images

# 指定模型
python utils/enhance_mineru_output.py --dir data/markdown_n/10\ rosneft2024/auto --model gemini-3-flash-preview
```

### 2. 批量处理所有MinerU输出

```bash
# 使用默认目录（data/markdown_n 或 .env 中的 MARKDOWN_INPUT_DIR）
python scripts/enhance_all_mineru_outputs.py

# 若 MinerU 输出在自定义根目录，可指定 --root
python scripts/enhance_all_mineru_outputs.py --root /你的路径/MinerU根目录
```

## 输出文件

处理完成后，会在原目录下生成：

1. **`*_enhanced.md`**：增强后的markdown文件
   - 图片标记会添加描述：`![描述内容](images/xxx.jpg)`
   - 表格内容会以Markdown表格格式插入

2. **`*_content_list_enhanced.json`**：增强后的content_list.json
   - `image_caption`字段会填充图片描述
   - `table_body`字段会更新为提取的表格内容

## 工作原理

### 图片处理流程

1. 读取`content_list.json`，找到所有`type: "image"`的条目
2. 检查`image_caption`是否为空
3. 如果为空，使用视觉模型分析图片并生成描述
4. 更新markdown中的图片标记，添加描述文本
5. 更新`content_list.json`中的`image_caption`字段

### 表格处理流程

1. 读取`content_list.json`，找到所有`type: "table"`的条目
2. 使用视觉模型分析表格图片
3. 提取表格内容，转换为Markdown格式
4. 在markdown中插入表格内容（在表格图片附近）
5. 更新`content_list.json`中的`table_body`字段

## 配置要求

工具会自动从`.env`文件读取以下配置：

- `CUSTOM_LLM_API_KEY`：API密钥
- `CUSTOM_LLM_API_BASE`：API基础URL（默认：https://api.gpt.ge/v1）
- `CUSTOM_QA_MODEL`：使用的模型（默认：gemini-3-flash-preview）

## 依赖要求

```bash
pip install openai
```

## 注意事项

1. **API调用成本**：处理大量图片和表格会产生API调用费用
2. **处理时间**：每个图片/表格需要调用一次API，处理时间取决于API响应速度
3. **图片质量**：图片质量越高，识别效果越好
4. **表格复杂度**：复杂表格可能需要多次尝试才能完整提取

## 示例

### 处理前（MinerU输出）

```markdown
![](images/25e1420d333e594273ef61131c0e02c88a969073b76f24291193347600ce6ebf.jpg)
```

### 处理后（增强输出）

```markdown
![这是一张展示公司年度报告的封面图片，包含公司logo和标题文字](images/25e1420d333e594273ef61131c0e02c88a969073b76f24291193347600ce6ebf.jpg)
```

### 表格处理示例

**处理前**：
```markdown
![](images/4920f7ec072d6f3871150e08ced4746820d6439218d95e6c638750e595b820bb.jpg)
```

**处理后**：
```markdown
![](images/4920f7ec072d6f3871150e08ced4746820d6439218d95e6c638750e595b820bb.jpg)

## RM&ICS enhancement highlights for 2024

| RM&ICS enhancement initiatives | Results |
|-------------------------------|---------|
| Development and improvement of guidelines on RM&iCS | Development of a framework to assess the competencies... |
| ... | ... |
```

## 故障排除

### 问题1：API调用失败

**错误信息**：`API调用错误: ...`

**解决方案**：
- 检查`.env`文件中的API配置是否正确
- 确认API密钥有效
- 检查网络连接

### 问题2：图片编码失败

**错误信息**：`图片编码失败`

**解决方案**：
- 确认图片文件存在且可读
- 检查图片格式是否支持（jpg, png, gif, webp）

### 问题3：表格提取不完整

**可能原因**：
- 表格图片质量较低
- 表格结构复杂
- API响应被截断

**解决方案**：
- 可以手动检查并补充表格内容
- 尝试重新处理

## 后续集成

增强后的markdown文件可以直接用于RAG系统：

```bash
# 索引增强后的markdown文件（默认使用 MARKDOWN_INPUT_DIR 或 data/markdown_n）
python scripts/index_markdown.py

# 或指定目录
python scripts/index_markdown.py --dir /你的markdown根目录
```

系统会自动识别增强后的内容，包括图片描述和表格数据。  
**若 PDF 转成的 markdown 放在自定义目录**，参见 `docs/custom_markdown_dir.md`。
