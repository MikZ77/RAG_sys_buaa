# 自定义 Markdown 目录使用说明

当 PDF 转成的 markdown 放在**自定义目录**（而非默认的 `data/markdown_n`）时，按下面方式配置，即可接上**索引、增强版 MinerU、构建向量库**等后续流程。

---

## 1. 配置方式

### 方式一：环境变量（推荐）

在项目根目录的 `.env` 中增加：

```ini
# 指定 markdown 根目录（PDF 转 md、MinerU 输出等）
MARKDOWN_INPUT_DIR=D:/你的路径/我的markdown

# 可选：Ground Truth 输出路径（默认 data/ground_truth.xlsx）
GROUND_TRUTH_OUTPUT=D:/你的路径/ground_truth.xlsx
```

或直接设置环境变量：

```bash
# Linux / macOS
export MARKDOWN_INPUT_DIR=/path/to/your/markdown

# Windows PowerShell
$env:MARKDOWN_INPUT_DIR = "D:\你的路径\我的markdown"
```

**说明**：若不设置 `MARKDOWN_INPUT_DIR`，默认使用 `DATA_PATH/markdown_n`（即 `data/markdown_n`）。

---

## 2. 构建向量库

`scripts/index_markdown.py` 会从 `MARKDOWN_INPUT_DIR` 读取默认目录，也支持通过参数覆盖：

```bash
# 使用配置的 MARKDOWN_INPUT_DIR（或 data/markdown_n）
python scripts/index_markdown.py

# 直接指定本次要索引的目录（覆盖配置）
python scripts/index_markdown.py --dir D:/你的路径/我的markdown

# 只索引单个文件
python scripts/index_markdown.py --file D:/你的路径/某文档.md
```

- 支持**嵌套目录**（如 `你的目录/子目录/auto/xxx.md`），会递归匹配 `*.md`。

---

## 3. 增强版 MinerU（图片、表格增强）

增强脚本依赖 **MinerU 的输出结构**：目录下需有  
`*.md`、`*_content_list.json`、`images/`。

### 3.1 单目录增强

`utils/enhance_mineru_output.py` 通过 `--dir` 指定**单个** MinerU 的 `auto` 目录，与“放在哪”无关，只需路径正确：

```bash
python utils/enhance_mineru_output.py --dir D:/你的路径/某PDF名/auto
```

### 3.2 批量增强

`scripts/enhance_all_mineru_outputs.py` 默认从 `MARKDOWN_INPUT_DIR` 作为 MinerU **根目录**，在其下找 `子目录/auto` 并批量增强。  
若你的 MinerU 根目录是自定义的，可以：

**选项 A：配置 `MARKDOWN_INPUT_DIR`**

在 `.env` 中设置 `MARKDOWN_INPUT_DIR=你的MinerU根目录`，然后：

```bash
python scripts/enhance_all_mineru_outputs.py
```

**选项 B：用 `--root` 临时指定**

```bash
python scripts/enhance_all_mineru_outputs.py --root D:/你的路径/MinerU根目录
```

- 期望结构：`根目录/子目录1/auto/`、`根目录/子目录2/auto/` …，即与 `data/markdown_n` 下的 `子目录/auto` 相同。

**注意**：若 markdown 是**其他工具**（如 pymupdf4llm、pdfplumber）直接转的，没有 `content_list.json` 和 `images/`，则**增强版 MinerU 不适用**，只能做**构建向量库**（`index_markdown`）。

---

## 4. 其他受影响脚本

| 脚本 / 模块            | 使用方式 |
|------------------------|----------|
| `utils/diagnose_rag.py` | 检查 md 时使用 `MARKDOWN_INPUT_DIR` |
| `app/web_app.py`       | 来源列表、侧栏路径使用 `MARKDOWN_INPUT_DIR` |
| `scripts/generate_ground_truth.py` | 输入：`--input_dir` 默认 `MARKDOWN_INPUT_DIR`。输出：`--output` 默认 `GROUND_TRUTH_OUTPUT`（或 `data/ground_truth.xlsx`），可用 `.env` 的 `GROUND_TRUTH_OUTPUT` 覆盖。 |
| `scripts/check_enhance_progress.sh` | 通过环境变量 `MARKDOWN_INPUT_DIR` 查找 `*_enhanced.md` 等，未设置则用 `data/markdown_n` |

---

## 5. 推荐流程小结

1. **统一入口**：在 `.env` 中设置  
   `MARKDOWN_INPUT_DIR=你的自定义目录`  
   这样索引、批量增强、诊断、Web、Ground Truth 等都会默认使用该目录。

2. **仅构建向量库**（任意 md，不限于 MinerU）：  
   `python scripts/index_markdown.py`  
   或  
   `python scripts/index_markdown.py --dir 你的目录`

3. **MinerU 输出 + 增强**：  
   - 单目录：`python utils/enhance_mineru_output.py --dir 某文档/auto`  
   - 批量：配置 `MARKDOWN_INPUT_DIR` 或 `--root`，再运行  
     `python scripts/enhance_all_mineru_outputs.py`

4. **增强后再索引**：  
   `python scripts/index_markdown.py`  
   会递归索引包括 `*_enhanced.md` 在内的所有 `.md`（可按需用 `--pattern` 过滤）。
