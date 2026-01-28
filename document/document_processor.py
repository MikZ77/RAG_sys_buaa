"""
文档处理模块：支持多种文档格式转换为markdown
支持格式：PDF、Web、TXT、MD等
"""
from __future__ import annotations
import os
import re
from typing import Dict, List
from pathlib import Path

import sys
import os
# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from core import config

# 尝试导入可选依赖
try:
    import pypandoc
    HAS_PANDOC = True
except ImportError:
    HAS_PANDOC = False
    print("警告: pypandoc未安装，PDF转markdown功能不可用。使用 'pip install pypandoc' 安装")

try:
    import requests
    from bs4 import BeautifulSoup
    HAS_WEB_PARSING = True
except ImportError:
    HAS_WEB_PARSING = False
    print("警告: requests/beautifulsoup4未安装，Web解析功能受限。使用 'pip install requests beautifulsoup4' 安装")

try:
    import PyPDF2
    HAS_PDF_DIRECT = True
except ImportError:
    HAS_PDF_DIRECT = False
    print("注意: PyPDF2未安装。使用 'pip install PyPDF2' 安装以获得更好的PDF支持")

try:
    import pymupdf4llm
    HAS_PYMUPDF4LLM = True
except ImportError:
    HAS_PYMUPDF4LLM = False
    print("注意: pymupdf4llm未安装。使用 'pip install pymupdf4llm' 安装以获得更好的PDF支持（支持图片和表格）")

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False
    print("注意: pdfplumber未安装。使用 'pip install pdfplumber' 安装以获得更好的表格提取支持")


class DocumentProcessor:
    """文档处理器，支持多种格式转换为markdown"""
    
    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        chunk_strategy: str = None,
    ):
        """
        初始化文档处理器
        
        Args:
            chunk_size: 文档分块大小
            chunk_overlap: 分块重叠大小
        """
        chunk_strategy = chunk_strategy or config.CHUNK_STRATEGY
        target_tokens = chunk_size or config.CHUNK_TARGET_TOKENS
        overlap_tokens = chunk_overlap or config.CHUNK_OVERLAP_TOKENS

        if chunk_strategy == "semantic":
            self.chunker = SemanticChunker(
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
                min_sentences=config.CHUNK_MIN_SENTENCES,
                max_sentences=config.CHUNK_MAX_SENTENCES,
            )
        else:
            self.chunker = SimpleChunker(
                chunk_size=target_tokens * 4,
                chunk_overlap=overlap_tokens * 4,
            )
    
    def process_file(self, file_path: str, source_name: str = None) -> List[Dict[str, str]]:
        """
        处理单个文件
        
        Args:
            file_path: 文件路径
            source_name: 来源名称（如用于追踪文档来源）
            
        Returns:
            处理后的文本块列表，每个元素包含文本和元数据
        """
        file_path = Path(file_path)
        source_name = source_name or file_path.stem
        
        # 根据文件扩展名选择处理方法
        ext = file_path.suffix.lower()
        
        if ext == '.pdf':
            content = self._process_pdf(file_path)
        elif ext in ['.html', '.htm']:
            content = self._process_html(file_path)
        elif ext in ['.txt', '.md']:
            content = self._process_text(file_path)
        elif ext == '.url' or 'http://' in str(file_path) or 'https://' in str(file_path):
            content = self._process_web_url(str(file_path))
        else:
            # 尝试使用pandoc转换
            if HAS_PANDOC:
                content = self._process_with_pandoc(file_path)
            else:
                content = self._process_text(file_path)
        
        # 将内容分块
        chunks = self.chunker.chunk(content, source_name, str(file_path))
        
        return chunks
    
    def _process_pdf(self, file_path: Path) -> str:
        """处理PDF文件，支持文字、图片和表格解析"""
        # 优先使用pymupdf4llm（支持图片和表格）
        if HAS_PYMUPDF4LLM:
            try:
                markdown_text = pymupdf4llm.to_markdown(str(file_path))
                if markdown_text and len(markdown_text.strip()) > 100:
                    print(f"✓ 使用pymupdf4llm成功处理PDF: {file_path.name}")
                    return markdown_text
            except Exception as e:
                print(f"使用pymupdf4llm转换PDF失败: {e}，尝试其他方法...")
        
        # 使用pdfplumber提取表格和文本
        if HAS_PDFPLUMBER:
            try:
                result = self._extract_pdf_with_tables(file_path)
                if result and len(result.strip()) > 100:
                    print(f"✓ 使用pdfplumber成功处理PDF: {file_path.name}")
                    return result
            except Exception as e:
                print(f"使用pdfplumber提取PDF失败: {e}，尝试其他方法...")
        
        # 使用pandoc（如果可用）
        if HAS_PANDOC:
            try:
                return pypandoc.convert_file(str(file_path), 'markdown')
            except Exception as e:
                print(f"使用pandoc转换PDF失败: {e}，尝试直接解析...")
        
        # 使用PyPDF2直接解析（最后备选）
        if HAS_PDF_DIRECT:
            try:
                return self._extract_pdf_text(file_path)
            except Exception as e:
                print(f"使用PyPDF2提取PDF文本失败: {e}")
        
        # 如果都失败，返回错误信息
        return f"错误: 无法处理PDF文件 {file_path}"
    
    def _extract_pdf_text(self, file_path: Path) -> str:
        """使用PyPDF2提取PDF文本"""
        text_parts = []
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num, page in enumerate(pdf_reader.pages):
                text = page.extract_text()
                text_parts.append(f"\n## 第 {page_num + 1} 页\n\n{text}")
        return '\n'.join(text_parts)
    
    def _extract_pdf_with_tables(self, file_path: Path) -> str:
        """使用pdfplumber提取PDF文本和表格"""
        import pdfplumber
        text_parts = []
        
        with pdfplumber.open(str(file_path)) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                # 提取文本
                text = page.extract_text()
                if text:
                    text_parts.append(f"\n## 第 {page_num} 页\n\n{text}")
                
                # 提取表格
                tables = page.extract_tables()
                if tables:
                    text_parts.append(f"\n### 第 {page_num} 页表格\n")
                    for table_idx, table in enumerate(tables, 1):
                        if table:
                            # 将表格转换为markdown格式
                            markdown_table = self._table_to_markdown(table)
                            text_parts.append(f"\n#### 表格 {table_idx}\n\n{markdown_table}\n")
        
        return '\n'.join(text_parts)
    
    def _table_to_markdown(self, table: list) -> str:
        """将表格数据转换为markdown格式"""
        if not table or not table[0]:
            return ""
        
        markdown_lines = []
        
        # 表头
        header = table[0]
        markdown_lines.append("| " + " | ".join(str(cell) if cell else "" for cell in header) + " |")
        markdown_lines.append("| " + " | ".join("---" for _ in header) + " |")
        
        # 表格内容
        for row in table[1:]:
            if row:
                markdown_lines.append("| " + " | ".join(str(cell) if cell else "" for cell in row) + " |")
        
        return "\n".join(markdown_lines)
    
    def _process_html(self, file_path: Path) -> str:
        """处理HTML文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            html_content = f.read()
        
        return self._html_to_markdown(html_content)
    
    def _process_text(self, file_path: Path) -> str:
        """处理纯文本文件"""
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    
    def _process_web_url(self, url: str) -> str:
        """处理Web URL"""
        if not HAS_WEB_PARSING:
            return f"需要安装 requests 和 beautifulsoup4 来处理URL: {url}"
        
        try:
            response = requests.get(url, timeout=10)
            response.encoding = response.apparent_encoding
            html_content = response.text
            return self._html_to_markdown(html_content)
        except Exception as e:
            return f"错误: 无法获取URL内容 {url}: {e}"
    
    def _html_to_markdown(self, html_content: str) -> str:
        """将HTML转换为markdown"""
        if not HAS_WEB_PARSING:
            # 简单清理HTML标签
            return re.sub('<[^<]+?>', '', html_content)
        
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # 提取文本内容
        # 移除script和style标签
        for script in soup(["script", "style"]):
            script.decompose()
        
        # 获取文本
        text = soup.get_text()
        
        # 清理多余的空白
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = '\n'.join(chunk for chunk in chunks if chunk)
        
        return text
    
    def _process_with_pandoc(self, file_path: Path) -> str:
        """使用pandoc处理文件"""
        try:
            return pypandoc.convert_file(str(file_path), 'markdown')
        except Exception as e:
            print(f"使用pandoc转换失败: {e}")
            return f"错误: 无法转换文件 {file_path}"
    
    
    def process_directory(self, dir_path: str, file_pattern: str = "**/*") -> List[Dict[str, str]]:
        """
        批量处理目录中的文件
        
        Args:
            dir_path: 目录路径
            file_pattern: 文件匹配模式
            
        Returns:
            所有文件的文本块列表
        """
        dir_path = Path(dir_path)
        all_chunks = []
        
        for file_path in dir_path.rglob(file_pattern):
            if file_path.is_file():
                try:
                    chunks = self.process_file(str(file_path))
                    all_chunks.extend(chunks)
                    print(f"已处理: {file_path} ({len(chunks)} 个块)")
                except Exception as e:
                    print(f"处理文件失败 {file_path}: {e}")
        
        return all_chunks


def _is_likely_table_chunk(text: str) -> bool:
    """判断是否为表格chunk"""
    if not text or not isinstance(text, str):
        return False
    t = text.strip()
    # 常见 Markdown 表格：含 | 与 ---
    if "|" not in t:
        return False
    if "|---" in t or "| ---" in t or "-|-" in t:
        return True
    if t.count("|") >= 5:
        return True
    return False


def _looks_like_table_caption(text: str) -> bool:
    """
    判断一段短文本是否更像“表格说明/标题/单位/年份”等 caption。
    用于把关键信息（如 Year-End 2024、单位、表名）附加到表格 chunk 上，提升可检索性。
    """
    t = (text or "").strip()
    if not t:
        return False
    # 太长的前文通常是正文解释，不适合作为 caption 拼到表格上
    if len(t) > 400:
        return False
    # 常见：以冒号结尾引出表格；或包含 table/如下/单位/日期/年度等提示
    if t.endswith(":") or t.endswith("："):
        return True
    keywords = [
        "table",
        "如下",
        "单位",
        "millions of",
        "million",
        "billion",
        "year-end",
        "as of",
        "31 december",
        "截至",
        "年度",
        "2020",
        "2021",
        "2022",
        "2023",
        "2024",
        "continued",
        "（续）",
        "(续)",
        "(continued)",
    ]
    low = t.lower()
    return any(k in low for k in keywords)


def _split_table_by_rows(table_text: str, max_chars: int = 1500) -> List[str]:
    """
    将表格按行分组，每组包含表头+若干数据行，确保每组不超过max_chars
    
    Args:
        table_text: 表格文本（Markdown格式）
        max_chars: 每组最大字符数
        
    Returns:
        分组后的表格列表，每组都是完整的表格（带表头）
    """
    lines = table_text.split("\n")
    if not lines:
        return [table_text]
    
    # 找到表头分隔行（兼容 |---|、| --- |、| :---: | 等）
    header_end_idx = -1
    for i, line in enumerate(lines):
        if "-|-" in line:
            header_end_idx = i
            break
        if line.count("|") >= 2 and re.search(r":?-{3,}:?", line):
            header_end_idx = i
            break
    
    if header_end_idx < 0:
        # 没有找到标准表头，返回原表格
        return [table_text]
    
    # 表头部分（包括标题行和分隔行）
    header_lines = lines[:header_end_idx + 1]
    header_text = "\n".join(header_lines)
    data_lines = lines[header_end_idx + 1:]
    
    if not data_lines:
        return [table_text]
    
    # 如果整个表格（表头+数据）不超过max_chars，直接返回
    if len(table_text) <= max_chars:
        return [table_text]
    
    # 按行分组，每组包含表头+若干数据行
    groups = []
    current_group = header_lines.copy()
    current_size = len(header_text)
    
    for data_line in data_lines:
        line_size = len(data_line) + 1  # +1 for newline
        
        if current_size + line_size > max_chars and len(current_group) > len(header_lines):
            # 当前组已满，保存并开始新组
            groups.append("\n".join(current_group))
            current_group = header_lines.copy()  # 新组也包含表头
            current_size = len(header_text)
        
        current_group.append(data_line)
        current_size += line_size
    
    # 添加最后一组
    if current_group:
        groups.append("\n".join(current_group))
    
    return groups if groups else [table_text]


class SemanticChunker:
    """
    语义感知分块：按句子和小节组织，保持块的语义完整性
    对表格做特殊处理：按行分组，每组带表头
    """

    SENTENCE_SPLIT_REGEX = re.compile(r"(?<=[。！？!?;；])\s+")

    def __init__(
        self,
        target_tokens: int = 450,
        overlap_tokens: int = 120,
        min_sentences: int = 2,
        max_sentences: int = 12,
    ):
        self.target_chars = target_tokens * 4
        self.overlap_chars = overlap_tokens * 4
        self.min_sentences = min_sentences
        self.max_sentences = max_sentences

    def chunk(self, text: str, source_name: str, file_path: str) -> List[Dict[str, str]]:
        paragraphs = self._split_paragraphs(text)
        chunks: List[Dict[str, str]] = []
        buffer: List[str] = []
        buffer_char_len = 0
        current_section = None
        chunk_id = 0

        for para in paragraphs:
            if self._is_heading(para):
                if buffer:
                    chunks.append(
                        self._build_chunk(
                            buffer, buffer_char_len, source_name, file_path, current_section, chunk_id
                        )
                    )
                    chunk_id += 1
                    buffer, buffer_char_len = self._apply_overlap(buffer)
                current_section = para.strip("# ").strip()
                continue

            # 检测表格段落：如果是表格，做特殊处理
            if _is_likely_table_chunk(para):
                # 对表格：尽量避免“长正文 + 表格”混合，但保留“短caption”（年份/单位/表题）以提升检索
                caption = None
                if buffer:
                    candidate = " ".join(buffer).strip()
                    if _looks_like_table_caption(candidate):
                        caption = candidate
                        buffer, buffer_char_len = [], 0
                    else:
                        chunks.append(
                            self._build_chunk(
                                buffer, buffer_char_len, source_name, file_path, current_section, chunk_id
                            )
                        )
                        chunk_id += 1
                        buffer, buffer_char_len = [], 0
                
                # 对表格按行分组，每组带表头
                table_groups = _split_table_by_rows(para, max_chars=self.target_chars)
                for table_group in table_groups:
                    prefix_parts = []
                    # 给表格块补充必要上下文：source/section/caption（都很短）
                    if source_name:
                        prefix_parts.append(f"Source: {source_name}")
                    if current_section:
                        prefix_parts.append(f"Section: {current_section}")
                    if caption:
                        prefix_parts.append(caption)
                    prefix = "\n".join(prefix_parts).strip()
                    full_table = f"{prefix}\n{table_group}" if prefix else table_group
                    chunks.append(
                        self._build_chunk(
                            [full_table], len(full_table), source_name, file_path, current_section, chunk_id
                        )
                    )
                    chunk_id += 1
                continue

            sentences = self._split_sentences(para)
            for sentence in sentences:
                if not sentence.strip():
                    continue
                buffer.append(sentence.strip())
                buffer_char_len += len(sentence)

                if self._should_emit_chunk(buffer, buffer_char_len):
                    chunks.append(
                        self._build_chunk(
                            buffer, buffer_char_len, source_name, file_path, current_section, chunk_id
                        )
                    )
                    chunk_id += 1
                    buffer, buffer_char_len = self._apply_overlap(buffer)

        if buffer:
            chunks.append(
                self._build_chunk(buffer, buffer_char_len, source_name, file_path, current_section, chunk_id)
            )

        return chunks

    def _split_paragraphs(self, text: str) -> List[str]:
        raw_blocks = re.split(r"\n{2,}", text)
        return [block.strip() for block in raw_blocks if block.strip()]

    def _split_sentences(self, paragraph: str) -> List[str]:
        sentences = self.SENTENCE_SPLIT_REGEX.split(paragraph.replace("\r", " ").strip())
        if len(sentences) == 1:
            # 尝试按句号拆分英文
            sentences = re.split(r"(?<=[.?!])\s+", paragraph)
        return sentences

    @staticmethod
    def _is_heading(paragraph: str) -> bool:
        cleaned = paragraph.strip()
        if cleaned.startswith("#"):
            return True
        if len(cleaned) < 80 and cleaned.isupper():
            return True
        if re.match(r"^\d+(\.\d+)*\s+", cleaned):
            return True
        return False

    def _should_emit_chunk(self, buffer: List[str], char_len: int) -> bool:
        if len(buffer) >= self.max_sentences:
            return True
        if char_len >= self.target_chars and len(buffer) >= self.min_sentences:
            return True
        return False

    def _apply_overlap(self, buffer: List[str]) -> tuple[list[str], int]:
        if not buffer:
            return [], 0
        running = ""
        overlap_buffer: List[str] = []
        for sentence in reversed(buffer):
            if len(running) >= self.overlap_chars:
                break
            overlap_buffer.insert(0, sentence)
            running = sentence + running
        new_buffer = overlap_buffer.copy()
        new_length = sum(len(s) for s in new_buffer)
        return new_buffer, new_length

    def _build_chunk(
        self,
        sentences: List[str],
        char_len: int,
        source_name: str,
        file_path: str,
        section: str,
        chunk_id: int,
    ) -> Dict[str, str]:
        # 表格 chunk：保留换行；非表格：用空格连接
        if len(sentences) == 1 and _is_likely_table_chunk(sentences[0]):
            chunk_text = sentences[0].strip()
        else:
            chunk_text = " ".join(sentences).strip()
        
        metadata = {
            "source": source_name,
            "file_path": file_path,
            "chunk_size": char_len,
            "section": section or "未命名章节",
            "chunk_id": chunk_id,
        }
        return {
            "text": chunk_text,
            "source": source_name,
            "file_path": file_path,
            "metadata": metadata,
        }


class SimpleChunker:
    """保留原有的按字符定长分块逻辑"""

    def __init__(self, chunk_size: int = 2000, chunk_overlap: int = 400):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, text: str, source_name: str, file_path: str) -> List[Dict[str, str]]:
        paragraphs = text.split("\n\n")
        chunks = []
        current_chunk = ""
        current_size = 0
        chunk_id = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_size = len(para)

            if current_size + para_size > self.chunk_size and current_chunk:
                chunks.append(
                    self._build_chunk(current_chunk, current_size, source_name, file_path, chunk_id)
                )
                chunk_id += 1
                if self.chunk_overlap > 0 and len(current_chunk) > self.chunk_overlap:
                    current_chunk = current_chunk[-self.chunk_overlap :] + "\n\n" + para
                else:
                    current_chunk = para
                current_size = len(current_chunk)
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
                current_size = len(current_chunk)

        if current_chunk:
            chunks.append(
                self._build_chunk(current_chunk, current_size, source_name, file_path, chunk_id)
            )

        return chunks

    @staticmethod
    def _build_chunk(text: str, size: int, source: str, file_path: str, chunk_id: int) -> Dict[str, str]:
        return {
            "text": text,
            "source": source,
            "file_path": file_path,
            "metadata": {
                "source": source,
                "file_path": file_path,
                "chunk_size": size,
                "chunk_id": chunk_id,
            },
        }


if __name__ == "__main__":
    # 测试代码
    processor = DocumentProcessor()
    
    # 测试文本文件
    print("测试文本文件处理...")
    if os.path.exists("data/sample_documents.txt"):
        chunks = processor.process_file("data/sample_documents.txt")
        print(f"生成 {len(chunks)} 个文本块")
        print(f"第一个块预览: {chunks[0]['text'][:100]}...")
    
    # 如果需要测试PDF
    # chunks = processor.process_file("example.pdf")
    # print(f"生成 {len(chunks)} 个文本块")
    
    # 如果需要测试Web URL
    # chunks = processor.process_file("https://example.com")
    # print(f"生成 {len(chunks)} 个文本块")
