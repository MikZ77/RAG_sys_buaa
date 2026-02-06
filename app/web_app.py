"""
Streamlit 可视化界面：可视化RAG系统管线，便于交互式调试
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st

import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from core import config
from core.vectordb import VectorDB
from main import RAGSystem


@st.cache_resource(show_spinner=True)
def load_rag_system() -> RAGSystem:
    return RAGSystem()


def load_ground_truth() -> pd.DataFrame | None:
    path = Path(config.GROUND_TRUTH_OUTPUT)
    if not path.exists():
        return None
    try:
        return pd.read_excel(path)
    except Exception as exc:
        st.warning(f"无法读取ground_truth.xlsx: {exc}")
        return None


def get_source_choices() -> List[str]:
    """
    列出可选的“限定来源”，包括：
    - 已索引到向量库中的 source 字段
    - markdown 输入目录（MARKDOWN_INPUT_DIR）下的 markdown 文件名（stem）
    - pic5 目录下的 PDF 文件名（stem），方便用户按原始PDF选择
    """
    sources: set[str] = set()

    # 1) 从向量库中读取已存在的 source
    try:
        vectordb = VectorDB()
        for s in vectordb.list_sources():
            if s:
                sources.add(s)
    except Exception:
        # 向量库不存在或读取失败时，忽略即可
        pass

    # 2) 补充 markdown 输入目录下的文件名（支持嵌套目录结构，可由 MARKDOWN_INPUT_DIR 配置）
    markdown_dir = Path(config.MARKDOWN_INPUT_DIR)
    if markdown_dir.exists():
        # 递归查找所有 .md 文件（支持 markdown_n/文件名/auto/文件名.md 结构）
        for p in markdown_dir.rglob("*.md"):
            if p.stem:
                sources.add(p.stem)

    # 3) 补充 pic5 目录下的 PDF 文件名
    pic5_dir = Path(project_root) / "pic5"
    if pic5_dir.exists():
        for p in pic5_dir.glob("*.pdf"):
            if p.stem:
                sources.add(p.stem)

    return sorted(sources)


def get_model_info():
    """
    获取当前使用的模型信息
    """
    # Embedding模型
    if config.EMBEDDING_BACKEND.lower() == "custom":
        embedding_model = config.CUSTOM_EMBEDDING_MODEL
    else:
        embedding_model = config.EMBEDDING_MODEL
    
    # Reranking模型
    rerank_backend = config.RERANK_BACKEND.lower()
    if rerank_backend == "qwen":
        rerank_model = config.QWEN_RERANK_MODEL
    elif rerank_backend == "zhipu":
        rerank_model = config.ZHIPU_RERANK_MODEL
    elif rerank_backend == "simple":
        rerank_model = "不使用（SimpleReranker）"
    else:  # huggingface
        rerank_model = config.RERANK_MODEL
    
    # Rewrite模型
    if config.LLM_PROVIDER.lower() == "custom":
        rewrite_model = config.CUSTOM_REWRITE_MODEL or config.REWRITE_LLM
    else:
        rewrite_model = config.REWRITE_LLM
    
    return {
        "embedding": embedding_model,
        "reranking": rerank_model,
        "rewrite": rewrite_model,
    }


def render_sidebar(ground_truth: pd.DataFrame | None):
    st.sidebar.title("🗂 年报数据")
    st.sidebar.write(f"Markdown 路径: `{config.MARKDOWN_INPUT_DIR}`")
    st.sidebar.write(f"向量数据库: `{config.VECTOR_DB_PATH}`")
    st.sidebar.divider()
    
    # 显示模型信息
    st.sidebar.subheader("🤖 当前使用的模型")
    model_info = get_model_info()
    st.sidebar.markdown(f"**Embedding:** `{model_info['embedding']}`")
    st.sidebar.markdown(f"**Reranking:** `{model_info['reranking']}`")
    st.sidebar.markdown(f"**Rewrite:** `{model_info['rewrite']}`")
    st.sidebar.divider()

    if ground_truth is not None:
        st.sidebar.metric("可用Ground Truth", len(ground_truth))
        selected_file = st.sidebar.selectbox(
            "查看样例年报", sorted(ground_truth["文件名"].unique())
        )
        if selected_file:
            rows = ground_truth[ground_truth["文件名"] == selected_file]
            st.sidebar.write("示例问题:")
            for idx in range(1, 4):
                q_col = f"问题{idx}"
                a_col = f"回答{idx}"
                if q_col in rows and a_col in rows:
                    st.sidebar.markdown(f"**Q{idx}:** {rows.iloc[0][q_col]}")
                    st.sidebar.caption(rows.iloc[0][a_col])

    st.sidebar.divider()
    st.sidebar.caption("配置可通过 `.env` 或环境变量覆盖。")


def render_iterations(iterations):
    st.subheader("检索迭代")
    for idx, iteration in enumerate(iterations, 1):
        with st.expander(f"第 {idx} 轮 - 查询: {iteration['query']}"):
            docs = iteration["documents"]
            if not docs:
                st.info("本轮未检索到文档")
                continue
            for doc_idx, (doc, score, meta) in enumerate(docs, 1):
                source = meta.get("source", "未知来源") if isinstance(meta, dict) else ""
                section = meta.get("section", "") if isinstance(meta, dict) else ""
                st.markdown(
                    f"**{doc_idx}. {source} · {section}** — score={score:.3f}"
                )
                st.write(doc[:600] + ("..." if len(doc) > 600 else ""))
                st.caption(str(meta))


def main():
    st.set_page_config(
        page_title="RAG 年报问答系统",
        layout="wide",
    )
    st.title("📊 年报RAG问答系统")
    st.caption("支持语义分块、Chroma向量库、迭代式Generative RAG")

    ground_truth = load_ground_truth()
    render_sidebar(ground_truth)

    source_options = get_source_choices()

    with st.form("qa_form", clear_on_submit=False):
        query = st.text_area("请输入问题", height=120, placeholder="例如：公司在可持续发展上的核心指标？")
        cols = st.columns(3)
        top_k = cols[0].slider("Top K 文档", min_value=3, max_value=12, value=config.TOP_K)
        source_filter = cols[1].selectbox(
            "限定年报 / 文件 (可选)",
            options=["不限定"] + source_options,
            index=0,
        )
        
        # 添加查询重写和重排序的开关
        st.divider()
        st.markdown("**高级选项**")
        advanced_cols = st.columns(2)
        use_rewrite = advanced_cols[0].checkbox(
            "启用查询重写",
            value=config.ENABLE_GENERATIVE_RAG and bool(
                config.OPENAI_API_KEY or config.ANTHROPIC_API_KEY or config.CUSTOM_LLM_API_KEY
            ),
            help="使用LLM重写查询以优化检索效果。如果遇到搜索不稳定，可以尝试关闭此选项。"
        )
        use_rerank = advanced_cols[1].checkbox(
            "启用重排序",
            value=True,
            help="使用重排序模型对检索结果进行重新排序，提高相关性。"
        )
        
        submitted = st.form_submit_button("开始检索", type="primary")

    if submitted:
        if not query.strip():
            st.warning("请输入问题后再查询。")
            return
        rag = load_rag_system()
        with st.spinner("正在检索并生成答案..."):
            result = rag.answer(
                query=query.strip(),
                top_k=top_k,
                source_filter=None if source_filter == "不限定" else source_filter,
                use_rewrite=use_rewrite,
                use_rerank=use_rerank,
            )

        st.success("查询完成！")
        
        # 显示使用的配置
        with st.expander("🔧 本次查询配置", expanded=False):
            col1, col2 = st.columns(2)
            col1.metric("查询重写", "启用" if use_rewrite else "禁用")
            col2.metric("重排序", "启用" if use_rerank else "禁用")
            st.caption(f"Top K: {top_k} | 来源筛选: {source_filter if source_filter != '不限定' else '无'}")
        
        st.subheader("答案")
        st.write(result["answer"])
        if result.get("answer_confidence") is not None:
            st.caption(f"LLM信心: {result['answer_confidence']:.2f}")

        followup_queries = result.get("followup_queries", [])
        if followup_queries and len(followup_queries) > 1:
            st.markdown("**使用的查询链条：**")
            st.write(" ➡️ ".join(followup_queries))

        st.subheader("Top 文档")
        for idx, (doc, score, source) in enumerate(
            zip(result["documents"], result["scores"], result["sources"]), 1
        ):
            with st.expander(f"{idx}. {source or '未知来源'} — score={score:.3f}"):
                st.write(doc)

        if result.get("iterations"):
            render_iterations(result["iterations"])


if __name__ == "__main__":
    main()


