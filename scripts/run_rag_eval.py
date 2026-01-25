#!/usr/bin/env python3
"""
RAG 评估运行脚本

从 ground_truth.xlsx 加载 (问题, 标准答案, 文件名)，对每条调用 RAG.answer 得到
预测答案与检索来源，再按 utils.evaluate_rag 计算检索与生成指标，并输出报告。
"""
import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from core import config
from app.main import RAGSystem
from utils.evaluate_rag import (
    EvalReport,
    EvalSample,
    load_ground_truth_excel,
    run_evaluation,
)


def main():
    parser = argparse.ArgumentParser(description="RAG 系统评估：从 Ground Truth 计算检索与生成指标")
    parser.add_argument(
        "--gt",
        type=str,
        default=config.GROUND_TRUTH_OUTPUT,
        help="Ground Truth Excel 路径（默认: GROUND_TRUTH_OUTPUT）",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=config.TOP_K,
        help="检索 Top-K，用于 Recall/Precision 等（默认: 5）",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="最多评估样本数，0 表示全部",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="将报告 JSON 写出到该路径（可选）",
    )
    parser.add_argument(
        "--output_excel",
        type=str,
        default="",
        help="将样本级明细写出到该 Excel（可选）",
    )
    parser.add_argument(
        "--no_llm",
        action="store_true",
        help="若置位，仅做检索评估（不调用 answer，pred_answer 为空，生成指标为 0）",
    )
    args = parser.parse_args()

    gt_path = Path(args.gt)
    if not gt_path.exists():
        print(f"❌ Ground Truth 文件不存在: {gt_path}")
        print("   请先运行: python scripts/generate_ground_truth.py")
        sys.exit(1)

    qa_list = load_ground_truth_excel(str(gt_path))
    if not qa_list:
        print("❌ 未能从 Ground Truth 中解析出任何 (问题, 答案, 文件名)")
        sys.exit(1)

    if args.max_samples > 0:
        qa_list = qa_list[: args.max_samples]
    print(f"加载 {len(qa_list)} 条评估样本，Top-K={args.top_k}")

    print("正在初始化 RAG 系统...")
    rag = RAGSystem()

    samples: list = []
    for i, (question, reference, expected_source) in enumerate(qa_list, 1):
        pred_answer = ""
        pred_sources: list = []

        if args.no_llm:
            try:
                ret = rag.search(question, top_k=args.top_k, use_rewrite=False)
                pred_sources = [m.get("source", "") for _, _, m in (ret or [])]
            except Exception as e:
                print(f"  [{i}/{len(qa_list)}] 检索失败: {question[:40]}... -> {e}")
        else:
            try:
                res = rag.answer(question, top_k=args.top_k, source_filter=None)
                pred_answer = (res.get("answer") or "").strip()
                pred_sources = list(res.get("sources") or [])
            except Exception as e:
                print(f"  [{i}/{len(qa_list)}] 问答失败: {question[:40]}... -> {e}")

        samples.append(
            EvalSample(
                question=question,
                reference=reference,
                expected_source=expected_source,
                pred_answer=pred_answer,
                pred_sources=pred_sources,
            )
        )
        if i % 10 == 0 or i == len(qa_list):
            print(f"  已处理 {i}/{len(qa_list)}")

    report = run_evaluation(samples, k=args.top_k)
    print(report.summary())

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"已写入 JSON: {out_path}")

    if args.output_excel:
        import pandas as pd

        out_path = Path(args.output_excel)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for s in report.samples:
            rows.append({
                "question": s.question,
                "reference": s.reference,
                "expected_source": s.expected_source,
                "pred_answer": s.pred_answer,
                "pred_sources": " | ".join(s.pred_sources[:10]),
            })
        pd.DataFrame(rows).to_excel(out_path, index=False, engine="openpyxl")
        print(f"已写入 Excel 明细: {out_path}")


if __name__ == "__main__":
    main()
