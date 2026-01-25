"""
RAG 系统评估模块：检索与生成双阶段指标

支持从 ground_truth.xlsx（文件名、问题1-3、回答1-3）加载标注，
计算检索指标（Recall@K、Precision@K、MRR、Hit Rate）和
生成指标（EM、BLEU、ROUGE、Token F1 等）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

# 可选：BLEU
try:
    import nltk
    from nltk.translate.bleu_score import sentence_bleu
    _HAS_NLTK = True
except ImportError:
    _HAS_NLTK = False

# 可选：ROUGE
try:
    from rouge_score import rouge_scorer
    _HAS_ROUGE = True
except ImportError:
    _HAS_ROUGE = False


def _normalize(s: str) -> str:
    """ strip、合并空白、可选的 lower（中文不 lower） """
    s = re.sub(r"\s+", " ", (s or "").strip())
    return s


def _tokenize_for_overlap(s: str) -> List[str]:
    """ 用于重叠度计算的简单切分：按字符（对中文更公平） """
    s = _normalize(s)
    if not s:
        return []
    # 中英混合：英文按词、中文按字（这里统一按字符）
    return list(s)


def _token_f1(pred: str, ref: str) -> Tuple[float, float, float]:
    """
    基于字符/词重叠的 F1（Precision, Recall, F1）
    precision = |pred ∩ ref| / |pred|, recall = |pred ∩ ref| / |ref|
    """
    p_tok = set(_tokenize_for_overlap(pred))
    r_tok = set(_tokenize_for_overlap(ref))
    if not r_tok:
        return (1.0, 1.0, 1.0) if not p_tok else (0.0, 0.0, 0.0)
    if not p_tok:
        return (0.0, 0.0, 0.0)
    common = len(p_tok & r_tok)
    prec = common / len(p_tok)
    rec = common / len(r_tok)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return (prec, rec, f1)


def _source_matches(s: str, expected: str) -> bool:
    """ 判断 retrieved source 是否属于 expected 文件名（stem） """
    if not expected:
        return True
    s = (s or "").strip()
    # 兼容 source 为路径或 stem
    return expected in s or s == expected or s.endswith("/" + expected) or s.endswith("\\" + expected)


# ---------------------------------------------------------------------------
# 检索指标
# ---------------------------------------------------------------------------

def recall_at_k(sources: List[str], expected_source: str, k: int) -> float:
    """ 在 top‑k 的 source 中是否至少有一个匹配 expected_source → 0 或 1 """
    top = sources[:k] if sources else []
    return 1.0 if any(_source_matches(str(s), expected_source) for s in top) else 0.0


def precision_at_k(sources: List[str], expected_source: str, k: int) -> float:
    """ top‑k 中 source 匹配 expected_source 的比例；若 k=0 返回 0 """
    top = sources[:k] if sources else []
    if not top:
        return 0.0
    matches = sum(1 for s in top if _source_matches(str(s), expected_source))
    return matches / len(top)


def mrr_one(sources: List[str], expected_source: str) -> float:
    """ 第一个匹配的排名倒数；未命中返回 0 """
    for i, s in enumerate(sources or [], 1):
        if _source_matches(str(s), expected_source):
            return 1.0 / i
    return 0.0


def hit_rate(sources: List[str], expected_source: str, k: int) -> float:
    """ 与 Recall@K 相同，这里 K 由调用方定 """
    return recall_at_k(sources, expected_source, k)


# ---------------------------------------------------------------------------
# 生成指标（有标准答案时）
# ---------------------------------------------------------------------------

def exact_match(pred: str, ref: str) -> float:
    """ 归一化后是否完全一致 """
    return 1.0 if _normalize(pred) == _normalize(ref) else 0.0


def contains_ref(pred: str, ref: str) -> float:
    """ 标准答案是否作为子串出现在模型答案中 """
    return 1.0 if (ref and _normalize(ref) in _normalize(pred)) else 0.0


def bleu_score(pred: str, ref: str) -> Optional[float]:
    """ 字符级 BLEU（对中文更友好）；无 nltk 返回 None """
    if not _HAS_NLTK:
        return None
    ref_tok = _tokenize_for_overlap(ref)
    pred_tok = _tokenize_for_overlap(pred)
    if not ref_tok:
        return 1.0 if not pred_tok else 0.0
    try:
        return sentence_bleu([ref_tok], pred_tok, weights=(0.25, 0.25, 0.25, 0.25))
    except Exception:
        return 0.0


def rouge_scores(pred: str, ref: str) -> Optional[dict]:
    """ ROUGE-1/2/L 的 F1；无 rouge_score 返回 None """
    if not _HAS_ROUGE:
        return None
    try:
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
        d = scorer.score(ref, pred)
        return {k: v.fmeasure for k, v in d.items()}
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 批量评估与报告
# ---------------------------------------------------------------------------

@dataclass
class EvalSample:
    """ 单条评估样本 """
    question: str
    reference: str
    expected_source: str  # 认为「相关」的文档来源，如文件名 stem
    pred_answer: str = ""
    pred_sources: List[str] = field(default_factory=list)


@dataclass
class EvalReport:
    """ 评估报告 """
    n: int = 0
    # 检索
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    precision_at_5: float = 0.0
    mrr: float = 0.0
    hit_rate_5: float = 0.0
    # 生成
    em: float = 0.0
    contains: float = 0.0
    token_f1: float = 0.0
    bleu: Optional[float] = None
    rouge1: Optional[float] = None
    rouge2: Optional[float] = None
    rougeL: Optional[float] = None
    # 原始样本级结果（可选，用于细查）
    samples: List[EvalSample] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "n": self.n,
            "retrieval": {
                "recall@1": self.recall_at_1,
                "recall@3": self.recall_at_3,
                "recall@5": self.recall_at_5,
                "precision@5": self.precision_at_5,
                "mrr": self.mrr,
                "hit_rate@5": self.hit_rate_5,
            },
            "generation": {
                "em": self.em,
                "contains": self.contains,
                "token_f1": self.token_f1,
                "bleu": self.bleu,
                "rouge1": self.rouge1,
                "rouge2": self.rouge2,
                "rougeL": self.rougeL,
            },
        }
        return d

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "RAG 评估报告",
            "=" * 50,
            f"样本数: {self.n}",
            "",
            "【检索阶段】",
            f"  Recall@1:   {self.recall_at_1:.4f}",
            f"  Recall@3:   {self.recall_at_3:.4f}",
            f"  Recall@5:   {self.recall_at_5:.4f}",
            f"  Precision@5:{self.precision_at_5:.4f}",
            f"  MRR:        {self.mrr:.4f}",
            f"  HitRate@5:  {self.hit_rate_5:.4f}",
            "",
            "【生成阶段】",
            f"  EM:         {self.em:.4f}",
            f"  Contains:   {self.contains:.4f}",
            f"  Token F1:   {self.token_f1:.4f}",
        ]
        if self.bleu is not None:
            lines.append(f"  BLEU:       {self.bleu:.4f}")
        if self.rouge1 is not None:
            lines.append(f"  ROUGE-1:    {self.rouge1:.4f}")
        if self.rouge2 is not None:
            lines.append(f"  ROUGE-2:    {self.rouge2:.4f}")
        if self.rougeL is not None:
            lines.append(f"  ROUGE-L:    {self.rougeL:.4f}")
        lines.append("=" * 50)
        return "\n".join(lines)


def compute_report(samples: List[EvalSample], k: int = 5) -> EvalReport:
    """
    根据 EvalSample 列表计算汇总指标。
    k: 用于 Recall@k / Precision@k / HitRate 的 K，默认 5。
    """
    r = EvalReport(n=len(samples))
    if not samples:
        return r

    n = len(samples)
    r.recall_at_1 = sum(recall_at_k(s.pred_sources, s.expected_source, 1) for s in samples) / n
    r.recall_at_3 = sum(recall_at_k(s.pred_sources, s.expected_source, 3) for s in samples) / n
    r.recall_at_5 = sum(recall_at_k(s.pred_sources, s.expected_source, k) for s in samples) / n
    r.precision_at_5 = sum(precision_at_k(s.pred_sources, s.expected_source, k) for s in samples) / n
    r.mrr = sum(mrr_one(s.pred_sources, s.expected_source) for s in samples) / n
    r.hit_rate_5 = sum(hit_rate(s.pred_sources, s.expected_source, k) for s in samples) / n

    r.em = sum(exact_match(s.pred_answer, s.reference) for s in samples) / n
    r.contains = sum(contains_ref(s.pred_answer, s.reference) for s in samples) / n
    f1s = [_token_f1(s.pred_answer, s.reference)[2] for s in samples]
    r.token_f1 = sum(f1s) / n

    bleus = [bleu_score(s.pred_answer, s.reference) for s in samples]
    if any(b is not None for b in bleus):
        r.bleu = sum(b or 0.0 for b in bleus) / n

    rouges = [rouge_scores(s.pred_answer, s.reference) for s in samples]
    if any(ro is not None for ro in rouges):
        r.rouge1 = sum((ro or {}).get("rouge1", 0.0) for ro in rouges) / n
        r.rouge2 = sum((ro or {}).get("rouge2", 0.0) for ro in rouges) / n
        r.rougeL = sum((ro or {}).get("rougeL", 0.0) for ro in rouges) / n

    r.samples = samples
    return r


def load_ground_truth_excel(path: str) -> List[Tuple[str, str, str]]:
    """
    从 generate_ground_truth 产出的 Excel 加载 (问题, 标准答案, 文件名)。
    列：文件名, 问题1, 回答1, 问题2, 回答2, 问题3, 回答3。
    """
    import pandas as pd

    p = Path(path)
    if not p.exists():
        return []

    df = pd.read_excel(p, engine="openpyxl")
    out: List[Tuple[str, str, str]] = []
    for _, row in df.iterrows():
        fname = str((row.get("文件名") or "")).strip()
        if not fname:
            continue
        for i in (1, 2, 3):
            q = row.get(f"问题{i}")
            a = row.get(f"回答{i}")
            if pd.isna(q) or pd.isna(a):
                continue
            q, a = str(q).strip(), str(a).strip()
            if q and a:
                out.append((q, a, fname))
    return out


def run_evaluation(
    samples: List[EvalSample],
    k: int = 5,
) -> EvalReport:
    """ 对外入口：根据 EvalSample 直接算报告 """
    return compute_report(samples, k=k)
