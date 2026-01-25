"""
查询扩展：根据实体别名在检索前扩展查询，使「QatarEnergy」与「QP」等可互相命中
"""
from __future__ import annotations

import re
from typing import Dict, List

from . import config


def expand_query_with_synonyms(query: str, aliases: Dict[str, List[str]] = None) -> str:
    """
    若查询中包含别名表中的实体，则将对应别名追加到查询后，便于向量检索命中
    例如：QatarEnergy 2020 -> QatarEnergy 2020 QP Qatar Petroleum

    Args:
        query: 原始查询
        aliases: 实体别名映射，默认使用 config.ENTITY_ALIASES

    Returns:
        扩展后的查询字符串
    """
    aliases = aliases or getattr(config, "ENTITY_ALIASES", {}) or {}
    if not aliases or not (query or "").strip():
        return query

    q = (query or "").strip()
    expansion: List[str] = []
    seen = set(re.sub(r"\s+", " ", q).lower().split())

    skip_keys = getattr(config, "QUERY_EXPAND_SKIP_KEYS", None) or frozenset()
    for key, vals in aliases.items():
        if not key or not vals or key in skip_keys:
            continue
        # 词边界匹配，忽略大小写
        if re.search(r"\b" + re.escape(key) + r"\b", q, re.IGNORECASE):
            for v in vals:
                v = (v or "").strip()
                if v and v.lower() not in seen:
                    expansion.append(v)
                    seen.add(v.lower())

    if not expansion:
        return query
    return q + " " + " ".join(expansion)
