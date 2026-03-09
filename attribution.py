"""
attribution.py — Module 3: 复合标签生成 + 序列归约
=====================================================

职责
----
将 Module 1+2 的输出（action_label × validity）转换为聚类可用的序列表示：

  make_composite_label()  →  "VALID-EDIT"、"INVALID-INSPECT" 等
  reduce_sequence()       →  去除相邻重复，保留状态转换点
  sequence_to_pattern()   →  归约序列拼接为可读字符串

设计说明
--------
error_type（错误类型）不在此处定义。

原因：错误归因是对失败模式的语义解释，这件事应该发生在
聚类之后——拿每个 cluster 的代表性轨迹让 LLM 归纳，
而不是在单个步骤上用固定映射表预判。

步骤级别只需要两个维度：
  - action_label：这一步在做什么（行为维度）
  - validity：这一步做成了吗（结果维度）

两者合并为 composite_label，已经足够作为聚类的输入特征。
"""

from __future__ import annotations
from collections import Counter


def make_composite_label(validity: str, action_label: str) -> str:
    """
    生成复合标签：{validity}-{action_label}
    例：make_composite_label("INVALID", "EDIT") → "INVALID-EDIT"
    """
    return f"{validity}-{action_label}"


def reduce_sequence(labels: list[str]) -> list[str]:
    """
    去除相邻重复项，保留状态转换点。

    目的：压缩冗余（agent 连续做同一类操作），
    让聚类关注轨迹的结构转变而非步骤数量。

    示例：
      输入：[VALID-INSPECT, VALID-INSPECT, INVALID-EDIT, INVALID-EDIT, VALID-SUBMIT]
      输出：[VALID-INSPECT, INVALID-EDIT, VALID-SUBMIT]
    """
    if not labels:
        return []
    reduced = [labels[0]]
    for lbl in labels[1:]:
        if lbl != reduced[-1]:
            reduced.append(lbl)
    return reduced


def sequence_to_pattern(reduced_seq: list[str]) -> str:
    """将归约序列拼接为可读的失败模式字符串。"""
    return " → ".join(reduced_seq)


def sequence_summary(steps: list) -> dict:
    """
    从步骤列表提取基本统计。
    steps 元素需有 validity、action_label、composite_label 属性。
    """
    return {
        "total":          len(steps),
        "invalid_count":  sum(1 for s in steps if s.validity == "INVALID"),
        "validity_dist":  dict(Counter(s.validity        for s in steps)),
        "action_dist":    dict(Counter(s.action_label    for s in steps)),
        "composite_dist": dict(Counter(s.composite_label for s in steps)),
    }
