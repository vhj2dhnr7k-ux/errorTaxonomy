"""
judge.py — Module 1: 行为分类 + Module 2: 有效性判断（独立调用）
=================================================================

设计决策
--------
Module 1 和 Module 2 各自独立调用一次 LLM，职责严格分离：

  classify_action()  — Module 1
    输入：当前步骤文本
    任务：按决策树对步骤行为分类，输出 action_label
    上下文：不需要历史步骤，仅看当前步骤本身
    原因：分类依据是步骤的主要意图和可观测信号，
          与历史无关；保持 prompt 简洁，减少干扰

  judge_validity()   — Module 2
    输入：action_label（来自 M1）+ 当前步骤 + 历史上下文
    任务：判断步骤操作在执行层面是否成功，输出 VALID/INVALID
    上下文：动态保留最近 ceil(total_steps × 0.5) 步
    原因：有效性判断需要对照 observation 和历史状态，
          上下文至关重要

两次调用的优势
--------------
  - 每个 prompt 专注单一任务，LLM 注意力不被分散
  - 可分别评估 M1/M2 的准确率，便于独立调优
  - M1 失败时可单独重试，不影响 M2
  - M1 的分类结果可单独记录，用于 taxonomy 质量分析

客户端配置
----------
  OPENAI_API_KEY   — API 密钥（必填）
  OPENAI_BASE_URL  — 自定义 base URL（可选）
  JUDGE_MODEL      — 模型名称（默认 gpt-4o，M1/M2 共用）
"""

from __future__ import annotations
import json
import math
import os
import re
import time
from dataclasses import dataclass, asdict

from openai import OpenAI
from taxonomy import ACTION_REGISTRY

_DEFAULT_MODEL = "gpt-4o"


# ═══════════════════════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ClassifyResult:
    """Module 1 输出"""
    action_label: str    # 行为标签，大写，如 EDIT
    raw_response: str    # 原始输出（调试用）

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class JudgeResult:
    """Module 2 输出（透传 action_label 供 pipeline 统一取值）"""
    action_label: str    # 透传自 M1
    validity: str        # "VALID" | "INVALID"
    raw_response: str    # 原始输出（调试用）

    @property
    def is_valid(self) -> bool:
        return self.validity == "VALID"

    def to_dict(self) -> dict:
        return asdict(self)


def _fallback_classify() -> ClassifyResult:
    return ClassifyResult(action_label="UNKNOWN", raw_response="")

def _fallback_judge(action_label: str = "UNKNOWN") -> JudgeResult:
    return JudgeResult(action_label=action_label, validity="VALID", raw_response="")


# ═══════════════════════════════════════════════════════════════════════════════
# 客户端工厂
# ═══════════════════════════════════════════════════════════════════════════════

def make_client(
    api_key: str | None = None,
    base_url: str | None = None,
) -> OpenAI:
    """
    创建 OpenAI 兼容客户端。
    参数优先级：显式传参 > 环境变量 > 默认值。
    """
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
    resolved_url = base_url or os.environ.get("OPENAI_BASE_URL") or None
    if not resolved_key:
        raise ValueError(
            "未提供 API Key。请传入 api_key 参数或设置环境变量 OPENAI_API_KEY。"
        )
    kwargs: dict = {"api_key": resolved_key}
    if resolved_url:
        kwargs["base_url"] = resolved_url
    return OpenAI(**kwargs)


# ═══════════════════════════════════════════════════════════════════════════════
# 共享工具
# ═══════════════════════════════════════════════════════════════════════════════

def _window_size(total_steps: int) -> int:
    return max(1, math.ceil(total_steps * 0.5))


def build_context(
    all_pairs: list[tuple[str, str]],
    current_step_idx: int,
) -> str:
    """截取当前步骤之前最近 ceil(total × 0.5) 步的完整内容。"""
    total   = len(all_pairs)
    history = all_pairs[:current_step_idx - 1]
    window  = _window_size(total)
    recent  = history[-window:]

    if not recent:
        return "（无历史步骤）"

    lines = []
    if len(history) > window:
        dropped = len(history) - window
        lines.append(f"（早期 {dropped} 步已截断，保留最近 {window} 步）\n")

    start = len(history) - len(recent)
    for i, (a_text, obs_text) in enumerate(recent):
        step_num = start + i + 1
        lines.append(f"=== Step {step_num} ===")
        lines.append(a_text.strip())
        lines.append("--- observation ---")
        lines.append(obs_text.strip() if obs_text.strip() else "(no observation)")
        lines.append("")
    return "\n".join(lines)


def _resolve_model(model: str | None) -> str:
    return model or os.environ.get("JUDGE_MODEL", _DEFAULT_MODEL)


def _parse_json_safe(raw: str) -> dict | None:
    clean = re.sub(r"```(?:json)?\s*|```", "", raw).strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return None


def _call_with_retry(
    client: OpenAI,
    prompt: str,
    model: str,
    max_tokens: int,
    max_retries: int,
) -> tuple[str, dict] | tuple[None, None]:
    """通用重试调用，返回 (raw_text, parsed_dict) 或 (None, None)。"""
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            raw    = resp.choices[0].message.content.strip()
            parsed = _parse_json_safe(raw)
            if parsed is None:
                raise json.JSONDecodeError("parse failed", raw, 0)
            return raw, parsed

        except json.JSONDecodeError:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

        except Exception as e:
            msg = str(e)
            if "auth" in msg.lower() or "api_key" in msg.lower():
                return None, None
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

    return None, None


# ═══════════════════════════════════════════════════════════════════════════════
# Module 1 — 行为分类
# ═══════════════════════════════════════════════════════════════════════════════

def _build_label_reference() -> str:
    """
    从 ACTION_REGISTRY 动态生成完整标签参考表（决策树顺序）。
    taxonomy 扩展新标签后，重新导入本模块即可自动更新。
    """
    lines = []
    for i, label in enumerate(ACTION_REGISTRY.labels, 1):
        lines.append(f"Q{i}. [{label.name}]")
        lines.append(f"    定义：{label.definition}")
        lines.append(f"    触发信号：{label.primary_cue}")
        lines.append(f"    排除条件：{label.exclusion}")
        lines.append("")
    return "\n".join(lines)


_LABEL_REFERENCE = _build_label_reference()   # 模块加载时构建一次
_VALID_LABELS    = set(ACTION_REGISTRY.names)


def _build_classify_prompt(step_idx: int, current_step_text: str) -> str:
    return f"""你是分析 AI Agent 推理轨迹的分类器。

## 任务
判断以下步骤的行为标签（action_label）。

## 分类规则
- 以步骤的「主要意图」为分类依据，不是全部内容
- bash 命令类型优先于 THOUGHT 文本
- 步骤同时含 bash 和 THOUGHT 时，以 bash 命令的操作性质为准
- 按决策树顺序判断，取第一个匹配项

## 标签定义（决策树顺序）
{_LABEL_REFERENCE}

## 当前步骤（Step {step_idx}）
{current_step_text[:3000]}

## 输出（严格 JSON，不加任何 markdown 或说明文字）
{{"action_label": "标签名（大写，如 EDIT）"}}"""


def classify_action(
    client: OpenAI,
    step_idx: int,
    current_step_text: str,
    model: str | None = None,
    max_retries: int = 3,
) -> ClassifyResult:
    """
    Module 1：对单个步骤进行行为标签分类。

    不需要历史上下文——分类依据是步骤本身的可观测信号
    （bash 命令类型 / THOUGHT 文本模式），与历史步骤无关。
    """
    prompt         = _build_classify_prompt(step_idx, current_step_text)
    resolved_model = _resolve_model(model)

    raw, parsed = _call_with_retry(client, prompt, resolved_model,
                                   max_tokens=20, max_retries=max_retries)
    if parsed is None:
        return _fallback_classify()

    action_label = parsed.get("action_label", "UNKNOWN").upper().strip()
    if action_label not in _VALID_LABELS:
        print(f"  [M1 warn] Step {step_idx}: 非法标签 '{action_label}'，回退 UNKNOWN")
        action_label = "UNKNOWN"

    return ClassifyResult(action_label=action_label, raw_response=raw)


# ═══════════════════════════════════════════════════════════════════════════════
# Module 2 — 有效性判断
# ═══════════════════════════════════════════════════════════════════════════════

def _build_validity_prompt(
    step_idx: int,
    action_label: str,
    current_step_text: str,
    context: str,
    task_description: str,
) -> str:
    try:
        label_def = ACTION_REGISTRY.get(action_label)
        label_ctx = (
            f"[{action_label}]：{label_def.definition}\n"
            f"排除条件：{label_def.exclusion}"
        )
    except KeyError:
        label_ctx = f"[{action_label}]"

    # 针对无 bash 步骤补充判断说明
    no_bash_note = ""
    if action_label in ("DIAGNOSE", "PLAN"):
        no_bash_note = (
            "\n补充说明（无 bash 命令的步骤）："
            "VALID = THOUGHT 逻辑自洽且与历史 observation 中的事实一致；"
            "INVALID = THOUGHT 基于与已观测事实矛盾的错误前提。"
        )

    return f"""你是评估 AI Agent 推理轨迹的 Judge Model。

## 任务目标
{task_description}

## 当前步骤类型
{label_ctx}

## 历史上下文
{context}

## 当前步骤（Step {step_idx}）
{current_step_text[:3000]}

## 判断标准
VALID   — 命令执行成功（returncode=0 或符合预期）、文件修改按预期写入、无新错误引入。
INVALID — 命令执行失败、文件内容与预期不符、引入了新的语法或逻辑错误。
注意：操作方向是否正确不在判断范围，只看执行层面是否成功。{no_bash_note}

## 输出（严格 JSON，不加任何 markdown 或说明文字）
{{"validity": "VALID 或 INVALID"}}"""


def judge_validity(
    client: OpenAI,
    step_idx: int,
    action_label: str,
    current_step_text: str,
    all_pairs: list[tuple[str, str]],
    task_description: str,
    model: str | None = None,
    max_retries: int = 3,
) -> JudgeResult:
    """
    Module 2：判断步骤操作是否有效。

    接收来自 Module 1 的 action_label，结合历史上下文判断有效性。
    """
    context        = build_context(all_pairs, current_step_idx=step_idx)
    prompt         = _build_validity_prompt(
                         step_idx, action_label, current_step_text,
                         context, task_description)
    resolved_model = _resolve_model(model)

    raw, parsed = _call_with_retry(client, prompt, resolved_model,
                                   max_tokens=20, max_retries=max_retries)
    if parsed is None:
        return _fallback_judge(action_label)

    validity = parsed.get("validity", "VALID").upper().strip()
    if validity not in ("VALID", "INVALID"):
        validity = "VALID"

    return JudgeResult(action_label=action_label, validity=validity, raw_response=raw)


# ═══════════════════════════════════════════════════════════════════════════════
# 组合入口（供 pipeline 调用）
# ═══════════════════════════════════════════════════════════════════════════════

def call_judge(
    client: OpenAI,
    step_idx: int,
    current_step_text: str,
    all_pairs: list[tuple[str, str]],
    task_description: str,
    model: str | None = None,
    max_retries: int = 3,
) -> JudgeResult:
    """
    依次调用 Module 1（classify_action）和 Module 2（judge_validity）。

    pipeline 使用此函数，不需要感知内部两次调用的细节。
    M1 失败回退 UNKNOWN 后，M2 仍会继续执行。
    """
    m1 = classify_action(
        client=client,
        step_idx=step_idx,
        current_step_text=current_step_text,
        model=model,
        max_retries=max_retries,
    )
    m2 = judge_validity(
        client=client,
        step_idx=step_idx,
        action_label=m1.action_label,
        current_step_text=current_step_text,
        all_pairs=all_pairs,
        task_description=task_description,
        model=model,
        max_retries=max_retries,
    )
    return m2
