"""
taxonomy_expand.py — Taxonomy 动态扩展模块
============================================

职责：发现 UNKNOWN 步骤 → LLM 归纳候选标签定义 → 人工确认 → 写入 taxonomy.py

完整流程
--------
  1. extract_unknown_steps(report)
       从 failure_report.json 中提取所有 action_label == "UNKNOWN" 的步骤

  2. propose_new_labels(unknown_steps, client)
       将 UNKNOWN 步骤批量发送给 LLM，要求：
         - 按共同模式分组
         - 为每组生成完整的 ActionLabelDef 字段
         - 检查与现有标签的互斥性
       返回 list[LabelCandidate]

  3. review_candidates(candidates)
       逐条打印候选定义，等待用户输入 y(接受) / n(拒绝) / e(编辑)
       返回用户确认的候选列表

  4. register_and_persist(confirmed, taxonomy_path)
       - 调用 ACTION_REGISTRY.register() 注册到运行时
       - 将完整 ActionLabelDef 定义追加写入 taxonomy.py 的 BASE_LABELS

  5. reclassify_unknown(confirmed, unknown_steps)
       用新标签的 regex_hints 重新分类之前的 UNKNOWN 步骤
       输出分类结果统计

用法
----
  # 命令行
  python taxonomy_expand.py output/failure_report.json

  # 代码
  from taxonomy_expand import expand_taxonomy
  expand_taxonomy("output/failure_report.json", "taxonomy.py")
"""

from __future__ import annotations
import json
import re
import sys
import textwrap
import pathlib
from dataclasses import dataclass, asdict
from typing import Optional

from openai import OpenAI

from taxonomy import ACTION_REGISTRY, ActionLabelDef
from judge import make_client


# ═══════════════════════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class UnknownStep:
    """从报告中提取的 UNKNOWN 步骤，保留足够上下文供 LLM 分析。"""
    task_id: str
    step_idx: int
    raw_content: str    # 原始步骤文本（500字符截断版）
    observation: str    # 执行结果


@dataclass
class LabelCandidate:
    """LLM 提议的新标签候选，字段与 ActionLabelDef 完全对应。"""
    name: str
    definition: str
    primary_cue: str
    exclusion: str
    examples: list[str]
    regex_hints: list[str]
    covers_steps: list[int]   # 该候选覆盖的 UNKNOWN 步骤编号（用于展示）
    llm_reasoning: str        # LLM 的归纳依据（仅展示，不写入 taxonomy）

    def to_label_def(self) -> ActionLabelDef:
        return ActionLabelDef(
            name=self.name,
            definition=self.definition,
            primary_cue=self.primary_cue,
            exclusion=self.exclusion,
            examples=self.examples,
            regex_hints=self.regex_hints,
        )

    def display(self) -> str:
        """格式化显示，供人工审阅。"""
        lines = [
            f"{'─'*60}",
            f"  候选标签：{self.name}",
            f"{'─'*60}",
            f"  定义：{self.definition}",
            f"",
            f"  触发信号（primary_cue）：",
            f"    {self.primary_cue}",
            f"",
            f"  排除条件（exclusion）：",
            f"    {self.exclusion}",
            f"",
            f"  示例步骤：",
        ]
        for ex in self.examples:
            lines.append(f"    - {ex}")
        lines += [
            f"",
            f"  正则模式（regex_hints）：",
        ]
        for pat in self.regex_hints:
            lines.append(f"    r\"{pat}\"")
        lines += [
            f"",
            f"  覆盖 UNKNOWN 步骤：{self.covers_steps}",
            f"  LLM 归纳依据：{self.llm_reasoning}",
        ]
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# Step 1: 提取 UNKNOWN 步骤
# ═══════════════════════════════════════════════════════════════════════════════

def extract_unknown_steps(report: dict) -> list[UnknownStep]:
    """从 failure_report.json 中提取所有 action_label == UNKNOWN 的步骤。"""
    result = []
    for traj in report.get("trajectories", []):
        task_id = traj["task_id"]
        for step in traj.get("steps", []):
            if step.get("action_label") == "UNKNOWN":
                result.append(UnknownStep(
                    task_id     = task_id,
                    step_idx    = step["step_idx"],
                    raw_content = step.get("raw_content", ""),
                    observation = step.get("observation", ""),
                ))
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Step 2: LLM 归纳候选标签定义
# ═══════════════════════════════════════════════════════════════════════════════

_PROPOSE_SYSTEM = """你是一个专门设计 AI Agent 行为分类体系的专家。
你的任务是分析一批被标记为 UNKNOWN 的 agent 步骤，
归纳它们的共同模式，并为每个模式提议一个新的、定义严谨的行为标签。

标签设计原则：
1. 互斥性：新标签必须与现有标签互斥，不能重叠覆盖
2. 完整定义：每个标签必须有 definition、primary_cue、exclusion、examples、regex_hints
3. 可观测：primary_cue 必须基于步骤中可直接观察到的文本特征
4. 最小化：只在步骤集合中有足够数量（≥2步）且足够一致的模式时才提议新标签
5. 若所有 UNKNOWN 步骤本质上是现有标签的模糊情形，直接说明，不强行提议"""


def _build_propose_prompt(
    unknown_steps: list[UnknownStep],
    existing_labels: list[str],
) -> str:
    # 格式化现有标签
    existing_block = "\n".join(f"  - {name}" for name in existing_labels)

    # 格式化 UNKNOWN 步骤
    steps_block_lines = []
    for i, s in enumerate(unknown_steps):
        steps_block_lines.append(f"[Step {i+1}] task={s.task_id}, idx={s.step_idx}")
        steps_block_lines.append(f"  内容: {s.raw_content[:300]}")
        steps_block_lines.append(f"  结果: {s.observation[:150]}")
        steps_block_lines.append("")
    steps_block = "\n".join(steps_block_lines)

    return f"""以下是现有的行为标签（已经覆盖了大多数情况）：
{existing_block}

以下是 {len(unknown_steps)} 个被标记为 UNKNOWN 的步骤（不符合任何现有标签）：

{steps_block}

请分析这些步骤，归纳共同模式，并为每个模式提议新标签。

输出格式（严格 JSON 数组，不加 markdown）：
[
  {{
    "name": "NEW_LABEL_NAME",
    "definition": "一句话精确定义，说明该标签覆盖什么",
    "primary_cue": "触发该标签的可观测信号（bash命令特征或THOUGHT文本特征）",
    "exclusion": "明确排除哪些情形，尤其是与相邻标签的边界",
    "examples": ["示例1（直接引用或改写自上方步骤）", "示例2"],
    "regex_hints": ["正则模式1", "正则模式2"],
    "covers_steps": [1, 3],
    "llm_reasoning": "这几步的共同特征是..."
  }}
]

如果没有足够一致的新模式，返回空数组 []。"""


def propose_new_labels(
    unknown_steps: list[UnknownStep],
    client: OpenAI,
) -> list[LabelCandidate]:
    """
    调用 LLM 分析 UNKNOWN 步骤，归纳候选标签定义。
    """
    if not unknown_steps:
        return []

    existing = [n for n in ACTION_REGISTRY.names if n != "UNKNOWN"]
    prompt   = _build_propose_prompt(unknown_steps, existing)

    try:
        resp = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=2000,
            messages=[
                {"role": "system", "content": _PROPOSE_SYSTEM},
                {"role": "user",   "content": prompt},
            ],
        )
        raw   = resp.choices[0].message.content.strip()
        clean = re.sub(r"```(?:json)?\s*|```", "", raw).strip()
        items = json.loads(clean)

        candidates = []
        for item in items:
            # 验证必填字段
            name = item.get("name", "").upper().replace(" ", "_")
            if not name or not re.match(r"^[A-Z_]+$", name):
                print(f"  [warn] 跳过无效候选名称: {item.get('name')}")
                continue

            # 检查名称冲突
            if name in ACTION_REGISTRY.names:
                print(f"  [warn] 跳过已存在标签: {name}")
                continue

            candidates.append(LabelCandidate(
                name          = name,
                definition    = item.get("definition", ""),
                primary_cue   = item.get("primary_cue", ""),
                exclusion     = item.get("exclusion", ""),
                examples      = item.get("examples", []),
                regex_hints   = item.get("regex_hints", []),
                covers_steps  = item.get("covers_steps", []),
                llm_reasoning = item.get("llm_reasoning", ""),
            ))

        return candidates

    except Exception as e:
        print(f"  [error] LLM 提议失败: {e}")
        return []


# ═══════════════════════════════════════════════════════════════════════════════
# Step 3: 人工确认
# ═══════════════════════════════════════════════════════════════════════════════

def review_candidates(
    candidates: list[LabelCandidate],
    interactive: bool = True,
) -> list[LabelCandidate]:
    """
    逐条展示候选定义，等待用户输入：
      y  — 接受（原样写入）
      n  — 拒绝
      e  — 编辑某个字段后接受

    interactive=False 时自动全部接受（用于测试）。
    """
    if not candidates:
        print("  没有候选标签需要审阅。")
        return []

    confirmed = []
    for i, cand in enumerate(candidates):
        print(f"\n候选 {i+1}/{len(candidates)}：")
        print(cand.display())

        if not interactive:
            print("  [auto-accept]")
            confirmed.append(cand)
            continue

        while True:
            choice = input("\n  接受? [y=接受 / n=拒绝 / e=编辑某字段]: ").strip().lower()

            if choice == "y":
                confirmed.append(cand)
                print(f"  ✓ 已接受 {cand.name}")
                break

            elif choice == "n":
                print(f"  ✗ 已拒绝 {cand.name}")
                break

            elif choice == "e":
                field = input("  编辑哪个字段? [definition/primary_cue/exclusion/regex_hints]: ").strip()
                if field == "definition":
                    cand.definition = input("  新 definition: ").strip()
                elif field == "primary_cue":
                    cand.primary_cue = input("  新 primary_cue: ").strip()
                elif field == "exclusion":
                    cand.exclusion = input("  新 exclusion: ").strip()
                elif field == "regex_hints":
                    raw = input("  新 regex_hints (逗号分隔): ").strip()
                    cand.regex_hints = [r.strip() for r in raw.split(",") if r.strip()]
                else:
                    print(f"  未知字段 '{field}'，跳过")
                print("  已更新，重新显示：")
                print(cand.display())
            else:
                print("  请输入 y / n / e")

    return confirmed


# ═══════════════════════════════════════════════════════════════════════════════
# Step 4: 注册 + 持久化到 taxonomy.py
# ═══════════════════════════════════════════════════════════════════════════════

def _label_def_to_source(label: ActionLabelDef) -> str:
    """将 ActionLabelDef 序列化为可追加到 BASE_LABELS 的 Python 源代码。"""
    examples_repr = ",\n            ".join(f'"{e}"' for e in label.examples)
    regex_repr    = ",\n            ".join(f'r"{r}"' for r in label.regex_hints)

    return textwrap.dedent(f"""\

    ActionLabelDef(
        name="{label.name}",
        definition=(
            "{label.definition}"
        ),
        primary_cue=(
            "{label.primary_cue}"
        ),
        exclusion=(
            "{label.exclusion}"
        ),
        examples=[
            {examples_repr},
        ],
        regex_hints=[
            {regex_repr},
        ],
    ),
""")


def register_and_persist(
    confirmed: list[LabelCandidate],
    taxonomy_path: str,
) -> int:
    """
    1. 调用 ACTION_REGISTRY.register() 注册到运行时
    2. 将完整定义追加写入 taxonomy.py 的 BASE_LABELS 列表

    返回成功注册的数量。
    """
    if not confirmed:
        return 0

    # 读取当前 taxonomy.py 源码
    p = pathlib.Path(taxonomy_path)
    source = p.read_text(encoding="utf-8")

    # 找到 BASE_LABELS 列表的结束位置（最后一个 ActionLabelDef 闭合括号之后，]之前）
    # 寻找 "    ActionLabelDef(\n        name=\"UNKNOWN\"" 并在它之前插入
    insert_anchor = '    ActionLabelDef(\n        name="UNKNOWN",'
    if insert_anchor not in source:
        print(f"  [error] 找不到插入锚点，无法写入 taxonomy.py")
        return 0

    registered = 0
    new_blocks = []

    for cand in confirmed:
        label_def = cand.to_label_def()
        try:
            ACTION_REGISTRY.register(label_def)
            new_blocks.append(_label_def_to_source(label_def))
            registered += 1
            print(f"  ✓ 注册: {cand.name}")
        except ValueError as e:
            print(f"  [skip] {e}")

    if new_blocks:
        insertion = "".join(new_blocks)
        # 在 UNKNOWN 定义之前插入新标签
        source = source.replace(
            insert_anchor,
            insertion + "    " + insert_anchor.lstrip()
        )
        p.write_text(source, encoding="utf-8")
        print(f"\n  taxonomy.py 已更新，新增 {registered} 个标签")

    return registered


# ═══════════════════════════════════════════════════════════════════════════════
# Step 5: 重新分类 UNKNOWN 步骤
# ═══════════════════════════════════════════════════════════════════════════════

def reclassify_unknown(unknown_steps: list[UnknownStep]) -> dict:
    """
    用当前 ACTION_REGISTRY（含新注册标签）重新分类 UNKNOWN 步骤。
    返回分类统计。
    """
    from collections import Counter
    results = Counter()

    print(f"\n重新分类 {len(unknown_steps)} 个 UNKNOWN 步骤：")
    for s in unknown_steps:
        new_label = ACTION_REGISTRY.classify(s.raw_content)
        results[new_label] += 1
        if new_label != "UNKNOWN":
            print(f"  Step {s.step_idx} ({s.task_id}): UNKNOWN → {new_label}")

    still_unknown = results.get("UNKNOWN", 0)
    resolved      = len(unknown_steps) - still_unknown

    print(f"\n  重分类结果: {dict(results)}")
    print(f"  已解决: {resolved}/{len(unknown_steps)}")
    if still_unknown > 0:
        print(f"  仍为 UNKNOWN 的步骤（{still_unknown}个）可再次运行此流程进一步归纳")

    return dict(results)


# ═══════════════════════════════════════════════════════════════════════════════
# 完整流程入口
# ═══════════════════════════════════════════════════════════════════════════════

def expand_taxonomy(
    report_path: str,
    taxonomy_path: str = "taxonomy.py",
    interactive: bool = True,
) -> int:
    """
    完整的 taxonomy 扩展流程。

    参数
    ----
    report_path   : failure_report.json 路径
    taxonomy_path : taxonomy.py 文件路径（用于写入新标签定义）
    interactive   : True=人工确认模式，False=自动接受（测试用）

    返回新注册的标签数量。
    """
    print("=" * 62)
    print("  Taxonomy Expansion")
    print("=" * 62)

    # 读取报告
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)

    # Step 1: 提取 UNKNOWN 步骤
    unknown_steps = extract_unknown_steps(report)
    print(f"\n[1] 发现 {len(unknown_steps)} 个 UNKNOWN 步骤")

    if not unknown_steps:
        print("  没有需要扩展的标签，taxonomy 已完整覆盖所有步骤。")
        return 0

    for s in unknown_steps:
        print(f"    Step {s.step_idx} ({s.task_id}): {s.raw_content[:60]}…")

    # Step 2: LLM 归纳候选定义
    print(f"\n[2] 调用 LLM 归纳候选标签定义…")
    client = make_client()
    candidates = propose_new_labels(unknown_steps, client)
    print(f"  LLM 提议了 {len(candidates)} 个候选标签")

    if not candidates:
        print("  LLM 判断现有标签已足够覆盖，无需新增。")
        print("  建议检查这些步骤是否应改进 regex_hints 以被现有标签匹配。")
        return 0

    # Step 3: 人工确认
    print(f"\n[3] 人工审阅候选定义…")
    confirmed = review_candidates(candidates, interactive=interactive)
    print(f"\n  确认: {len(confirmed)}/{len(candidates)} 个候选标签")

    if not confirmed:
        print("  没有确认任何候选，taxonomy 未修改。")
        return 0

    # Step 4: 注册 + 写入 taxonomy.py
    print(f"\n[4] 注册并写入 {taxonomy_path}…")
    registered = register_and_persist(confirmed, taxonomy_path)

    # Step 5: 重新分类
    if registered > 0:
        print(f"\n[5] 用新标签重新分类 UNKNOWN 步骤…")
        reclassify_unknown(unknown_steps)

    return registered


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    report_path   = sys.argv[1] if len(sys.argv) > 1 else "output/failure_report.json"
    taxonomy_path = sys.argv[2] if len(sys.argv) > 2 else "taxonomy.py"

    expand_taxonomy(report_path, taxonomy_path, interactive=True)
