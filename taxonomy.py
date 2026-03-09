"""
taxonomy.py — 行为标签体系 + LLM 分类器 + 动态扩展
====================================================

职责
----
1. 定义 ActionLabelDef 数据结构
2. 维护有序标签注册表（ActionLabelRegistry）
3. LLM 分类：classify_action(text, client) — 唯一分类入口
4. 持久化：save() / load() — 扩展标签存入 JSON，启动时恢复
5. 动态扩展：expand(report, client) — 发现 UNKNOWN → LLM 归纳 → 人工确认 → 注册

分类方式
--------
LLM 分类是唯一生产入口。prompt 每次从注册表动态生成，
register() 新增标签后下一次调用立即生效，无需重启。

  输入：步骤文本（action_text，截断 3000 字符）
  输出：{"action_label": "EDIT"}

持久化
------
  registry.load("taxonomy_labels.json")   # 启动时加载扩展标签
  registry.register(new_label)            # 运行时添加
  registry.save("taxonomy_labels.json")   # 持久化（只写扩展标签）

动态扩展
--------
  from taxonomy import ACTION_REGISTRY
  ACTION_REGISTRY.expand("output/failure_report.json", client)

决策树（LLM 按此判断）
-----------------------
  Q1. bash 命令提交/终结任务?                          → SUBMIT
  Q2. bash 命令仅读取状态，不写文件?                    → INSPECT
  Q3. bash 命令写入/修改文件系统?                       → EDIT
  Q4. bash 命令执行测试/编译/验证?                      → VERIFY
  Q5. 无 bash，THOUGHT 识别了失败的根本原因?            → DIAGNOSE
  Q6. 无 bash，THOUGHT 制定了下一步计划?                → PLAN
  Q7. bash 修改文件 且 THOUGHT 明确撤回之前的错误操作?   → REVERT
  Q8. 步骤对轨迹中未曾观测的内容作出具体事实断言?        → HALLUCINATE
  Q9. 以上均不符合                                      → UNKNOWN

tie-breaking：bash 命令类型优先于 THOUGHT 文本。
"""

from __future__ import annotations
import json
import os
import re
import time
import pathlib
import textwrap
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Optional

from openai import OpenAI

_DEFAULT_MODEL = "gpt-4o"


# ═══════════════════════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ActionLabelDef:
    name: str           # 标签标识符，UPPER_SNAKE_CASE
    definition: str     # 精确的单句定义
    primary_cue: str    # 触发该标签的可观测信号
    exclusion: str      # 明确排除的情形
    examples: list      # 典型步骤示例
    regex_hints: list   # 正则模式（仅供 expand 阶段 reclassify 用，不用于生产分类）

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ActionLabelDef":
        return ActionLabelDef(
            name        = d["name"],
            definition  = d["definition"],
            primary_cue = d["primary_cue"],
            exclusion   = d["exclusion"],
            examples    = d.get("examples", []),
            regex_hints = d.get("regex_hints", []),
        )


@dataclass
class UnknownStep:
    """从报告中提取的 UNKNOWN 步骤，供 expand() 使用。"""
    task_id: str
    step_idx: int
    raw_content: str
    observation: str


@dataclass
class LabelCandidate:
    """expand() 中 LLM 提议的候选标签。"""
    name: str
    definition: str
    primary_cue: str
    exclusion: str
    examples: list[str]
    regex_hints: list[str]
    covers_steps: list[int]
    llm_reasoning: str

    def to_label_def(self) -> ActionLabelDef:
        return ActionLabelDef(
            name        = self.name,
            definition  = self.definition,
            primary_cue = self.primary_cue,
            exclusion   = self.exclusion,
            examples    = self.examples,
            regex_hints = self.regex_hints,
        )

    def display(self) -> str:
        lines = [
            f"{'─'*60}",
            f"  候选标签：{self.name}",
            f"{'─'*60}",
            f"  定义：{self.definition}",
            f"",
            f"  触发信号：{self.primary_cue}",
            f"  排除条件：{self.exclusion}",
            f"",
            f"  示例步骤：",
        ]
        for ex in self.examples:
            lines.append(f"    - {ex}")
        lines += [
            f"",
            f"  覆盖 UNKNOWN 步骤：{self.covers_steps}",
            f"  LLM 归纳依据：{self.llm_reasoning}",
        ]
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# 内置标签定义
# ═══════════════════════════════════════════════════════════════════════════════

BASE_ACTION_LABELS: list[ActionLabelDef] = [

    ActionLabelDef(
        name="SUBMIT",
        definition=(
            "步骤的主要意图是提交最终解决方案，"
            "通过执行提交命令或明确声明任务完成来终结整个任务。"
        ),
        primary_cue=(
            "bash 包含：COMPLETE_TASK_AND_SUBMIT、"
            "git add -A && git diff --cached、git commit，"
            "或等效的任务终止标记。"
        ),
        exclusion=(
            "仅用于查看变更的 git diff（无提交意图）→ INSPECT。"
            "只有 THOUGHT 总结段落、无 bash 命令 → PLAN。"
        ),
        examples=[
            "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && git add -A && git diff --cached",
            "git commit -m 'fix: guard UnrecognizedUnit.__eq__ against None'",
        ],
        regex_hints=[
            r"COMPLETE_TASK_AND_SUBMIT",
            r"git\s+add\s+(-A|--all).*&&.*git\s+(diff|commit)",
            r"\bgit\s+commit\b",
        ],
    ),

    ActionLabelDef(
        name="REVERT",
        definition=(
            "步骤的主要意图是撤销一个被明确承认为错误或意外的先前修改，"
            "将文件系统恢复到更早的状态。"
        ),
        primary_cue=(
            "bash 命令修改文件，且 THOUGHT 明确引用了之前的操作为错误："
            "'unintended change'、'restore'、'I need to undo my previous edit'。"
        ),
        exclusion=(
            "未引用之前错误、直接改进代码的步骤 → EDIT。"
            "识别了错误但未采取行动的分析 → DIAGNOSE。"
            "作为最终提交一部分的 git revert → SUBMIT。"
        ),
        examples=[
            "THOUGHT: The diff shows an unintended change. I need to restore it. "
            "[bash: path.write_text(original)]",
        ],
        regex_hints=[
            r"unintended|accidentally\s+deleted|accidental\s+change",
            r"\brestore\b.{0,40}original|\brevert\b.{0,40}previous",
            r"I need to (fix|correct|undo) (my|the) (previous|prior|earlier|last)",
        ],
    ),

    ActionLabelDef(
        name="INSPECT",
        definition=(
            "步骤的主要意图是读取已有状态——文件内容、目录列表、"
            "diff、搜索结果——不修改任何内容，为后续决策收集信息。"
        ),
        primary_cue=(
            "bash 命令是纯只读操作："
            "cat、head、tail、nl、sed -n（只读模式）、"
            "grep、find、ls、git diff（无提交意图）。"
        ),
        exclusion=(
            "任何写入或修改文件的命令 → EDIT 或 REVERT。"
            "同一步骤中 git diff --cached 紧跟 git commit → SUBMIT。"
            "运行测试或编译 → VERIFY。"
        ),
        examples=[
            "nl -ba astropy/units/core.py | sed -n '1700,1735p'",
            "grep -RIn 'def __eq__' astropy/units | head -n 50",
        ],
        regex_hints=[
            r"\bnl\b.*\|.*sed\s+-n",
            r"\bgrep\b|\bfind\b\s",
            r"\bls\b\s+-|\bcat\b\s+\S|\bhead\b\s|\btail\b\s",
            r"\bgit\s+diff\b(?!\s*--cached\s*&&)",
        ],
    ),

    ActionLabelDef(
        name="EDIT",
        definition=(
            "步骤的主要意图是写入或修改持久状态："
            "创建或修补源文件、写脚本、安装包。"
        ),
        primary_cue=(
            "bash 命令写入磁盘："
            "sed -i、path.write_text()、cat > file、pip install、heredoc 重定向到文件。"
        ),
        exclusion=(
            "仅读取并打印的 python 片段 → INSPECT。"
            "明确撤销之前错误操作的步骤 → REVERT。"
            "不产生新文件的编译或测试调用 → VERIFY。"
        ),
        examples=[
            "sed -i 's/old/new/g' filename.py",
            "python - <<'PY'\npath.write_text(new_content, encoding='utf-8')\nPY",
        ],
        regex_hints=[
            r"sed\s+-i\b",
            r"path\.write_text\b|open\(.+['\"]w['\"]",
            r"\bpip\s+install\b",
        ],
    ),

    ActionLabelDef(
        name="VERIFY",
        definition=(
            "步骤的主要意图是通过执行代码来测试假设或检查正确性——"
            "运行复现脚本、字节码编译、单元测试。不写入新文件。"
        ),
        primary_cue=(
            "bash 命令：python -m py_compile、python -m pytest、"
            "python reproduce_*.py、make test、tox。"
        ),
        exclusion=(
            "包含 write_text 调用的 python 片段 → EDIT。"
            "仅导入并打印已有值的 python 片段 → INSPECT。"
        ),
        examples=[
            "python -m py_compile astropy/units/core.py",
            "python -m pytest tests/",
        ],
        regex_hints=[
            r"python\s+-m\s+py_compile\b",
            r"python\s+-m\s+pytest\b",
            r"\bpytest\b|\btox\b|\bmake\s+test\b",
        ],
    ),

    ActionLabelDef(
        name="DIAGNOSE",
        definition=(
            "步骤不含可执行的 bash 命令，"
            "THOUGHT 部分识别了上一步失败、报错或意外结果的根本原因。"
        ),
        primary_cue=(
            "无 bash 命令。THOUGHT 包含向后归因语言："
            "'the failure comes from'、'this is caused by'、'the issue is that'。"
        ),
        exclusion=(
            "描述下一步做什么（前向规划）→ PLAN。"
            "THOUGHT 是 bash 命令的前言：按 bash 类型分类。"
        ),
        examples=[
            "THOUGHT: The failure comes from UnrecognizedUnit.__eq__ calling "
            "Unit(other) unconditionally; Unit(None) raises TypeError.",
        ],
        regex_hints=[
            r"the (failure|error|issue|problem|bug) (comes from|is caused by|is that)",
            r"because\s+\w[\w.]*\s+(raises|throws|returns|fails)",
        ],
    ),

    ActionLabelDef(
        name="PLAN",
        definition=(
            "步骤不含可执行的 bash 命令，"
            "THOUGHT 部分概述了初始或修订的行动计划。"
        ),
        primary_cue=(
            "无 bash 命令。THOUGHT 使用前向语言："
            "'I will'、'I need to'、'let me first'、'my approach is'。"
        ),
        exclusion=(
            "识别根本原因（向后归因）→ DIAGNOSE。"
            "THOUGHT 是 bash 命令的前言：按 bash 类型分类。"
        ),
        examples=[
            "THOUGHT: I need to locate the unit implementation. "
            "First I'll list the repo structure.",
        ],
        regex_hints=[
            r"I (need to|will|should|plan to)\s+\w",
            r"let me (first|start by|begin by)\b",
        ],
    ),

    ActionLabelDef(
        name="HALLUCINATE",
        definition=(
            "步骤对代码库、环境或问题作出具体事实断言，"
            "但这些断言未基于当前轨迹中任何已观测到的证据。"
        ),
        primary_cue=(
            "对从未被 INSPECT/VERIFY 过的具体内容进行断言。"
            "触发词：'I know that'、'obviously'、'clearly'、'certainly'。"
        ),
        exclusion=(
            "基于已观测证据的合理推断 → DIAGNOSE 或 PLAN。"
            "善意尝试但结果错误的代码修改 → EDIT。"
        ),
        examples=[
            "THOUGHT: I know the fix is on line 1702. [先前无该行的 INSPECT 步骤]",
        ],
        regex_hints=[
            r"I (already )?know\s+that\b",
            r"\bobviously\b|\bclearly\b|\bcertainly\b",
        ],
    ),

    ActionLabelDef(
        name="UNKNOWN",
        definition=(
            "步骤不符合以上任何标签，或存在无法用决策树解决的真正歧义。"
            "这是审计标志，目标占比 < 5%。超过此比例请运行 expand()。"
        ),
        primary_cue="无法识别单一主导意图。步骤为空或意图完全模糊。",
        exclusion=(
            "任何含有明确 bash 命令的步骤 → INSPECT/EDIT/VERIFY/SUBMIT/REVERT 之一。"
            "任何含有明确 THOUGHT 且无 bash 的步骤 → PLAN/DIAGNOSE/HALLUCINATE 之一。"
        ),
        examples=["(空的 assistant 回合)", "OK."],
        regex_hints=[],
    ),
]


# ═══════════════════════════════════════════════════════════════════════════════
# 注册表
# ═══════════════════════════════════════════════════════════════════════════════

class ActionLabelRegistry:
    """
    行为标签的有序注册表。

    顺序即决策树优先级，不可随意调整。
    新标签通过 register() 插入 UNKNOWN 之前，UNKNOWN 始终兜底。
    """

    def __init__(self, labels: list[ActionLabelDef]):
        self._labels: list[ActionLabelDef] = []
        self._by_name: dict[str, ActionLabelDef] = {}
        self._base_names: set[str] = set()
        for lbl in labels:
            self._add(lbl)
            self._base_names.add(lbl.name)

    def _add(self, label: ActionLabelDef):
        if label.name in self._by_name:
            raise ValueError(f"Label '{label.name}' already registered.")
        unknown_idx = next(
            (i for i, l in enumerate(self._labels) if l.name == "UNKNOWN"), None
        )
        if unknown_idx is not None and label.name != "UNKNOWN":
            self._labels.insert(unknown_idx, label)
        else:
            self._labels.append(label)
        self._by_name[label.name] = label

    def register(self, label: ActionLabelDef):
        """运行时添加新标签。下一次 classify_action() 的 prompt 自动包含。"""
        self._add(label)
        print(f"[taxonomy] Registered: {label.name}")

    def get(self, name: str) -> ActionLabelDef:
        if name not in self._by_name:
            raise KeyError(f"Unknown label '{name}'. Available: {self.names}")
        return self._by_name[name]

    @property
    def names(self) -> list[str]:
        return [lbl.name for lbl in self._labels]

    @property
    def labels(self) -> list[ActionLabelDef]:
        return list(self._labels)

    def __len__(self):
        return len(self._labels)

    def __iter__(self):
        return iter(self._labels)

    # ── 持久化 ────────────────────────────────────────────────────────────────

    def save(self, path: str):
        """将扩展标签（非内置）保存到 JSON。幂等：内置标签不写入。"""
        extra = [lbl for lbl in self._labels if lbl.name not in self._base_names]
        if not extra:
            print("[taxonomy] No extra labels to save.")
            return
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {"version": "2.0", "extra_labels": [lbl.to_dict() for lbl in extra]}
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[taxonomy] Saved {len(extra)} extra label(s) → {path}")

    def load(self, path: str):
        """从 JSON 加载扩展标签。已存在的标签自动跳过（幂等）。"""
        p = pathlib.Path(path)
        if not p.exists():
            return
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        loaded = 0
        for d in data.get("extra_labels", []):
            lbl = ActionLabelDef.from_dict(d)
            if lbl.name in self._by_name:
                continue
            self._add(lbl)
            loaded += 1
        if loaded:
            print(f"[taxonomy] Loaded {loaded} extra label(s) from {path}")

    # ── LLM 分类器 ────────────────────────────────────────────────────────────

    def _build_classify_prompt(self, text: str) -> str:
        """
        每次调用时从注册表动态生成 prompt。
        register() 新增标签后立即生效。
        """
        label_block = []
        for i, lbl in enumerate(self._labels, 1):
            label_block.append(f"[{lbl.name}]")
            label_block.append(f"  定义：{lbl.definition}")
            label_block.append(f"  触发信号：{lbl.primary_cue}")
            label_block.append(f"  排除条件：{lbl.exclusion}")
            label_block.append("")
        label_ref = "\n".join(label_block)

        return f"""你是分析 AI Agent 推理轨迹的分类器。

## 分类规则
- 以步骤的「主要意图」为准，bash 命令类型优先于 THOUGHT 文本
- 按决策树顺序逐项判断，取第一个匹配

## 标签定义
{label_ref}
## 当前步骤
{text[:3000]}

## 输出（严格 JSON，不加任何 markdown 或说明）
{{"action_label": "标签名"}}"""

    def classify_action(
        self,
        text: str,
        client: OpenAI,
        model: str | None = None,
        max_retries: int = 3,
    ) -> str:
        """
        LLM 分类器，唯一生产入口。

        输入：步骤文本
        输出：action_label 字符串（注册表内的合法标签名）
        失败时返回 "UNKNOWN"。
        """
        resolved_model = model or os.environ.get("JUDGE_MODEL", _DEFAULT_MODEL)
        prompt         = self._build_classify_prompt(text)

        for attempt in range(max_retries):
            try:
                resp = client.chat.completions.create(
                    model    = resolved_model,
                    max_tokens = 20,
                    messages = [{"role": "user", "content": prompt}],
                )
                raw    = resp.choices[0].message.content.strip()
                clean  = re.sub(r"```(?:json)?\s*|```", "", raw).strip()
                parsed = json.loads(clean)
                label  = parsed.get("action_label", "UNKNOWN").upper().strip()
                if label not in self._by_name:
                    print(f"  [taxonomy warn] 非法标签 '{label}'，回退 UNKNOWN")
                    return "UNKNOWN"
                return label
            except json.JSONDecodeError:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
            except Exception as e:
                if "auth" in str(e).lower() or "api_key" in str(e).lower():
                    print(f"  [taxonomy error] API 认证失败")
                    return "UNKNOWN"
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

        return "UNKNOWN"

    # ── 动态扩展 ──────────────────────────────────────────────────────────────

    _EXPAND_SYSTEM = """你是专门设计 AI Agent 行为分类体系的专家。
分析一批 UNKNOWN 步骤，归纳共同模式，为每个模式提议新标签。

原则：
1. 互斥：新标签不能与现有标签重叠
2. 可观测：primary_cue 必须基于步骤中可直接观察到的文本特征
3. 最小化：同一模式至少出现 2 次才提议新标签
4. 若 UNKNOWN 步骤本质上是现有标签的模糊情形，返回空数组

输出（严格 JSON 数组，不加 markdown）：
[
  {
    "name": "NEW_LABEL",
    "definition": "一句话精确定义",
    "primary_cue": "可观测触发信号",
    "exclusion": "与相邻标签的边界",
    "examples": ["示例1", "示例2"],
    "regex_hints": ["正则1", "正则2"],
    "covers_steps": [1, 3],
    "llm_reasoning": "这几步的共同特征是..."
  }
]"""

    def _extract_unknown_steps(self, report: dict) -> list[UnknownStep]:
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

    def _propose_labels(
        self,
        unknown_steps: list[UnknownStep],
        client: OpenAI,
        model: str | None,
    ) -> list[LabelCandidate]:
        """
        LLM 归纳候选标签。

        输入：
          system: _EXPAND_SYSTEM
          user:   现有标签列表 + N 个 UNKNOWN 步骤（各含 raw_content + observation）
        输出：
          JSON 数组 → list[LabelCandidate]
        """
        resolved_model = model or os.environ.get("JUDGE_MODEL", _DEFAULT_MODEL)
        existing = "\n".join(f"  - {n}" for n in self.names if n != "UNKNOWN")
        steps_block = "\n".join(
            f"[Step {i+1}] task={s.task_id}, idx={s.step_idx}\n"
            f"  内容: {s.raw_content[:300]}\n"
            f"  结果: {s.observation[:150]}"
            for i, s in enumerate(unknown_steps)
        )
        prompt = (
            f"现有标签：\n{existing}\n\n"
            f"{len(unknown_steps)} 个 UNKNOWN 步骤：\n\n{steps_block}"
        )

        try:
            resp = client.chat.completions.create(
                model      = resolved_model,
                max_tokens = 2000,
                messages   = [
                    {"role": "system", "content": self._EXPAND_SYSTEM},
                    {"role": "user",   "content": prompt},
                ],
            )
            raw   = resp.choices[0].message.content.strip()
            clean = re.sub(r"```(?:json)?\s*|```", "", raw).strip()
            items = json.loads(clean)

            candidates = []
            for item in items:
                name = item.get("name", "").upper().replace(" ", "_")
                if not name or not re.match(r"^[A-Z_]+$", name):
                    continue
                if name in self._by_name:
                    print(f"  [expand warn] 标签已存在，跳过: {name}")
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
            print(f"  [expand error] LLM 提议失败: {e}")
            return []

    def _review_candidates(
        self,
        candidates: list[LabelCandidate],
        interactive: bool,
    ) -> list[LabelCandidate]:
        """人工审阅候选标签：y 接受 / n 拒绝 / e 编辑字段。"""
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
                choice = input("\n  [y=接受 / n=拒绝 / e=编辑]: ").strip().lower()
                if choice == "y":
                    confirmed.append(cand)
                    print(f"  ✓ 接受 {cand.name}")
                    break
                elif choice == "n":
                    print(f"  ✗ 拒绝 {cand.name}")
                    break
                elif choice == "e":
                    field = input("  编辑字段 [definition/primary_cue/exclusion]: ").strip()
                    if field == "definition":
                        cand.definition = input("  新 definition: ").strip()
                    elif field == "primary_cue":
                        cand.primary_cue = input("  新 primary_cue: ").strip()
                    elif field == "exclusion":
                        cand.exclusion = input("  新 exclusion: ").strip()
                    print(cand.display())
                else:
                    print("  请输入 y / n / e")

        return confirmed

    def _reclassify_unknown(
        self,
        unknown_steps: list[UnknownStep],
        client: OpenAI,
        model: str | None,
    ) -> dict:
        """用新注册的标签（LLM）重新分类 UNKNOWN 步骤，返回统计。"""
        results: Counter = Counter()
        print(f"\n重新分类 {len(unknown_steps)} 个 UNKNOWN 步骤：")
        for s in unknown_steps:
            new_label = self.classify_action(s.raw_content, client, model=model)
            results[new_label] += 1
            if new_label != "UNKNOWN":
                print(f"  Step {s.step_idx} ({s.task_id}): UNKNOWN → {new_label}")
        resolved = len(unknown_steps) - results.get("UNKNOWN", 0)
        print(f"\n  结果: {dict(results)}")
        print(f"  已解决: {resolved}/{len(unknown_steps)}")
        return dict(results)

    def expand(
        self,
        report_path: str,
        client: OpenAI,
        save_path: str | None = None,
        interactive: bool = True,
        model: str | None = None,
    ) -> int:
        """
        动态扩展流程入口。

        步骤：
          1. 从 report 提取所有 UNKNOWN 步骤
          2. LLM 归纳候选标签（_propose_labels）
          3. 人工审阅确认（_review_candidates）
          4. register() 注册到运行时
          5. 若提供 save_path，调用 save() 持久化
          6. LLM 重新分类 UNKNOWN 步骤，输出覆盖率

        参数
        ----
        report_path : failure_report.json 路径
        client      : OpenAI 客户端
        save_path   : 持久化路径，为 None 时不写文件
        interactive : True=人工确认，False=自动接受（测试用）
        model       : 模型名，默认读 JUDGE_MODEL 环境变量

        返回新注册的标签数量。
        """
        print("=" * 62)
        print("  Taxonomy Expansion")
        print("=" * 62)

        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)

        # Step 1
        unknown_steps = self._extract_unknown_steps(report)
        print(f"\n[1] 发现 {len(unknown_steps)} 个 UNKNOWN 步骤")
        if not unknown_steps:
            print("  taxonomy 已完整覆盖所有步骤。")
            return 0
        for s in unknown_steps:
            print(f"    Step {s.step_idx} ({s.task_id}): {s.raw_content[:60]}…")

        # Step 2
        print(f"\n[2] LLM 归纳候选标签…")
        candidates = self._propose_labels(unknown_steps, client, model)
        print(f"  提议了 {len(candidates)} 个候选")
        if not candidates:
            print("  LLM 判断现有标签已足够覆盖。")
            return 0

        # Step 3
        print(f"\n[3] 人工审阅…")
        confirmed = self._review_candidates(candidates, interactive)
        print(f"\n  确认: {len(confirmed)}/{len(candidates)}")
        if not confirmed:
            return 0

        # Step 4
        registered = 0
        for cand in confirmed:
            try:
                self.register(cand.to_label_def())
                registered += 1
            except ValueError as e:
                print(f"  [skip] {e}")

        # Step 5
        if save_path and registered > 0:
            self.save(save_path)

        # Step 6
        if registered > 0:
            print(f"\n[4] 用新标签重新分类 UNKNOWN 步骤…")
            self._reclassify_unknown(unknown_steps, client, model)

        return registered


# ═══════════════════════════════════════════════════════════════════════════════
# 模块级单例
# ═══════════════════════════════════════════════════════════════════════════════

ACTION_REGISTRY = ActionLabelRegistry(BASE_ACTION_LABELS)


# ═══════════════════════════════════════════════════════════════════════════════
# 导出
# ═══════════════════════════════════════════════════════════════════════════════

def export_taxonomy(path: str):
    """将当前注册表完整导出为 JSON。"""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "version": "2.0",
        "classifier": "ACTION_REGISTRY.classify_action() — LLM，prompt 动态生成",
        "decision_tree": [
            "Q1: bash 提交/终结任务?                     → SUBMIT",
            "Q2: bash 只读状态？                          → INSPECT",
            "Q3: bash 写入/修改文件?                      → EDIT",
            "Q4: bash 执行测试/编译?                      → VERIFY",
            "Q5: 无 bash，THOUGHT 识别根本原因?           → DIAGNOSE",
            "Q6: 无 bash，THOUGHT 制定计划?               → PLAN",
            "Q7: bash 修改文件 且 THOUGHT 明确撤回错误?    → REVERT",
            "Q8: 对未观测内容作具体事实断言?               → HALLUCINATE",
            "Q9: 以上均不符合                             → UNKNOWN",
        ],
        "action_labels": {
            "count": len(ACTION_REGISTRY),
            "names": ACTION_REGISTRY.names,
            "items": [lbl.to_dict() for lbl in ACTION_REGISTRY],
        },
    }
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Taxonomy exported → {path}")
    print(f"  Labels ({len(ACTION_REGISTRY)}): {', '.join(ACTION_REGISTRY.names)}")


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "output/taxonomy.json"
    export_taxonomy(out)
