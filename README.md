# LLM 推理轨迹失败模式分析框架

对 AI Agent（如 SWE-bench）的推理轨迹进行逐步骤分析：分类行为、判断有效性、归约序列、聚类、归纳失败模式。

---

## 目录结构

```
.
├── taxonomy.py        # 行为标签定义 + LLM 分类器 + 动态扩展
├── judge.py           # Module 1（行为分类）+ Module 2（有效性判断）
├── attribution.py     # Module 3：复合标签 + 序列归约
├── pipeline.py        # 四模块主流水线 + 聚类后失败模式解释
├── run_analysis.py    # 命令行入口
└── visualize.py       # 可视化报告生成
```

---

## 快速开始

```bash
pip install openai scikit-learn numpy matplotlib

export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://..."   # 可选
export JUDGE_MODEL="gpt-4o"            # 可选，默认 gpt-4o

python run_analysis.py [traj_dir] [output_dir] [n_clusters]
```

| 参数 | 默认值 |
|------|--------|
| `traj_dir` | `data/trajs`（递归搜索 `*.traj.json`） |
| `output_dir` | `output` |
| `n_clusters` | `3` |

**输出：**
```
output/
├── taxonomy.json
├── failure_report.json
└── figures/
    ├── overview_dashboard.png
    └── step_timelines.png
```

---

## 完整数据流

```
*.traj.json
   ↓  extract_pairs()
每个步骤 (action_text, obs_text)
   ↓  [LLM 调用 1] ACTION_REGISTRY.classify_action()     ← taxonomy.py
   action_label
   ↓  [LLM 调用 2] judge_validity()                      ← judge.py
   validity
   ↓  make_composite_label()                             ← attribution.py
   composite_label  ("VALID-EDIT" / "INVALID-INSPECT" / ...)
   ↓  reduce_sequence()
   reduced_sequence → failure_pattern
   ↓  sequence_to_embedding()                            ← pipeline.py
   embedding（词袋 + 位置加权，L2 归一化）
   ↓  KMeans
   cluster_id
   ↓  [LLM 调用 3] interpret_cluster()                   ← pipeline.py
   mode_name + description + root_cause
   ↓  build_report()
   failure_report.json
```

---

## LLM 调用说明

系统共有三次 LLM 调用，均使用 OpenAI 兼容接口，模型统一从 `JUDGE_MODEL` 环境变量读取。

---

### 调用 1 — 行为分类（每步一次）

**位置：** `taxonomy.py` → `ACTION_REGISTRY.classify_action()`

**触发：** pipeline 对每个步骤调用一次，独立，不依赖历史。

**输入：**
```
[user]
你是分析 AI Agent 推理轨迹的分类器。

## 分类规则
- 以步骤的「主要意图」为准，bash 命令类型优先于 THOUGHT 文本
- 按决策树顺序逐项判断，取第一个匹配

## 标签定义
[SUBMIT]
  定义：步骤的主要意图是提交最终解决方案...
  触发信号：bash 包含 git commit、COMPLETE_TASK_AND_SUBMIT...
  排除条件：仅查看变更的 git diff → INSPECT...

[REVERT] ...
[INSPECT] ...
[EDIT] ...
[VERIFY] ...
[DIAGNOSE] ...
[PLAN] ...
[HALLUCINATE] ...
[UNKNOWN] ...
（标签定义从 ACTION_REGISTRY 动态生成，新增标签立即生效）

## 当前步骤
{action_text[:3000]}

## 输出（严格 JSON，不加任何 markdown 或说明）
{"action_label": "标签名"}
```

**输出：**
```json
{"action_label": "EDIT"}
```

**失败回退：** 返回 `"UNKNOWN"`，不中断流水线。

---

### 调用 2 — 有效性判断（每步一次）

**位置：** `judge.py` → `judge_validity()`

**触发：** 紧接调用 1 之后，接收 action_label，加入历史上下文。

**输入：**
```
[user]
你是评估 AI Agent 推理轨迹的 Judge Model。

## 任务目标
{task_description}

## 当前步骤类型
[EDIT]：步骤的主要意图是写入或修改持久状态...
排除条件：仅读取并打印的 python 片段 → INSPECT...

## 历史上下文
（最近 ceil(total_steps × 0.5) 步，格式如下）
Step 1 [INSPECT / VALID]
  Action: nl -ba astropy/units/core.py | sed -n '1700,1735p'
  Observation: 1700  class UnrecognizedUnit(Unit): ...

Step 2 [DIAGNOSE / VALID]
  Action: THOUGHT: The failure comes from __eq__ calling Unit(other)...
  Observation: (无 bash)
...

## 当前步骤（Step N）
{action_text[:3000]}

## 判断标准
VALID   — 命令执行成功（returncode=0）、文件修改按预期写入、无新错误引入
INVALID — 命令执行失败、内容与预期不符、引入新的语法或逻辑错误
注意：操作方向是否正确不在判断范围，只看执行层面是否成功

## 输出（严格 JSON，不加任何 markdown 或说明）
{"validity": "VALID 或 INVALID"}
```

**输出：**
```json
{"validity": "INVALID"}
```

**失败回退：** 返回 `"VALID"`，不中断流水线。

---

### 调用 3 — 聚类失败模式归纳（每个 cluster 一次）

**位置：** `pipeline.py` → `interpret_cluster()`

**触发：** KMeans 聚类完成后，对每个 cluster 调用一次。

**输入：**
```
[system]
你是分析 AI Agent 推理轨迹失败模式的专家。
给定一组同属一个聚类的轨迹，归纳它们共同的失败模式。

输出格式（严格 JSON，不加任何 markdown）：
{
  "mode_name": "简短的模式名称（中文，5-10字）",
  "description": "一段话描述这个聚类的共同失败特征（50-100字）",
  "root_cause": "推断的根本原因（20-40字）"
}

[user]
聚类 0 包含 12 条轨迹。代表性失败模式：
  - VALID-INSPECT → INVALID-EDIT → VALID-INSPECT → INVALID-EDIT → VALID-SUBMIT
  - VALID-INSPECT → INVALID-EDIT → INVALID-EDIT → VALID-SUBMIT

各轨迹的步骤序列（最多 5 条）：
[astropy__astropy-12345]
  完整序列: VALID-INSPECT → VALID-DIAGNOSE → INVALID-EDIT → VALID-INSPECT → VALID-EDIT → VALID-SUBMIT
  归约序列: VALID-INSPECT → VALID-DIAGNOSE → INVALID-EDIT → VALID-INSPECT → VALID-EDIT → VALID-SUBMIT
  INVALID步骤(1个): Step3:EDIT
...
```

**输出：**
```json
{
  "mode_name": "反复修改型",
  "description": "agent 在同一文件位置多次尝试修改，每次 EDIT 后需要再次 INSPECT 验证，说明对修改目标的理解不够准确。",
  "root_cause": "对目标代码结构缺乏精确理解，导致多次试错"
}
```

**失败回退：** 以最高频 `failure_pattern` 字符串作为 `description`，不中断流水线。

---

### 调用 4 — 标签扩展归纳（按需，每次扩展一次）

**位置：** `taxonomy.py` → `ACTION_REGISTRY.expand()`

**触发：** UNKNOWN 占比 > 5% 时手动调用。

**输入：**
```
[system]
你是专门设计 AI Agent 行为分类体系的专家。
分析一批 UNKNOWN 步骤，归纳共同模式，为每个模式提议新标签。
原则：互斥、可观测、最小化（同一模式至少出现 2 次）。
若 UNKNOWN 步骤本质上是现有标签的模糊情形，返回空数组。

输出（严格 JSON 数组，不加 markdown）：
[{"name": "...", "definition": "...", "primary_cue": "...",
  "exclusion": "...", "examples": [...], "regex_hints": [...],
  "covers_steps": [...], "llm_reasoning": "..."}]

[user]
现有标签：
  - SUBMIT
  - REVERT
  - INSPECT
  - EDIT
  - VERIFY
  - DIAGNOSE
  - PLAN
  - HALLUCINATE

12 个 UNKNOWN 步骤：
[Step 1] task=astropy__astropy-12345, idx=7
  内容: THOUGHT: Let me check the test output again...（仅 THOUGHT，无 bash）
  结果: （无 bash）
...
```

**输出：**
```json
[{
  "name": "REFLECT",
  "definition": "无 bash，THOUGHT 对刚刚执行的操作进行总结性复盘，既非归因也非规划",
  "primary_cue": "无 bash，THOUGHT 包含 'as expected'、'this confirms'、'so the result is'",
  "exclusion": "向后归因根本原因 → DIAGNOSE；向前制定下一步 → PLAN",
  "examples": ["THOUGHT: The test passed as expected, confirming the fix works."],
  "regex_hints": ["as expected|this confirms|so the result is"],
  "covers_steps": [1, 4, 7],
  "llm_reasoning": "这三步都是对刚完成操作的总结性陈述，既不归因也不规划"
}]
```

---

## 模块说明

### `taxonomy.py` — 行为标签体系

整个框架的唯一真相来源，包含三个职责：

**① 标签定义**

9 个互斥标签，分类依据为主要意图，bash 优先于 THOUGHT：

| 标签 | 含义 |
|------|------|
| `SUBMIT` | 提交最终解决方案，终结任务 |
| `INSPECT` | 只读操作，收集信息 |
| `EDIT` | 写入或修改文件系统 |
| `VERIFY` | 执行测试或编译 |
| `DIAGNOSE` | 无 bash，THOUGHT 识别根本原因 |
| `PLAN` | 无 bash，THOUGHT 制定行动计划 |
| `REVERT` | 撤销被明确承认为错误的先前修改 |
| `HALLUCINATE` | 对未观测内容作出具体事实断言 |
| `UNKNOWN` | 审计标志，目标占比 < 5% |

**② LLM 分类（唯一生产入口）**

```python
from taxonomy import ACTION_REGISTRY
from judge import make_client

client = make_client()
label = ACTION_REGISTRY.classify_action(step_text, client)  # → "EDIT"
```

prompt 每次从注册表动态生成，`register()` 新增标签后立即生效。

**③ 动态扩展**

```python
# UNKNOWN 占比 > 5% 时运行
ACTION_REGISTRY.expand(
    report_path = "output/failure_report.json",
    client      = client,
    save_path   = "taxonomy_labels.json",  # 持久化
    interactive = True,                    # False = 自动接受（测试用）
)
```

扩展流程：提取 UNKNOWN 步骤 → LLM 归纳候选 → 人工审阅（y/n/e） → `register()` → `save()`。

**持久化：**

```python
ACTION_REGISTRY.load("taxonomy_labels.json")   # 启动时恢复扩展标签
ACTION_REGISTRY.save("taxonomy_labels.json")   # 扩展后持久化
```

---

### `judge.py` — 行为分类 + 有效性判断

`call_judge()` 是 pipeline 调用的组合入口，内部依次执行调用 1 和调用 2。

```python
from judge import call_judge, make_client

result = call_judge(
    client            = make_client(),
    step_idx          = 3,
    current_step_text = a_text,
    all_pairs         = all_pairs,   # [(action_text, obs_text), ...]
    task_description  = "Fix the bug in...",
)
result.action_label   # "EDIT"
result.validity       # "VALID" 或 "INVALID"
result.is_valid       # True / False
```

---

### `attribution.py` — 复合标签 + 序列归约

步骤级别只保留 `action_label × validity` 两个维度，不做错误归因。

```python
from attribution import make_composite_label, reduce_sequence, sequence_to_pattern

make_composite_label("INVALID", "EDIT")
# → "INVALID-EDIT"

reduce_sequence(["VALID-INSPECT","VALID-INSPECT","INVALID-EDIT","INVALID-EDIT","VALID-SUBMIT"])
# → ["VALID-INSPECT", "INVALID-EDIT", "VALID-SUBMIT"]

sequence_to_pattern(["VALID-INSPECT", "INVALID-EDIT", "VALID-SUBMIT"])
# → "VALID-INSPECT → INVALID-EDIT → VALID-SUBMIT"
```

---

### `pipeline.py` — 四模块主流水线

```python
from pipeline import run_pipeline

report = run_pipeline(
    traj_dir    = "data/trajs",
    output_path = "output/failure_report.json",
    n_clusters  = 3,
)
```

**StepRecord 结构：**

```python
@dataclass
class StepRecord:
    step_idx: int
    raw_content: str      # action_text，截断 500 字符
    observation: str      # obs_text，截断 300 字符
    action_label: str     # 调用 1 输出
    validity: str         # 调用 2 输出："VALID" | "INVALID"
    composite_label: str  # "{validity}-{action_label}"
```

**failure_report.json 结构（cluster 部分）：**

```json
"failure_modes": {
  "cluster_0": {
    "mode_name": "反复修改型",
    "description": "agent 在同一位置多次尝试修改...",
    "root_cause": "对目标代码结构缺乏精确理解",
    "trajectory_count": 12,
    "representative_pattern": "VALID-INSPECT → INVALID-EDIT → ...",
    "action_label_dist": {"EDIT": 18, "INSPECT": 14, ...},
    "validity_dist": {"VALID": 28, "INVALID": 9},
    "invalid_composite_dist": {"INVALID-EDIT": 7, "INVALID-VERIFY": 2},
    "task_ids": ["astropy__astropy-12345", ...]
  }
}
```

---

### `visualize.py` — 可视化报告

```bash
python visualize.py output/failure_report.json output/figures
```

**图 1 — overview_dashboard.png（四格）：**

| 位置 | 内容 |
|------|------|
| 左上 | 行为类型 × 有效性堆叠柱状图 |
| 右上 | 聚类失败模式卡片（调用 3 的 mode_name + root_cause） |
| 左下 | Top 10 失败模式频次（归约序列） |
| 右下 | INVALID 步骤复合标签分布 |

**图 2 — step_timelines.png：** 每行一条轨迹，绿点 = VALID，红点 = INVALID，标注行为标签缩写。

---

## 设计原则

**步骤级别只有两个维度**：`action_label`（行为）× `validity`（结果）。不在步骤上做错误归因，聚类后由 LLM 在集群级别自由归纳，避免过早的确定性推断。

**LLM prompt 动态生成**：`classify_action()` 的 prompt 每次从注册表读取，`register()` 新增标签无需重启即生效。

**标签体系可迭代**：`UNKNOWN` 占比超过 5% 时调用 `ACTION_REGISTRY.expand()`，新标签通过 `save()` / `load()` 持久化，无需修改源码。

**降级保证不中断**：调用 1 失败回退 `UNKNOWN`，调用 2 失败回退 `VALID`，调用 3 失败回退最高频 pattern 字符串，调用 4 失败返回空列表。
