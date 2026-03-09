"""
pipeline.py — 四模块流水线主体
================================

Module 1   ACTION_REGISTRY.classify_action() → action_label（并行，每步独立）
Module 2   judge_validity()                  → validity（顺序，需历史上下文）
Module 3   attribution: composite_label + reduce_sequence()
Module 4   sequence_to_embedding() + KMeans + interpret_clusters()

并行 + 断点续跑
----------------
每条轨迹完成后立即写入 output/records/{task_id}.json（checkpoint）。
重跑时自动跳过已有 checkpoint 的轨迹，从断点继续。
聚类和失败模式解释在所有轨迹完成后统一执行。

入口：run_pipeline(traj_dir, output_path, n_clusters, ...)
"""

from __future__ import annotations
import json
import re
import pathlib
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
from sklearn.cluster import KMeans
from openai import OpenAI

from taxonomy import ACTION_REGISTRY
from judge import JudgeResult, classify_action, judge_validity, make_client
from attribution import make_composite_label, reduce_sequence, sequence_to_pattern

# 打印锁，防止并行时输出混乱
_print_lock = threading.Lock()

def _log(*args, **kwargs):
    with _print_lock:
        print(*args, **kwargs)


# ═══════════════════════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class StepRecord:
    step_idx: int
    raw_content: str      # aₜ，截断 500 字符
    observation: str      # 紧随的 user 消息，截断 300 字符
    action_label: str     # Module 1 输出
    validity: str         # Module 2 输出："VALID" | "INVALID"
    composite_label: str  # "{validity}-{action_label}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrajectoryRecord:
    task_id: str
    steps: list[StepRecord]     = field(default_factory=list)
    label_sequence: list[str]   = field(default_factory=list)  # 完整复合标签序列
    reduced_sequence: list[str] = field(default_factory=list)  # 归约后序列
    failure_pattern: str        = ""                           # 可读模式字符串
    embedding: list[float]      = field(default_factory=list)
    cluster_id: int             = -1

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("embedding", None)
        return d


# ═══════════════════════════════════════════════════════════════════════════════
# Checkpoint：逐轨迹持久化
# ═══════════════════════════════════════════════════════════════════════════════

def _checkpoint_path(records_dir: pathlib.Path, task_id: str) -> pathlib.Path:
    """task_id 可能含路径分隔符，做 slug 处理。"""
    slug = re.sub(r"[^\w\-]", "_", task_id)
    return records_dir / f"{slug}.json"


def _save_checkpoint(record: TrajectoryRecord, records_dir: pathlib.Path):
    """轨迹完成后立即写入 checkpoint，包含 embedding 以便 resume 后聚类。"""
    records_dir.mkdir(parents=True, exist_ok=True)
    p = _checkpoint_path(records_dir, record.task_id)
    data = asdict(record)   # 保留 embedding
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    _log(f"  [ckpt] saved → {p.name}")


def _load_checkpoint(p: pathlib.Path) -> TrajectoryRecord:
    """从 checkpoint 文件还原 TrajectoryRecord。"""
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    steps = [StepRecord(**s) for s in d.get("steps", [])]
    return TrajectoryRecord(
        task_id          = d["task_id"],
        steps            = steps,
        label_sequence   = d.get("label_sequence", []),
        reduced_sequence = d.get("reduced_sequence", []),
        failure_pattern  = d.get("failure_pattern", ""),
        embedding        = d.get("embedding", []),
        cluster_id       = d.get("cluster_id", -1),
    )


def _load_all_checkpoints(records_dir: pathlib.Path) -> dict[str, TrajectoryRecord]:
    """加载目录下所有 checkpoint，返回 {task_id: record}。"""
    result = {}
    if not records_dir.exists():
        return result
    for p in records_dir.glob("*.json"):
        try:
            rec = _load_checkpoint(p)
            result[rec.task_id] = rec
        except Exception as e:
            _log(f"  [ckpt warn] failed to load {p.name}: {e}")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 轨迹解析
# ═══════════════════════════════════════════════════════════════════════════════

def extract_task_description(messages: list[dict]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content", "")
            m = re.search(r"<pr_description>(.*?)</pr_description>",
                          content, re.DOTALL)
            if m:
                return m.group(1).strip()[:600]
            return content[:400].strip()
    return "Software engineering task"


def extract_pairs(messages: list[dict]) -> list[tuple[str, str]]:
    """提取 (assistant_text, observation_text) 对列表。"""
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(messages):
        msg = messages[i]
        if msg.get("role") == "assistant":
            a_text = msg.get("content", "")
            obs = ""
            if i + 1 < len(messages) and messages[i+1].get("role") == "user":
                obs = messages[i+1].get("content", "")
                i += 2
            else:
                i += 1
            pairs.append((a_text, obs))
        else:
            i += 1
    return pairs


# ═══════════════════════════════════════════════════════════════════════════════
# Module 4: 嵌入与聚类
# ═══════════════════════════════════════════════════════════════════════════════

_VALIDITY_VOCAB = ["VALID", "INVALID"]
_ACTION_VOCAB   = ACTION_REGISTRY.names
_DIM            = len(_VALIDITY_VOCAB) + len(_ACTION_VOCAB)


def _onehot(composite_label: str) -> np.ndarray:
    parts    = composite_label.split("-", 1)
    validity = parts[0] if len(parts) == 2 else "VALID"
    action   = parts[1] if len(parts) == 2 else parts[0]
    v_idx = _VALIDITY_VOCAB.index(validity) if validity in _VALIDITY_VOCAB else 0
    a_idx = _ACTION_VOCAB.index(action) if action in _ACTION_VOCAB else len(_ACTION_VOCAB) - 1
    vec = np.zeros(_DIM)
    vec[v_idx] = 1.0
    vec[len(_VALIDITY_VOCAB) + a_idx] = 1.0
    return vec


def sequence_to_embedding(reduced_seq: list[str]) -> np.ndarray:
    """词袋频次 + 位置加权（1/(i+1)），各自 L2 归一化后拼接。"""
    bag = np.zeros(_DIM)
    pos = np.zeros(_DIM)
    for i, lbl in enumerate(reduced_seq):
        v = _onehot(lbl)
        bag += v
        pos += v / (i + 1)
    bag /= (np.linalg.norm(bag) + 1e-8)
    pos /= (np.linalg.norm(pos)  + 1e-8)
    return np.concatenate([bag, pos])


def cluster_records(records: list[TrajectoryRecord],
                    n_clusters: int) -> list[TrajectoryRecord]:
    if not records:
        return records
    n = min(n_clusters, len(records))
    emb = np.array([r.embedding for r in records])
    if n <= 1:
        for r in records:
            r.cluster_id = 0
        return records
    km = KMeans(n_clusters=n, random_state=42, n_init=10)
    for r, lbl in zip(records, km.fit_predict(emb)):
        r.cluster_id = int(lbl)
    return records


# ═══════════════════════════════════════════════════════════════════════════════
# 聚类后语义解释（集群级别失败模式归纳）
# ═══════════════════════════════════════════════════════════════════════════════

_INTERPRET_SYSTEM = """你是分析 AI Agent 推理轨迹失败模式的专家。
给定一组同属一个聚类的轨迹，归纳它们共同的失败模式。

输出格式（严格 JSON，不加任何 markdown）：
{
  "mode_name": "简短的模式名称（中文，5-10字）",
  "description": "一段话描述这个聚类的共同失败特征（50-100字）",
  "root_cause": "推断的根本原因（20-40字）"
}"""


def interpret_cluster(
    cluster_id: int,
    records: list[TrajectoryRecord],
    client: OpenAI,
    model: str | None = None,
) -> dict:
    """
    对单个 cluster 调用 LLM，归纳失败模式的语义描述。
    这是错误归因发生的正确时机——看完整的轨迹序列模式，而非单个步骤。
    """
    import os, re as _re
    resolved_model = model or os.environ.get("JUDGE_MODEL", "gpt-4o")

    # 取最多 5 条代表性轨迹（failure_pattern 最有代表性的）
    pattern_counts = Counter(r.failure_pattern for r in records)
    rep_patterns   = [p for p, _ in pattern_counts.most_common(3)]

    # 构造 prompt
    lines = [f"聚类 {cluster_id} 包含 {len(records)} 条轨迹。\n代表性失败模式："]
    for p in rep_patterns:
        lines.append(f"  - {p}")
    lines.append("\n各轨迹的步骤序列（完整）：")
    for r in records[:5]:
        invalid_steps = [s for s in r.steps if s.validity == "INVALID"]
        lines.append(f"\n[{r.task_id}]")
        lines.append(f"  完整序列: {' → '.join(r.label_sequence)}")
        lines.append(f"  归约序列: {r.failure_pattern}")
        if invalid_steps:
            lines.append(f"  INVALID步骤({len(invalid_steps)}个): " +
                         ", ".join(f"Step{s.step_idx}:{s.action_label}" for s in invalid_steps))

    prompt = "\n".join(lines)

    try:
        resp = client.chat.completions.create(
            model=resolved_model,
            max_tokens=200,
            messages=[
                {"role": "system", "content": _INTERPRET_SYSTEM},
                {"role": "user",   "content": prompt},
            ],
        )
        raw   = resp.choices[0].message.content.strip()
        clean = _re.sub(r"```(?:json)?\s*|```", "", raw).strip()
        parsed = json.loads(clean)
        return {
            "mode_name":   parsed.get("mode_name",   f"模式{cluster_id}"),
            "description": parsed.get("description", ""),
            "root_cause":  parsed.get("root_cause",  ""),
        }
    except Exception as e:
        print(f"  [interpret warn] cluster {cluster_id}: {e}")
        # 降级：用最高频 failure_pattern 作为描述
        top_pattern = pattern_counts.most_common(1)[0][0] if pattern_counts else ""
        return {
            "mode_name":   f"模式{cluster_id}",
            "description": top_pattern,
            "root_cause":  "",
        }


def interpret_clusters(
    records: list[TrajectoryRecord],
    client: OpenAI,
    model: str | None = None,
    max_workers: int = 4,
) -> dict[int, dict]:
    """各 cluster 并行归纳失败模式。"""
    groups: dict[int, list[TrajectoryRecord]] = {}
    for r in records:
        groups.setdefault(r.cluster_id, []).append(r)

    interpretations: dict[int, dict] = {}

    def _run(cid: int, grp: list) -> tuple[int, dict]:
        _log(f"  [interpret] cluster {cid} ({len(grp)} trajectories)…")
        result = interpret_cluster(cid, grp, client, model)
        _log(f"    → {result['mode_name']}: {result['root_cause']}")
        return cid, result

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run, cid, grp) for cid, grp in sorted(groups.items())]
        for fut in as_completed(futures):
            cid, result = fut.result()
            interpretations[cid] = result

    return interpretations


# ═══════════════════════════════════════════════════════════════════════════════
# 核心流水线
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_trajectory(
    traj_data: dict,
    task_id: str,
    client: OpenAI,
    model: str | None = None,
    max_workers: int = 8,
    records_dir: pathlib.Path | None = None,
) -> TrajectoryRecord:
    record    = TrajectoryRecord(task_id=task_id)
    messages  = traj_data.get("messages", [])
    task_desc = extract_task_description(messages)
    all_pairs = extract_pairs(messages)

    _log(f"\n{'='*62}")
    _log(f"  Task : {task_id}  |  Steps: {len(all_pairs)}")
    _log(f"  Goal : {task_desc[:80]}…")
    _log(f"{'='*62}")

    # ── Module 1：所有步骤并行分类 ─────────────────────────────────────────
    # M1 不依赖历史，可以完全并行
    m1_results: dict[int, str] = {}  # step_idx → action_label

    def _run_m1(step_idx: int, a_text: str) -> tuple[int, str]:
        label = ACTION_REGISTRY.classify_action(a_text, client, model=model)
        return step_idx, label

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_run_m1, i + 1, a_text): i + 1
            for i, (a_text, _) in enumerate(all_pairs)
        }
        for fut in as_completed(futures):
            idx, label = fut.result()
            m1_results[idx] = label
            _log(f"  [M1] Step {idx:>2}: {label}")

    # ── Module 2：顺序判断有效性（需要历史上下文，不能并行）────────────────
    for i, (a_text, obs_text) in enumerate(all_pairs):
        step_idx     = i + 1
        action_label = m1_results[step_idx]

        result = judge_validity(
            client            = client,
            step_idx          = step_idx,
            action_label      = action_label,
            current_step_text = a_text,
            all_pairs         = all_pairs,
            task_description  = task_desc,
            model             = model,
        )
        composite = make_composite_label(result.validity, result.action_label)
        _log(f"  [M2] Step {step_idx:>2}: {action_label} → {result.validity}  ({composite})")

        record.steps.append(StepRecord(
            step_idx        = step_idx,
            raw_content     = a_text[:500],
            observation     = obs_text[:300],
            action_label    = result.action_label,
            validity        = result.validity,
            composite_label = composite,
        ))

    # ── Module 3: 序列归约 ─────────────────────────────────────────────────
    record.label_sequence   = [s.composite_label for s in record.steps]
    record.reduced_sequence = reduce_sequence(record.label_sequence)
    record.failure_pattern  = sequence_to_pattern(record.reduced_sequence)

    # ── Module 4: 嵌入 ─────────────────────────────────────────────────────
    record.embedding = sequence_to_embedding(record.reduced_sequence).tolist()

    _log(f"\n  [M3] Reduced : {record.failure_pattern}")

    if records_dir is not None:
        _save_checkpoint(record, records_dir)

    return record


# ═══════════════════════════════════════════════════════════════════════════════
# 报告
# ═══════════════════════════════════════════════════════════════════════════════

def build_report(
    records: list[TrajectoryRecord],
    interpretations: dict[int, dict],
) -> dict:
    all_steps = [s for r in records for s in r.steps]

    groups: dict[int, list[TrajectoryRecord]] = {}
    for r in records:
        groups.setdefault(r.cluster_id, []).append(r)

    failure_modes = {}
    for cid, grp in sorted(groups.items()):
        grp_steps   = [s for r in grp for s in r.steps]
        rep_pattern = Counter(r.failure_pattern for r in grp).most_common(1)[0][0]
        interp      = interpretations.get(cid, {})
        failure_modes[f"cluster_{cid}"] = {
            "mode_name":              interp.get("mode_name", f"模式{cid}"),
            "description":            interp.get("description", ""),
            "root_cause":             interp.get("root_cause", ""),
            "trajectory_count":       len(grp),
            "representative_pattern": rep_pattern,
            "action_label_dist":      dict(Counter(s.action_label for s in grp_steps)),
            "validity_dist":          dict(Counter(s.validity for s in grp_steps)),
            "invalid_composite_dist": dict(Counter(
                s.composite_label for s in grp_steps if s.validity == "INVALID"
            )),
            "task_ids": [r.task_id for r in grp],
        }

    return {
        "summary": {
            "trajectory_count":  len(records),
            "step_count":        len(all_steps),
            "validity_dist":     dict(Counter(s.validity     for s in all_steps)),
            "action_label_dist": dict(Counter(s.action_label for s in all_steps)),
            "composite_dist":    dict(Counter(s.composite_label for s in all_steps)),
        },
        "failure_modes": failure_modes,
        "trajectories":  [r.to_dict() for r in records],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    traj_dir: str,
    output_path: str,
    n_clusters: int = 3,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    max_traj_workers: int = 4,
    max_step_workers: int = 8,
) -> Optional[dict]:
    """
    max_traj_workers : 轨迹之间的并行度
    max_step_workers : 单条轨迹内 M1 步骤的并行度

    断点续跑：
      每条轨迹完成后立即写入 output/records/{task_id}.json。
      重跑时自动加载已有 checkpoint，跳过已完成的轨迹。
      聚类和解释在所有轨迹完成后统一执行（cluster_id 不持久化）。
    """
    client      = make_client(api_key=api_key, base_url=base_url)
    out_path    = pathlib.Path(output_path)
    records_dir = out_path.parent / "records"

    traj_files = list(pathlib.Path(traj_dir).rglob("*.traj.json"))
    print(f"Found {len(traj_files)} trajectory file(s) under '{traj_dir}'")
    print(f"Parallelism: traj_workers={max_traj_workers}, step_workers={max_step_workers}")

    # ── 加载已有 checkpoint ────────────────────────────────────────────────
    existing = _load_all_checkpoints(records_dir)
    if existing:
        print(f"  [resume] Found {len(existing)} existing checkpoint(s), skipping them.")

    # ── 加载待处理轨迹，跳过已完成 ────────────────────────────────────────
    traj_items: list[tuple[dict, str]] = []
    for tp in traj_files:
        task_id = tp.parent.name
        if task_id in existing:
            print(f"  [skip] {task_id} (already done)")
            continue
        try:
            text = tp.read_text(encoding="utf-8").strip()
            if not text or text == "PLACEHOLDER":
                print(f"  [skip] {tp} (placeholder)")
                continue
            traj_items.append((json.loads(text), task_id))
        except Exception as e:
            print(f"  [load error] {tp}: {e}")

    # ── 并行处理剩余轨迹 ───────────────────────────────────────────────────
    new_records: list[TrajectoryRecord] = []

    def _run_traj(traj_data: dict, task_id: str) -> TrajectoryRecord | None:
        try:
            return analyze_trajectory(
                traj_data, task_id, client,
                model=model,
                max_workers=max_step_workers,
                records_dir=records_dir,
            )
        except Exception:
            import traceback
            with _print_lock:
                traceback.print_exc()
            return None

    if traj_items:
        print(f"\n  Processing {len(traj_items)} new trajectory/trajectories…")
        with ThreadPoolExecutor(max_workers=max_traj_workers) as pool:
            futures = {pool.submit(_run_traj, td, tid): tid for td, tid in traj_items}
            for fut in as_completed(futures):
                result = fut.result()
                if result is not None:
                    new_records.append(result)
    else:
        print("\n  All trajectories already processed, proceeding to clustering…")

    # ── 合并所有记录（checkpoint + 新跑的）────────────────────────────────
    all_records: list[TrajectoryRecord] = list(existing.values()) + new_records
    if not all_records:
        print("No records produced.")
        return None

    # ── Module 4: 聚类（每次重跑都重新聚类，cluster_id 不持久化）──────────
    print(f"\n  Module 4: clustering {len(all_records)} record(s)…")
    all_records = cluster_records(all_records, n_clusters)
    for r in sorted(all_records, key=lambda r: r.cluster_id):
        print(f"  {r.task_id:<40} → Cluster {r.cluster_id}")

    # ── 聚类后并行解释 ─────────────────────────────────────────────────────
    print(f"\n  Interpreting clusters…")
    interpretations = interpret_clusters(all_records, client, model)

    # ── 写出最终报告 ───────────────────────────────────────────────────────
    report = build_report(all_records, interpretations)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n  Report → {output_path}")
    s = report["summary"]
    print(f"  Trajectories={s['trajectory_count']}  Steps={s['step_count']}")
    print(f"  Validity={s['validity_dist']}")
    return report
