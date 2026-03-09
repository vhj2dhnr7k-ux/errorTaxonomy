"""
visualize.py — 可视化
======================
读取 pipeline.py 产出的 failure_report.json，生成两张图：

  图 1 overview_dashboard.png — 四格总览仪表盘
        ┌─────────────────┬─────────────────┐
        │ 行为类型×有效性  │  聚类失败模式   │
        │  (堆叠柱状图)   │  (LLM 归纳描述) │
        ├─────────────────┼─────────────────┤
        │  失败模式频次   │  INVALID 步骤   │
        │  (水平条形图)   │  复合标签分布   │
        └─────────────────┴─────────────────┘

  图 2 step_timelines.png — 每条轨迹的步骤时间轴
        每行一条轨迹，每个点代表一步：
          绿色 = VALID，红色 = INVALID
          点上标注行为标签缩写
"""

from __future__ import annotations
import json
import sys
import pathlib
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec


# ── 颜色配置 ──────────────────────────────────────────────────────────────────

VALIDITY_COLOR = {"VALID": "#27ae60", "INVALID": "#e74c3c"}

ACTION_COLOR = {
    "SUBMIT":      "#2c3e50",
    "REVERT":      "#e67e22",
    "INSPECT":     "#3498db",
    "EDIT":        "#9b59b6",
    "VERIFY":      "#1abc9c",
    "DIAGNOSE":    "#f39c12",
    "PLAN":        "#7f8c8d",
    "HALLUCINATE": "#c0392b",
    "UNKNOWN":     "#bdc3c7",
}

CLUSTER_COLORS = ["#3498db", "#e67e22", "#27ae60", "#9b59b6",
                  "#e74c3c", "#1abc9c", "#f39c12", "#2c3e50"]


# ── 数据加载 ──────────────────────────────────────────────────────────────────

def load_report(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── 图 1 四格仪表盘 ───────────────────────────────────────────────────────────

def plot_action_validity(ax, report: dict):
    """行为类型 × 有效性 堆叠柱状图。"""
    all_steps = [s for t in report["trajectories"] for s in t["steps"]]
    valid_cnt   = Counter(s["action_label"] for s in all_steps if s["validity"] == "VALID")
    invalid_cnt = Counter(s["action_label"] for s in all_steps if s["validity"] == "INVALID")

    actions = sorted(set(list(valid_cnt) + list(invalid_cnt)))
    v_vals  = [valid_cnt.get(a, 0)   for a in actions]
    i_vals  = [invalid_cnt.get(a, 0) for a in actions]
    x = np.arange(len(actions))

    ax.bar(x, v_vals, color=VALIDITY_COLOR["VALID"],   label="VALID",   alpha=0.85)
    ax.bar(x, i_vals, bottom=v_vals,
           color=VALIDITY_COLOR["INVALID"], label="INVALID", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(actions, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Steps")
    ax.set_title("Action Label × Validity")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)


def plot_cluster_interpretations(ax, report: dict):
    """
    聚类失败模式文字卡片。
    展示每个 cluster 的 mode_name + root_cause（LLM 归纳结果）。
    """
    modes = report.get("failure_modes", {})
    ax.axis("off")
    ax.set_title("Cluster Failure Mode Interpretations (LLM)", pad=10)

    if not modes:
        ax.text(0.5, 0.5, "No clusters", ha="center", va="center",
                transform=ax.transAxes, fontsize=10)
        return

    n = len(modes)
    row_h = 1.0 / (n + 1)

    for i, (key, info) in enumerate(sorted(modes.items())):
        cid    = key.split("_")[1]
        color  = CLUSTER_COLORS[int(cid) % len(CLUSTER_COLORS)]
        y      = 1.0 - (i + 0.7) * row_h

        # 彩色圆点 + cluster 编号
        ax.plot(0.03, y, "o", color=color, markersize=10,
                transform=ax.transAxes, clip_on=False)
        ax.text(0.09, y + 0.015,
                f"Cluster {cid} · {info.get('mode_name','—')}  "
                f"({info.get('trajectory_count',0)} trajs)",
                transform=ax.transAxes, fontsize=8, fontweight="bold",
                va="center", color="#2c3e50")

        root = info.get("root_cause", "")
        if root:
            ax.text(0.09, y - 0.020, root,
                    transform=ax.transAxes, fontsize=7,
                    va="center", color="#7f8c8d",
                    wrap=True)


def plot_failure_patterns(ax, report: dict):
    """失败模式频次水平条形图（归约序列）。"""
    pattern_counts = Counter(
        t["failure_pattern"] for t in report["trajectories"]
    )
    items = pattern_counts.most_common(10)
    if not items:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return

    patterns = [p for p, _ in items]
    counts   = [c for _, c in items]
    disp_labels = [(p[:65] + "…" if len(p) > 65 else p) for p in patterns]
    y = np.arange(len(patterns))

    ax.barh(y, counts, color="#3498db", alpha=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(disp_labels, fontsize=6)
    ax.set_xlabel("Frequency")
    ax.set_title("Top Failure Patterns (Reduced Sequences)")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)


def plot_invalid_composite(ax, report: dict):
    """INVALID 步骤的复合标签分布（横向条形图）。"""
    all_steps = [s for t in report["trajectories"] for s in t["steps"]]
    invalid_steps = [s for s in all_steps if s["validity"] == "INVALID"]

    if not invalid_steps:
        ax.text(0.5, 0.5, "No INVALID steps", ha="center", va="center",
                transform=ax.transAxes)
        ax.set_title("INVALID Step Distribution")
        return

    cnt   = Counter(s["composite_label"] for s in invalid_steps)
    items = cnt.most_common(10)
    labels = [k for k, _ in items]
    vals   = [v for _, v in items]
    y = np.arange(len(labels))

    # 颜色按 action_label
    colors = []
    for lbl in labels:
        action = lbl.split("-", 1)[1] if "-" in lbl else lbl
        colors.append(ACTION_COLOR.get(action, "#bdc3c7"))

    ax.barh(y, vals, color=colors, alpha=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Count")
    ax.set_title("INVALID Steps by Composite Label")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)


def generate_overview(report: dict, out_path: str):
    fig = plt.figure(figsize=(16, 11))
    fig.suptitle(
        "Trajectory Failure Mode Analysis — Overview",
        fontsize=13, fontweight="bold", y=0.99,
    )
    gs = GridSpec(2, 2, figure=fig, hspace=0.52, wspace=0.38)

    plot_action_validity(fig.add_subplot(gs[0, 0]), report)
    plot_cluster_interpretations(fig.add_subplot(gs[0, 1]), report)
    plot_failure_patterns(fig.add_subplot(gs[1, 0]), report)
    plot_invalid_composite(fig.add_subplot(gs[1, 1]), report)

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── 图 2 步骤时间轴 ───────────────────────────────────────────────────────────

def plot_single_timeline(ax, traj: dict):
    steps   = traj["steps"]
    x_vals  = [s["step_idx"] for s in steps]
    colors  = [VALIDITY_COLOR.get(s["validity"], "#bdc3c7") for s in steps]
    y_vals  = [1.0] * len(steps)

    if len(x_vals) > 1:
        ax.plot(x_vals, y_vals, color="#bdc3c7", linewidth=1.2,
                linestyle="--", zorder=2)

    ax.scatter(x_vals, y_vals, c=colors, s=180, zorder=3,
               edgecolors="white", linewidths=1.2)

    for s, xi in zip(steps, x_vals):
        abbr = s["action_label"][:3]
        ax.text(xi, 1.10, abbr, ha="center", va="bottom",
                fontsize=6.5, color="#2c3e50")
        if s["validity"] == "INVALID":
            ax.text(xi, 0.88, s["action_label"][:6], ha="center", va="top",
                    fontsize=5.5, color="#e74c3c")

    ax.set_xlim(min(x_vals) - 0.8, max(x_vals) + 0.8)
    ax.set_ylim(0.6, 1.35)
    ax.set_yticks([])
    ax.set_xlabel("Step", fontsize=8)

    # 标题带上 cluster 的模式名（若有）
    cluster_id = traj.get("cluster_id", -1)
    ax.set_title(
        f"{traj['task_id']}  (Cluster {cluster_id})",
        fontsize=8, loc="left",
    )

    valid_p   = mpatches.Patch(color=VALIDITY_COLOR["VALID"],   label="VALID")
    invalid_p = mpatches.Patch(color=VALIDITY_COLOR["INVALID"], label="INVALID")
    ax.legend(handles=[valid_p, invalid_p], fontsize=7,
              loc="lower right", framealpha=0.7)
    ax.grid(axis="x", alpha=0.25)


def generate_timelines(report: dict, out_path: str):
    trajs = report["trajectories"]
    n = len(trajs)
    if n == 0:
        return

    row_h = max(2.2, 9.0 / n)
    fig, axes = plt.subplots(n, 1, figsize=(14, row_h * n))
    if n == 1:
        axes = [axes]

    fig.suptitle("Step-Level Validity Timelines", fontsize=12,
                 fontweight="bold", y=1.01)

    for ax, traj in zip(axes, trajs):
        plot_single_timeline(ax, traj)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── 入口 ──────────────────────────────────────────────────────────────────────

def generate_all(report_path: str, output_dir: str):
    report = load_report(report_path)
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("\nGenerating visualizations...")
    generate_overview(report, str(pathlib.Path(output_dir) / "overview_dashboard.png"))
    generate_timelines(report, str(pathlib.Path(output_dir) / "step_timelines.png"))


if __name__ == "__main__":
    rpath = sys.argv[1] if len(sys.argv) > 1 else "output/failure_report.json"
    odir  = sys.argv[2] if len(sys.argv) > 2 else "output/figures"
    generate_all(rpath, odir)
