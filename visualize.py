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


# ── 图 3 聚类散点图 ───────────────────────────────────────────────────────────

def _load_embeddings(report: dict, records_dir: pathlib.Path | None) -> tuple[np.ndarray, list[dict]] | None:
    """
    从 checkpoint 文件加载 embedding。
    report 的 trajectories 不含 embedding（to_dict 时去掉了），
    需要从 records/*.json 读取。
    """
    if records_dir is None or not records_dir.exists():
        return None

    import re as _re
    trajs_by_id = {t["task_id"]: t for t in report["trajectories"]}
    rows, metas = [], []

    for p in sorted(records_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            tid = d.get("task_id", "")
            emb = d.get("embedding", [])
            if not emb or tid not in trajs_by_id:
                continue
            rows.append(emb)
            traj = trajs_by_id[tid]
            metas.append({
                "task_id":        tid,
                "cluster_id":     traj.get("cluster_id", -1),
                "failure_pattern": traj.get("failure_pattern", ""),
            })
        except Exception:
            pass

    if not rows:
        return None
    return np.array(rows), metas


def plot_cluster_scatter(report: dict, out_path: str, records_dir: pathlib.Path | None = None):
    """
    2D 散点图：每个点 = 一条轨迹，颜色 = cluster。
    先尝试 UMAP，退回 PCA。
    """
    result = _load_embeddings(report, records_dir)
    if result is None:
        print("  [scatter] No embeddings found, skipping.")
        return

    X, metas = result
    n = len(X)

    # 降维
    if n >= 4:
        try:
            import umap as umap_lib
            n_neighbors = min(15, n - 1)
            reducer = umap_lib.UMAP(n_components=2, random_state=42,
                                    n_neighbors=n_neighbors, min_dist=0.1)
            coords = reducer.fit_transform(X)
            method = "UMAP"
        except Exception:
            from sklearn.decomposition import PCA
            coords = PCA(n_components=2, random_state=42).fit_transform(X)
            method = "PCA"
    else:
        from sklearn.decomposition import PCA
        coords = PCA(n_components=min(2, X.shape[1])).fit_transform(X)
        method = "PCA"

    cluster_ids = [m["cluster_id"] for m in metas]
    unique_cids = sorted(set(cluster_ids))

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.suptitle(f"Trajectory Cluster Scatter ({method} projection)",
                 fontsize=12, fontweight="bold")

    # cluster 轮廓（convex hull）
    for cid in unique_cids:
        color = CLUSTER_COLORS[cid % len(CLUSTER_COLORS)]
        idx   = [i for i, m in enumerate(metas) if m["cluster_id"] == cid]
        pts   = coords[idx]

        ax.scatter(pts[:, 0], pts[:, 1], c=color, s=120, alpha=0.85,
                   edgecolors="white", linewidths=0.8, zorder=3,
                   label=f"Cluster {cid}")

        # 标注 task_id（截断）
        for i, meta in enumerate([metas[j] for j in idx]):
            ax.annotate(
                meta["task_id"][:20],
                (pts[i, 0], pts[i, 1]),
                fontsize=5.5, color="#555555",
                xytext=(4, 4), textcoords="offset points",
            )

        # cluster 中心标注 mode_name
        mode_name = ""
        fm = report.get("failure_modes", {}).get(f"cluster_{cid}", {})
        mode_name = fm.get("mode_name", f"Cluster {cid}")
        cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
        ax.text(cx, cy, mode_name, fontsize=8, fontweight="bold",
                color=color, ha="center", va="center",
                bbox=dict(fc="white", ec=color, alpha=0.7, boxstyle="round,pad=0.2"))

    ax.legend(fontsize=9, loc="best", framealpha=0.8)
    ax.set_xlabel(f"{method}-1", fontsize=9)
    ax.set_ylabel(f"{method}-2", fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── 图 4 Cluster 行为分布热力图 ───────────────────────────────────────────────

def plot_cluster_heatmap(report: dict, out_path: str):
    """
    行 = cluster，列 = action_label，格子颜色 = INVALID 率（INVALID / total）。
    右侧附 INVALID 步骤总占比柱状图。
    """
    modes = report.get("failure_modes", {})
    trajs = report["trajectories"]
    if not modes:
        return

    from taxonomy import ACTION_REGISTRY
    all_actions = ACTION_REGISTRY.names  # 顺序与决策树一致

    cids = sorted(int(k.split("_")[1]) for k in modes)

    # 构造矩阵：invalid_rate[cluster][action]
    matrix = np.zeros((len(cids), len(all_actions)))
    invalid_rates = []

    for row_i, cid in enumerate(cids):
        cluster_trajs = [t for t in trajs if t.get("cluster_id") == cid]
        steps = [s for t in cluster_trajs for s in t["steps"]]
        total_steps   = len(steps) or 1
        invalid_steps = [s for s in steps if s["validity"] == "INVALID"]
        invalid_rates.append(len(invalid_steps) / total_steps)

        for col_j, action in enumerate(all_actions):
            act_total   = sum(1 for s in steps if s["action_label"] == action)
            act_invalid = sum(1 for s in steps
                              if s["action_label"] == action and s["validity"] == "INVALID")
            matrix[row_i, col_j] = act_invalid / act_total if act_total else 0

    fig, (ax_heat, ax_bar) = plt.subplots(
        1, 2, figsize=(14, max(3, len(cids) * 1.2 + 2)),
        gridspec_kw={"width_ratios": [5, 1]},
    )
    fig.suptitle("Cluster × Action Label — INVALID Rate Heatmap",
                 fontsize=12, fontweight="bold")

    im = ax_heat.imshow(matrix, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax_heat.set_xticks(range(len(all_actions)))
    ax_heat.set_xticklabels(all_actions, rotation=35, ha="right", fontsize=8)
    ax_heat.set_yticks(range(len(cids)))
    ax_heat.set_yticklabels(
        [f"Cluster {cid}\n{modes[f'cluster_{cid}'].get('mode_name','')}" for cid in cids],
        fontsize=8,
    )

    # 格子内显示数值
    for i in range(len(cids)):
        for j in range(len(all_actions)):
            v = matrix[i, j]
            if v > 0:
                ax_heat.text(j, i, f"{v:.0%}", ha="center", va="center",
                             fontsize=6.5,
                             color="white" if v > 0.6 else "#333333")

    plt.colorbar(im, ax=ax_heat, label="INVALID rate", shrink=0.8)

    # 右侧：整体 INVALID 率
    colors = [CLUSTER_COLORS[c % len(CLUSTER_COLORS)] for c in cids]
    ax_bar.barh(range(len(cids)), invalid_rates, color=colors, alpha=0.85)
    ax_bar.set_yticks(range(len(cids)))
    ax_bar.set_yticklabels([f"C{c}" for c in cids], fontsize=8)
    ax_bar.set_xlim(0, 1)
    ax_bar.set_xlabel("Overall\nINVALID rate", fontsize=8)
    ax_bar.axvline(0.5, color="gray", linestyle="--", alpha=0.5)
    ax_bar.grid(axis="x", alpha=0.3)

    for i, v in enumerate(invalid_rates):
        ax_bar.text(v + 0.02, i, f"{v:.0%}", va="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── 图 5 Cluster 失败模式条形图 ───────────────────────────────────────────────

def plot_cluster_patterns(report: dict, out_path: str):
    """
    每个 cluster 一个子图，展示 Top 5 failure_pattern 频次。
    标题显示 mode_name + root_cause。
    """
    modes = report.get("failure_modes", {})
    trajs = report["trajectories"]
    if not modes:
        return

    cids = sorted(int(k.split("_")[1]) for k in modes)
    ncols = min(len(cids), 3)
    nrows = (len(cids) + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(7 * ncols, 4.5 * nrows),
                              squeeze=False)
    fig.suptitle("Top Failure Patterns per Cluster",
                 fontsize=13, fontweight="bold", y=1.01)

    for idx, cid in enumerate(cids):
        ax    = axes[idx // ncols][idx % ncols]
        color = CLUSTER_COLORS[cid % len(CLUSTER_COLORS)]
        info  = modes.get(f"cluster_{cid}", {})

        cluster_trajs = [t for t in trajs if t.get("cluster_id") == cid]
        counts = Counter(t["failure_pattern"] for t in cluster_trajs)
        items  = counts.most_common(5)

        if not items:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes)
        else:
            patterns = [p[:60] + "…" if len(p) > 60 else p for p, _ in items]
            vals     = [v for _, v in items]
            y        = np.arange(len(patterns))
            ax.barh(y, vals, color=color, alpha=0.82)
            ax.set_yticks(y)
            ax.set_yticklabels(patterns, fontsize=6.5)
            ax.invert_yaxis()
            ax.set_xlabel("Count", fontsize=8)
            ax.grid(axis="x", alpha=0.3)

        mode_name  = info.get("mode_name", f"Cluster {cid}")
        root_cause = info.get("root_cause", "")
        n_trajs    = info.get("trajectory_count", len(cluster_trajs))

        title = f"Cluster {cid} · {mode_name}  (n={n_trajs})"
        ax.set_title(title, fontsize=9, fontweight="bold", color=color, pad=6)
        if root_cause:
            ax.text(0.5, -0.18, root_cause, transform=ax.transAxes,
                    ha="center", fontsize=7, color="#666666",
                    wrap=True)

    # 隐藏多余子图
    for idx in range(len(cids), nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── 入口 ──────────────────────────────────────────────────────────────────────

def generate_all(report_path: str, output_dir: str, records_dir: str | None = None):
    report = load_report(report_path)
    out    = pathlib.Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rdir = pathlib.Path(records_dir) if records_dir else \
           pathlib.Path(report_path).parent / "records"

    print("\nGenerating visualizations...")
    generate_overview(report,
                      str(out / "overview_dashboard.png"))
    generate_timelines(report,
                       str(out / "step_timelines.png"))
    plot_cluster_scatter(report,
                         str(out / "cluster_scatter.png"),
                         records_dir=rdir)
    plot_cluster_heatmap(report,
                         str(out / "cluster_heatmap.png"))
    plot_cluster_patterns(report,
                          str(out / "cluster_patterns.png"))


if __name__ == "__main__":
    rpath    = sys.argv[1] if len(sys.argv) > 1 else "output/failure_report.json"
    odir     = sys.argv[2] if len(sys.argv) > 2 else "output/figures"
    rec_dir  = sys.argv[3] if len(sys.argv) > 3 else None
    generate_all(rpath, odir, rec_dir)
