"""
run_analysis.py — 命令行入口

用法：
    python run_analysis.py [traj_dir] [output_dir] [n_clusters]

环境变量（优先级高于默认值）：
    OPENAI_API_KEY   — API 密钥（必填）
    OPENAI_BASE_URL  — 自定义 base URL（可选，留空则用 OpenAI 官方地址）
    JUDGE_MODEL      — Judge 使用的模型名称（默认 gpt-4o）

输出文件：
    output/taxonomy.json
    output/failure_report.json
    output/figures/overview_dashboard.png
    output/figures/step_timelines.png
"""
import os
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from taxonomy import export_taxonomy
from pipeline import run_pipeline
from visualize import generate_all


def main():
    traj_dir          = sys.argv[1] if len(sys.argv) > 1 else "data/trajs"
    output_dir        = sys.argv[2] if len(sys.argv) > 2 else "output"
    n_clusters        = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    max_traj_workers  = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    max_step_workers  = int(sys.argv[5]) if len(sys.argv) > 5 else 8

    # 从环境变量读取 API 配置
    api_key  = os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("OPENAI_BASE_URL") or None
    model    = os.environ.get("JUDGE_MODEL") or None

    report_path   = str(pathlib.Path(output_dir) / "failure_report.json")
    taxonomy_path = str(pathlib.Path(output_dir) / "taxonomy.json")
    fig_dir       = str(pathlib.Path(output_dir) / "figures")

    print("=" * 62)
    print("  Trajectory Failure Mode Analysis Pipeline")
    print("=" * 62)
    print(f"  traj_dir         : {traj_dir}")
    print(f"  output_dir       : {output_dir}")
    print(f"  n_clusters       : {n_clusters}")
    print(f"  max_traj_workers : {max_traj_workers}  (轨迹级并行)")
    print(f"  max_step_workers : {max_step_workers}  (步骤 M1 并行)")
    print(f"  base_url         : {base_url or '(OpenAI 官方)'}")
    print(f"  model            : {model or 'gpt-4o (默认)'}")
    print("=" * 62)

    print("\n[0] Exporting taxonomy definition…")
    export_taxonomy(taxonomy_path)

    print("\n[1–4] Running pipeline…")
    report = run_pipeline(
        traj_dir,
        report_path,
        n_clusters,
        api_key=api_key,
        base_url=base_url,
        model=model,
        max_traj_workers=max_traj_workers,
        max_step_workers=max_step_workers,
    )

    if report is None:
        print("[!] No report generated.")
        return

    generate_all(report_path, fig_dir)

    print("\n" + "=" * 62)
    print("  PER-TRAJECTORY SUMMARY")
    print("=" * 62)
    for traj in report["trajectories"]:
        print(f"\n  Task    : {traj['task_id']}  (Cluster {traj['cluster_id']})")
        steps = traj["steps"]
        print(f"  M1      : {' → '.join(s['action_label'] for s in steps)}")
        print(f"  M2      : {' → '.join(s['validity'] for s in steps)}")
        print(f"  pattern : {traj['failure_pattern']}")

    print(f"\n  taxonomy.json       → {taxonomy_path}")
    print(f"  failure_report.json → {report_path}")
    print(f"  figures/            → {fig_dir}")
    print("\n  Done.")


if __name__ == "__main__":
    main()
