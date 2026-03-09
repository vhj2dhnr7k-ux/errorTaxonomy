#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
visualize_record_embeddings.py

Visualize per-task embeddings stored in a "records" folder (one JSON per task).
This matches the pipeline.py checkpoint format:
  output/records/{task_id}.json  containing fields like:
    - task_id (str)
    - embedding (list[float])
    - cluster_id (int, optional)
    - failure_pattern / reduced_sequence (optional, for hover labels if you later extend)

Outputs:
  - scatter_{method}.png
  - points_{method}.csv  (task_id, x, y, cluster_id)
  - optionally: scatter_{method}.pdf

Usage examples:
  python visualize_record_embeddings.py --records_dir output/records --out_dir output/viz
  python visualize_record_embeddings.py --records_dir record --method tsne --perplexity 30
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def load_records(records_dir: Path) -> List[Dict[str, Any]]:
    if not records_dir.exists():
        raise FileNotFoundError(f"records_dir not found: {records_dir}")

    records: List[Dict[str, Any]] = []
    for p in sorted(records_dir.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[warn] skip {p.name}: json load failed: {e}")
            continue

        emb = d.get("embedding", None)
        if not isinstance(emb, list) or len(emb) == 0:
            # some checkpoints might be missing embeddings
            continue

        task_id = d.get("task_id", p.stem)
        cluster_id = d.get("cluster_id", -1)
        records.append(
            {
                "task_id": str(task_id),
                "cluster_id": int(cluster_id) if isinstance(cluster_id, (int, float)) else -1,
                "embedding": np.asarray(emb, dtype=float),
            }
        )

    if not records:
        raise RuntimeError(
            f"No usable embeddings found in {records_dir}. "
            f"Expect JSON files with a non-empty 'embedding' field."
        )

    # sanity: ensure same dim
    dims = [r["embedding"].shape[0] for r in records]
    if len(set(dims)) != 1:
        # try to filter to the most common dimension
        from collections import Counter

        c = Counter(dims)
        target_dim, _ = c.most_common(1)[0]
        before = len(records)
        records = [r for r in records if r["embedding"].shape[0] == target_dim]
        print(f"[warn] embeddings had mixed dims {dict(c)}; kept dim={target_dim} ({len(records)}/{before})")

    return records


def reduce_to_2d(
    X: np.ndarray,
    method: str = "pca",
    seed: int = 42,
    perplexity: float = 30.0,
    n_iter: int = 1500,
) -> np.ndarray:
    method = method.lower().strip()
    if method == "pca":
        return PCA(n_components=2, random_state=seed).fit_transform(X)

    if method == "tsne":
        n = X.shape[0]
        # TSNE perplexity must be < n
        p = min(perplexity, max(5.0, (n - 1) / 3.0))
        if p >= n:
            p = max(5.0, n / 4.0)
        # return TSNE(
        #     n_components=2,
        #     random_state=seed,
        #     init="pca",
        #     learning_rate="auto",
        #     perplexity=float(p),
        #     n_iter=int(n_iter),
        # ).fit_transform(X)
        return TSNE(
            n_components=2,
            random_state=seed,
            init="pca",
            learning_rate="auto",
            perplexity=float(p),
            max_iter=int(n_iter),
        ).fit_transform(X)

    raise ValueError(f"Unknown method: {method}. Use 'pca' or 'tsne'.")


def scatter_plot(
    xy: np.ndarray,
    cluster_ids: np.ndarray,
    out_png: Path,
    title: str,
    annotate_max: int = 0,
    labels: List[str] | None = None,
):
    plt.figure(figsize=(9, 7))
    # Color by cluster_id if present; otherwise all same.
    unique = sorted(set(cluster_ids.tolist()))
    if unique == [-1]:
        plt.scatter(xy[:, 0], xy[:, 1], s=18)
    else:
        for cid in unique:
            mask = cluster_ids == cid
            plt.scatter(xy[mask, 0], xy[mask, 1], s=18, label=f"cluster {cid}")
        plt.legend(loc="best", fontsize=9, frameon=True)

    plt.title(title)
    plt.xlabel("dim-1")
    plt.ylabel("dim-2")
    plt.tight_layout()

    # Optional: annotate a few points (avoid clutter).
    if annotate_max and labels:
        k = min(annotate_max, len(labels))
        # choose the k points farthest from origin as "representative"
        r = np.sqrt(xy[:, 0] ** 2 + xy[:, 1] ** 2)
        idx = np.argsort(-r)[:k]
        for i in idx:
            plt.annotate(labels[i], (xy[i, 0], xy[i, 1]), fontsize=7, alpha=0.85)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=220)
    # also save pdf for papers
    out_pdf = out_png.with_suffix(".pdf")
    plt.savefig(out_pdf)
    plt.close()
    print(f"[ok] wrote {out_png}")
    print(f"[ok] wrote {out_pdf}")


def write_csv(
    out_csv: Path,
    task_ids: List[str],
    xy: np.ndarray,
    cluster_ids: np.ndarray,
):
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "x", "y", "cluster_id"])
        for tid, (x, y), cid in zip(task_ids, xy.tolist(), cluster_ids.tolist()):
            w.writerow([tid, x, y, cid])
    print(f"[ok] wrote {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records_dir", type=str, default="output/records", help="Folder with per-task JSON checkpoints")
    ap.add_argument("--out_dir", type=str, default="output/viz", help="Output folder for plots/csv")
    ap.add_argument("--method", type=str, default="pca", choices=["pca", "tsne"], help="2D reduction method")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perplexity", type=float, default=30.0, help="TSNE perplexity (only used for method=tsne)")
    ap.add_argument("--n_iter", type=int, default=1500, help="TSNE iterations (only used for method=tsne)")
    ap.add_argument("--annotate_max", type=int, default=0, help="Annotate up to N point labels (task_id) to debug")
    args = ap.parse_args()

    records_dir = Path(args.records_dir)
    out_dir = Path(args.out_dir)

    recs = load_records(records_dir)
    task_ids = [r["task_id"] for r in recs]
    cluster_ids = np.asarray([r["cluster_id"] for r in recs], dtype=int)
    X = np.vstack([r["embedding"] for r in recs])

    xy = reduce_to_2d(X, method=args.method, seed=args.seed, perplexity=args.perplexity, n_iter=args.n_iter)

    title = f"Embeddings ({args.method.upper()}) — n={len(recs)}, d={X.shape[1]}"
    out_png = out_dir / f"scatter_{args.method}.png"
    out_csv = out_dir / f"points_{args.method}.csv"

    scatter_plot(
        xy=xy,
        cluster_ids=cluster_ids,
        out_png=out_png,
        title=title,
        annotate_max=args.annotate_max,
        labels=task_ids,
    )
    write_csv(out_csv, task_ids, xy, cluster_ids)


if __name__ == "__main__":
    main()
