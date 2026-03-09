#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cluster_compare_and_viz.py

What you wanted:
- Cluster assigns labels ONLY; the 2D scatter coordinates must be EXACTLY the same
  as your existing visualize_record_embeddings.py t-SNE plot (same points, same positions),
  just colored by cluster.

How we ensure "IDENTICAL":
1) We compute ONE shared 2D projection Y (PCA/t-SNE) from the RAW embeddings in a fixed order.
2) We cache Y to disk with a strong cache key (task_ids + embedding matrix hash + reducer config).
3) Every clustering experiment reuses that SAME Y; cluster only changes colors.

Usage:
  python cluster_compare_and_viz.py --config cluster_config.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# -------------------------
# Data loading (mirrors visualize_record_embeddings.py ordering & dim filtering)
# -------------------------

@dataclass
class Record:
    task_id: str
    embedding: np.ndarray
    meta: Dict[str, Any]


def _safe_json_load(p: Path) -> Optional[dict]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_records(records_dir: Path, embedding_key: str = "embedding") -> List[Record]:
    """
    Reads all *.json in records_dir.
    Mirrors visualize_record_embeddings.py:
    - sorted by filename
    - task_id defaults to filename stem
    - filters mixed embedding dims by keeping the most common dim
    """
    if not records_dir.exists():
        raise FileNotFoundError(f"records_dir not found: {records_dir}")

    recs: List[Record] = []
    for p in sorted(records_dir.glob("*.json")):
        obj = _safe_json_load(p)
        if not obj or embedding_key not in obj:
            continue

        emb = obj.get(embedding_key)
        if not isinstance(emb, list) or len(emb) == 0:
            continue

        try:
            vec = np.asarray(emb, dtype=float)
        except Exception:
            continue

        if vec.ndim != 1:
            continue

        tid = str(obj.get("task_id", p.stem))
        meta = {k: v for k, v in obj.items() if k != embedding_key}
        recs.append(Record(task_id=tid, embedding=vec, meta=meta))

    if not recs:
        raise RuntimeError(
            f"No usable embeddings found in {records_dir}. "
            f"Expect JSON files with a non-empty '{embedding_key}' field."
        )

    dims = [r.embedding.shape[0] for r in recs]
    if len(set(dims)) != 1:
        from collections import Counter
        c = Counter(dims)
        target_dim, _ = c.most_common(1)[0]
        before = len(recs)
        recs = [r for r in recs if r.embedding.shape[0] == target_dim]
        print(f"[warn] embeddings had mixed dims {dict(c)}; kept dim={target_dim} ({len(recs)}/{before})")

    return recs


# -------------------------
# 2D projection caching
# -------------------------

def _hash_embeddings(task_ids: List[str], X: np.ndarray) -> str:
    """
    Stable hash for cache invalidation.
    Includes task_id order + float bytes + shape.
    """
    h = hashlib.sha256()
    for tid in task_ids:
        h.update(tid.encode("utf-8", errors="ignore"))
        h.update(b"\0")
    h.update(str(X.shape).encode("utf-8"))
    h.update(X.astype(np.float64, copy=False).tobytes())
    return h.hexdigest()


def save_coords(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_coords(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


# -------------------------
# 2D reduction (MATCHES visualize_record_embeddings.py)
# -------------------------

def reduce_to_2d_matching_visualize_py(
    X: np.ndarray,
    method: str = "tsne",
    seed: int = 42,
    perplexity: float = 30.0,
    n_iter: int = 1500,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    This reducer is intentionally written to match your visualize_record_embeddings.py:
      - perplexity clamp logic
      - init="pca", learning_rate="auto"
      - TSNE uses max_iter when available (new sklearn), else n_iter (older)
    """
    method = method.lower().strip()
    if method == "pca":
        Y = PCA(n_components=2, random_state=seed).fit_transform(X)
        return Y, {"method": "pca", "seed": seed}

    if method == "tsne":
        n = X.shape[0]
        p = min(perplexity, max(5.0, (n - 1) / 3.0))
        if p >= n:
            p = max(5.0, n / 4.0)

        tsne_kwargs = dict(
            n_components=2,
            random_state=seed,
            init="pca",
            learning_rate="auto",
            perplexity=float(p),
        )

        sig = inspect.signature(TSNE.__init__)
        if "max_iter" in sig.parameters:
            tsne_kwargs["max_iter"] = int(n_iter)
        elif "n_iter" in sig.parameters:
            tsne_kwargs["n_iter"] = int(n_iter)

        Y = TSNE(**tsne_kwargs).fit_transform(X)
        info = {"method": "tsne", "seed": seed, "perplexity_used": float(p), "n_iter": int(n_iter), "tsne_kwargs": tsne_kwargs}
        return Y, info

    raise ValueError(f"Unknown method: {method}. Use 'pca' or 'tsne'.")


# -------------------------
# Clustering
# -------------------------

def _safe_silhouette(X: np.ndarray, labels: np.ndarray) -> Optional[float]:
    labels = np.asarray(labels)
    uniq = np.unique(labels)
    if uniq.size < 2:
        return None
    try:
        return float(silhouette_score(X, labels))
    except Exception:
        return None


def fit_labels(
    X: np.ndarray,
    method: str,
    k: Optional[int],
    seed: int,
    hdbscan_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    method = str(method).lower()
    if method == "kmeans":
        if not k or k < 1:
            k = 1
        km_sig = inspect.signature(KMeans)
        n_init_val = "auto" if "n_init" in km_sig.parameters else 10
        model = KMeans(n_clusters=int(k), random_state=seed, n_init=n_init_val)
        labels = model.fit_predict(X)
        return labels, {"method": "kmeans", "k": int(k)}
    if method == "gmm":
        if not k or k < 1:
            k = 1
        model = GaussianMixture(n_components=int(k), random_state=seed)
        labels = model.fit_predict(X)
        return labels, {"method": "gmm", "k": int(k)}
    if method == "hdbscan":
        try:
            import hdbscan  # type: ignore
        except Exception:
            raise RuntimeError("hdbscan is not installed. Install it or remove the experiment.")
        cfg = hdbscan_cfg or {}
        min_cluster_size = int(cfg.get("min_cluster_size", 10))
        min_samples = cfg.get("min_samples", None)
        if min_samples is not None:
            min_samples = int(min_samples)
        model = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=str(cfg.get("metric", "euclidean")),
        )
        labels = model.fit_predict(X)
        return labels, {
            "method": "hdbscan",
            "min_cluster_size": min_cluster_size,
            "min_samples": min_samples,
        }
    raise ValueError(f"Unknown clustering method: {method!r} (use kmeans|gmm|hdbscan)")


def choose_k_silhouette(X: np.ndarray, k_min: int, k_max: int, seed: int) -> Tuple[int, Dict[int, float]]:
    n = int(X.shape[0])
    if n < 3:
        return 1, {}
    k_min = max(2, int(k_min))
    k_max = min(int(k_max), n - 1)
    if k_max < k_min:
        return 1, {}

    best_k = k_min
    best_s = -1e9
    scores: Dict[int, float] = {}
    for k in range(k_min, k_max + 1):
        labels, _ = fit_labels(X, method="kmeans", k=k, seed=seed)
        s = _safe_silhouette(X, labels)
        if s is None:
            continue
        scores[k] = s
        if s > best_s:
            best_s, best_k = s, k
    if not scores:
        return 1, {}
    return best_k, scores


def choose_k_gmm_bic(X: np.ndarray, k_min: int, k_max: int, seed: int) -> Tuple[int, Dict[int, float]]:
    n = int(X.shape[0])
    if n < 3:
        return 1, {}
    k_min = max(1, int(k_min))
    k_max = min(int(k_max), n)
    if k_max < k_min:
        return 1, {}

    best_k = k_min
    best_bic = float("inf")
    bics: Dict[int, float] = {}
    for k in range(k_min, k_max + 1):
        try:
            gmm = GaussianMixture(n_components=k, random_state=seed)
            gmm.fit(X)
            bic = float(gmm.bic(X))
            bics[k] = bic
            if bic < best_bic:
                best_bic, best_k = bic, k
        except Exception:
            continue
    if not bics:
        return 1, {}
    return best_k, bics


# -------------------------
# Plotting (high contrast by default)
# -------------------------

def _pick_cmap(k: int) -> str:
    return "tab20" if k <= 20 else "gist_ncar"


def plot_clusters(y2d, labels, out_png, title, style):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import cm
    from matplotlib.colors import hsv_to_rgb

    labels = np.asarray(labels)
    uniq = sorted(set(labels.tolist()))
    k = len(uniq)

    s = style.get("point_size", 20)
    alpha = style.get("alpha", 0.9)

    # ===== 生成高对比颜色 =====
    if k <= 20:
        cmap = plt.get_cmap("tab20")
        colors = [cmap(i) for i in range(k)]

    elif k <= 40:
        cmap1 = plt.get_cmap("tab20")
        cmap2 = plt.get_cmap("tab20b")
        colors = [cmap1(i) for i in range(20)] + [cmap2(i) for i in range(k-20)]

    else:
        # HSV均匀分布颜色（对比度最高）
        hues = np.linspace(0, 1, k, endpoint=False)
        colors = [hsv_to_rgb((h, 0.85, 0.95)) for h in hues]

    color_map = {cid: colors[i] for i, cid in enumerate(uniq)}

    plt.figure(figsize=(9,7))

    for cid in uniq:
        mask = labels == cid
        plt.scatter(
            y2d[mask,0],
            y2d[mask,1],
            s=s,
            alpha=alpha,
            c=[color_map[cid]],
            edgecolors="black",
            linewidths=0.3,
            label=f"{cid}"
        )

    plt.legend(title="cluster", fontsize=8, ncol=2)
    plt.title(title)
    plt.xlabel("dim-1")
    plt.ylabel("dim-2")
    plt.tight_layout()

    plt.savefig(out_png, dpi=220)
    plt.savefig(out_png.with_suffix(".pdf"))
    plt.close()


# -------------------------
# Outputs
# -------------------------

def write_assignments_csv(path: Path, task_ids: List[str], labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "cluster"])
        for tid, lb in zip(task_ids, labels.tolist()):
            w.writerow([tid, int(lb)])


def write_points_2d_csv(path: Path, task_ids: List[str], y2d: np.ndarray, labels: Optional[np.ndarray] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        header = ["task_id", "x", "y"]
        if labels is not None:
            header.append("cluster")
        w.writerow(header)
        for i, tid in enumerate(task_ids):
            row = [tid, float(y2d[i, 0]), float(y2d[i, 1])]
            if labels is not None:
                row.append(int(labels[i]))
            w.writerow(row)


def summarize_clusters(labels: np.ndarray) -> Dict[str, Any]:
    labels = np.asarray(labels)
    uniq, counts = np.unique(labels, return_counts=True)
    return {
        "n_points": int(labels.size),
        "n_unique_labels": int(uniq.size),
        "counts": {str(int(u)): int(c) for u, c in zip(uniq, counts)},
        "noise_ratio": float(np.mean(labels == -1)) if -1 in uniq else 0.0,
    }


# -------------------------
# Main
# -------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="Path to cluster_config.json")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    records_dir = Path(cfg["records_dir"])
    out_dir = Path(cfg.get("out_dir", "record_runs"))
    embedding_key = str(cfg.get("embedding_key", "embedding"))

    viz_cfg = cfg.get("viz", {})
    reduce_cfg = viz_cfg.get("reduce", {"method": "tsne", "seed": 42, "perplexity": 30.0, "n_iter": 1500})
    cache_path = Path(viz_cfg.get("cache_2d_path", str(out_dir / "_shared" / "cached_2d.json")))
    style = viz_cfg.get("style", {"point_size": 18, "alpha": 0.9, "cmap": "tab20", "dpi": 220, "legend": True})

    recs = load_records(records_dir, embedding_key=embedding_key)
    task_ids = [r.task_id for r in recs]
    X_raw = np.vstack([r.embedding for r in recs]).astype(float)

    data_hash = _hash_embeddings(task_ids, X_raw)
    reducer_sig = {
        "method": str(reduce_cfg.get("method", "tsne")),
        "seed": int(reduce_cfg.get("seed", 42)),
        "perplexity": float(reduce_cfg.get("perplexity", 30.0)),
        "n_iter": int(reduce_cfg.get("n_iter", reduce_cfg.get("max_iter", 1500))),
    }

    cached = load_coords(cache_path)
    if cached and cached.get("data_hash") == data_hash and cached.get("reducer_sig") == reducer_sig:
        y2d = np.asarray(cached["y2d"], dtype=float)
        reduce_info = cached.get("reduce_info", {})
    else:
        y2d, reduce_info = reduce_to_2d_matching_visualize_py(
            X_raw,
            method=reducer_sig["method"],
            seed=reducer_sig["seed"],
            perplexity=reducer_sig["perplexity"],
            n_iter=reducer_sig["n_iter"],
        )
        save_coords(cache_path, {
            "task_ids": task_ids,
            "y2d": y2d.tolist(),
            "reduce_info": reduce_info,
            "data_hash": data_hash,
            "reducer_sig": reducer_sig,
        })

    # save shared points
    shared_dir = out_dir / "_shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    write_points_2d_csv(shared_dir / f"points_{reducer_sig['method']}.csv", task_ids, y2d)

    experiments = cfg.get("experiments", [])
    if not experiments:
        raise SystemExit("Config must include non-empty 'experiments' list.")

    for exp in experiments:
        name = str(exp.get("name", "experiment"))
        exp_dir = out_dir / name
        exp_dir.mkdir(parents=True, exist_ok=True)

        seed = int(exp.get("seed", reducer_sig["seed"]))
        cluster_cfg = exp.get("cluster", {})
        method = str(cluster_cfg.get("method", "kmeans")).lower()
        standardize = bool(cluster_cfg.get("standardize", False))

        X_cluster = X_raw.copy()
        scaler_info = None
        if standardize:
            sc = StandardScaler()
            X_cluster = sc.fit_transform(X_cluster)
            scaler_info = {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist()}

        auto_k = bool(cluster_cfg.get("auto_k", False))
        chosen_k = cluster_cfg.get("k", None)
        k_min = int(cluster_cfg.get("k_min", 2))
        k_max = int(cluster_cfg.get("k_max", 30))

        scores: Dict[str, Any] = {}
        if method in ("kmeans", "gmm"):
            if auto_k:
                if method == "kmeans":
                    chosen_k, sil = choose_k_silhouette(X_cluster, k_min=k_min, k_max=k_max, seed=seed)
                    scores = {"criterion": "silhouette", "scores": sil}
                else:
                    chosen_k, bics = choose_k_gmm_bic(X_cluster, k_min=max(1, k_min), k_max=k_max, seed=seed)
                    scores = {"criterion": "bic", "scores": bics}
            else:
                if chosen_k is None:
                    chosen_k = 8
        else:
            chosen_k = None

        hdbscan_cfg = cluster_cfg.get("hdbscan", None)
        labels, model_info = fit_labels(X_cluster, method=method, k=chosen_k, seed=seed, hdbscan_cfg=hdbscan_cfg)

        # outputs
        write_assignments_csv(exp_dir / "assignments.csv", task_ids, labels)
        write_points_2d_csv(exp_dir / f"points_{reducer_sig['method']}.csv", task_ids, y2d, labels=labels)

        summary = {
            "experiment": name,
            "records_dir": str(records_dir),
            "n": int(X_raw.shape[0]),
            "d": int(X_raw.shape[1]),
            "reducer_sig": reducer_sig,
            "reduce_info": reduce_info,
            "data_hash": data_hash,
            "cluster": {
                "method": method,
                "auto_k": auto_k,
                "k": int(chosen_k) if chosen_k is not None else None,
                "k_min": k_min,
                "k_max": k_max,
                "scores": scores,
                "standardize": standardize,
                "scaler": scaler_info,
                "model_info": model_info,
                "cluster_summary": summarize_clusters(labels),
                "silhouette_on_cluster_space": _safe_silhouette(X_cluster, labels),
            },
        }
        (exp_dir / "cluster_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        title = f"{name} | {method}"
        if chosen_k is not None:
            title += f" | k={chosen_k}"
        out_png = exp_dir / f"scatter_{reducer_sig['method']}.png"
        plot_clusters(y2d, labels, out_png=out_png, title=title, style=style)

    print(f"Done. Outputs in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
