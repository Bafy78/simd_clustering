"""Compare scikit-learn Lloyd fits with themselves when the samples change order.

Every configuration of the default sweep gets the dataset and the initial centers of the
benchmark pipeline. A reference fit reads the samples in their original order, a repeated fit
checks that the reference is deterministic, and every other fit reads a random permutation of the
samples from the same centers. The CSV has one row per fit, with its iteration count and its
inertia recomputed in float64 as in bench_lloyd.py.

Usage: python python/lloyd_order_sensitivity.py OUT.csv [--permutations 5] [--processes 2]
A run that is interrupted resumes from the configurations already in OUT.csv.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.cluster import kmeans_plusplus
from threadpoolctl import threadpool_limits

from benchmark_pipeline.benches import bench_lloyd
from benchmark_pipeline.config import default_config
from benchmark_pipeline.tools.dataset_gen import _load_blob_dataset

FIELDS = ["D", "N", "K", "order", "iterations", "inertia"]
MIN_SAMPLES = 4096
LARGE_VALUES = 50_000_000


def fit(X: np.ndarray, centers: np.ndarray) -> tuple[int, float]:
    K = len(centers)
    kmeans = bench_lloyd.run_kmeans_lloyd(X, K, centers)
    metrics = bench_lloyd.compute_lloyd_metrics(X, kmeans.labels_, kmeans.cluster_centers_, K)
    return int(kmeans.n_iter_), metrics["inertia"]


def run(D: int, N: int, K: int, permutations: int) -> list[dict]:
    bench_lloyd.import_runtime_deps()
    with threadpool_limits(limits=1):
        X = np.ascontiguousarray(_load_blob_dataset(N, D, K), dtype=np.float32)
        centers = kmeans_plusplus(X, n_clusters=K, random_state=42)[0].astype(np.float32)
        fits = {"original": fit(X, centers), "repeat": fit(X, centers)}
        for seed in range(permutations):
            order = np.random.default_rng(seed).permutation(N)
            fits[f"permutation {seed}"] = fit(X[order], centers)
    return [{"D": D, "N": N, "K": K, "order": order, "iterations": iterations,
             "inertia": repr(inertia)}
            for order, (iterations, inertia) in fits.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--permutations", type=int, default=5)
    parser.add_argument("--processes", type=int, default=2)
    parser.add_argument("--max-values", type=int, default=None,
                        help="skip the datasets with more than this number of values N * D")
    args = parser.parse_args()

    config = default_config()
    done = set()
    if args.out.exists():
        with args.out.open() as f:
            done = {(int(r["D"]), int(r["N"]), int(r["K"])) for r in csv.DictReader(f)}
    sweep = sorted(
        ((D, N, K) for D in config.test_Ds for N in config.test_Ns for K in config.test_Ks
         if N >= MIN_SAMPLES and (D, N) != (90, 10_000_000) and (D, N, K) not in done
         and (args.max_values is None or N * D <= args.max_values)),
        key=lambda c: c[0] * c[1] * c[2])

    with args.out.open("a", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        if not done:
            writer.writeheader()
        for processes, part in (
            (args.processes, [c for c in sweep if c[0] * c[1] < LARGE_VALUES]),
            (1, [c for c in sweep if c[0] * c[1] >= LARGE_VALUES]),
        ):
            with ProcessPoolExecutor(processes, max_tasks_per_child=1) as pool:
                futures = {pool.submit(run, *c, args.permutations): c for c in part}
                for future in as_completed(futures):
                    writer.writerows(future.result())
                    f.flush()
                    print(*futures[future], flush=True)


if __name__ == "__main__":
    main()
