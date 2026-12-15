"""Self-contained public synthetic multi-physics benchmark runner for SOLSTICE."""
from __future__ import annotations
import argparse, time
import numpy as np
from sklearn.metrics import adjusted_rand_score
from solstice import SOLSTICE


def run_scaling_benchmark(sizes=(10_000, 100_000), device="auto", seed=0):
    rng = np.random.default_rng(seed)
    for N in sizes:
        side = int(np.ceil(np.sqrt(N)))
        coords = rng.uniform(0.0, side * 10.0, size=(N, 2)).astype(np.float32)
        dom = ((coords[:, 0] > side * 5.0).astype(int) * 2 + (coords[:, 1] > side * 5.0).astype(int))
        X = rng.normal(0.0, 0.8, size=(N, 32)).astype(np.float32)
        for d in range(4):
            X[dom == d, d * 8:(d + 1) * 8] += 2.0
        t0 = time.time()
        res = SOLSTICE(device=device, seed=seed).fit(X, coords, n_domains=4)
        dt = time.time() - t0
        ari = adjusted_rand_score(dom, res.domains)
        print(f"N={N:10,d} | device={device} | fit={dt:6.2f}s | ARI={ari:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    ap.add_argument("--sizes", nargs="+", type=int, default=[10000, 100000])
    args = ap.parse_args()
    run_scaling_benchmark(sizes=args.sizes, device=args.device)
