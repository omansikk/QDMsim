"""Pairs of independent noisy acquisitions for the Noise2Noise denoiser (CPU, resumable).

    python scripts/make_n2n_dataset.py --out data/n2n --n-train 3000 --n-val 300 --workers 6

~0.25 s per pair per core; 3300 pairs x ~560 kB = ~1.8 GB.
"""
import argparse

from qdmsim.learn.n2n import PairConfig, make_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/n2n")
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--per-shard", type=int, default=100)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()
    make_dataset(a.out, a.n_train, a.n_val, PairConfig(n_per_shard=a.per_shard), seed=a.seed, workers=a.workers)


if __name__ == "__main__":
    main()
