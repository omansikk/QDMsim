"""Generate the training set for the learned reconstruction (CPU only, resumable).

    python scripts/make_dataset.py --out data/learn --n-train 4000 --n-val 400 --workers 6

~0.8 s per sample per core; 4400 samples x ~460 kB = ~2 GB. Rerun the same
command to finish an interrupted run (existing shards are kept).
"""
import argparse

from qdmsim.learn.data import GenConfig, make_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/learn")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-val", type=int, default=400)
    ap.add_argument("--per-shard", type=int, default=100)
    ap.add_argument("--workers", type=int, default=None, help="default: CPU count - 1")
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    make_dataset(a.out, a.n_train, a.n_val, GenConfig(n_per_shard=a.per_shard), seed=a.seed, workers=a.workers)


if __name__ == "__main__":
    main()
