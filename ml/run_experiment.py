"""Compare query strategies: accuracy vs number of human labels.

Usage: python ml/run_experiment.py --data data --seeds 3 --rounds 20
Outputs results/results.json and results/learning_curves.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from loop import run_active_learning
from strategies import STRATEGIES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--init-size", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=50)
    args = ap.parse_args()

    d = Path(args.data)
    X_train, y_train = sp.load_npz(d / "X_train.npz").tocsr(), np.load(d / "y_train.npy")
    X_test, y_test = sp.load_npz(d / "X_test.npz").tocsr(), np.load(d / "y_test.npy")
    E_train = np.load(d / "E_train.npy")   # used only for diversity in 'hybrid'

    results = {}
    for name in STRATEGIES:
        runs = []
        for seed in range(args.seeds):
            runs.append(run_active_learning(
                X_train, y_train, X_test, y_test, strategy=name,
                init_size=args.init_size, batch_size=args.batch_size,
                rounds=args.rounds, seed=seed, emb=E_train))
        results[name] = runs
        final = np.mean([r[-1]["accuracy"] for r in runs])
        print(f"{name:18s} final acc (mean of {args.seeds} seeds): {final:.4f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8, 5))
    for name, runs in results.items():
        xs = [h["n_labeled"] for h in runs[0]]
        ys = np.mean([[h["accuracy"] for h in r] for r in runs], axis=0)
        plt.plot(xs, ys, label=name, linewidth=2 if name != "random" else 1.5,
                 linestyle="--" if name == "random" else "-")
    plt.xlabel("Number of human labels")
    plt.ylabel("Test accuracy")
    plt.title("Active learning vs random sampling")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out / "learning_curves.png", dpi=150)
    print("saved", out / "learning_curves.png")


if __name__ == "__main__":
    main()
