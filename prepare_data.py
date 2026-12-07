"""Prepare AG News for models trained from scratch (no pretrained models).

Saves raw texts, labels, TF-IDF features and a small SVD projection that is
used only to measure diversity in the 'hybrid' strategy.
The vectorizer is fitted on the unlabeled training pool only (no labels, no
test data), so nothing leaks.

Usage: python ml/prepare_data.py --n-train 20000 --n-test 4000
"""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from datasets import load_dataset
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

LABELS = ["World", "Sports", "Business", "Sci/Tech"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=4000)
    ap.add_argument("--out", default="data")
    ap.add_argument("--max-features", type=int, default=30000)
    ap.add_argument("--svd-dim", type=int, default=100)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("fancyzhx/ag_news")
    rng = np.random.default_rng(0)

    def take(split, n):
        idx = rng.choice(len(ds[split]), size=n, replace=False)
        sub = ds[split].select(idx.tolist())
        return list(sub["text"]), np.array(sub["label"])

    train_txt, y_train = take("train", args.n_train)
    test_txt, y_test = take("test", args.n_test)

    vec = TfidfVectorizer(max_features=args.max_features, ngram_range=(1, 2),
                          min_df=2, sublinear_tf=True, stop_words="english")
    X_train = vec.fit_transform(train_txt).tocsr()
    X_test = vec.transform(test_txt).tocsr()

    svd = TruncatedSVD(n_components=args.svd_dim, random_state=0)
    E_train = svd.fit_transform(X_train)
    E_train /= np.linalg.norm(E_train, axis=1, keepdims=True) + 1e-12

    sp.save_npz(out / "X_train.npz", X_train)
    sp.save_npz(out / "X_test.npz", X_test)
    np.save(out / "E_train.npy", E_train)
    np.save(out / "y_train.npy", y_train)
    np.save(out / "y_test.npy", y_test)
    (out / "texts_train.json").write_text(json.dumps(train_txt, ensure_ascii=False))
    (out / "texts_test.json").write_text(json.dumps(test_txt, ensure_ascii=False))
    (out / "labels.json").write_text(json.dumps(LABELS))
    print("features:", X_train.shape, "saved to", out.resolve())


if __name__ == "__main__":
    main()
