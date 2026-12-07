"""Active learning simulation loop (used for experiments and learning curves)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from strategies import STRATEGIES


def make_model():
    # trained from scratch on the labeled set only (no pretrained weights)
    return LogisticRegression(max_iter=500, C=10.0)


def run_active_learning(X_train, y_train, X_test, y_test, strategy="entropy",
                        init_size=50, batch_size=50, rounds=20, seed=0, emb=None):
    """Simulate the human labeler with the ground-truth labels in y_train.

    X_train / X_test can be sparse (TF-IDF). `emb` is an optional dense matrix
    (n_train x d) used only for diversity in the 'hybrid' strategy.

    Returns a list of dicts: round, n_labeled, accuracy, macro_f1
    (round 0 = the initial random labeled set).
    """
    rng = np.random.default_rng(seed)
    n = X_train.shape[0]
    labeled = list(rng.choice(n, size=init_size, replace=False))
    pool = np.setdiff1d(np.arange(n), labeled)
    pick = STRATEGIES[strategy]
    history = []

    for r in range(rounds + 1):
        model = make_model().fit(X_train[labeled], y_train[labeled])
        pred = model.predict(X_test)
        history.append({
            "round": r,
            "n_labeled": len(labeled),
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro")),
        })
        if r == rounds or len(pool) < batch_size:
            break
        probs = model.predict_proba(X_train[pool])
        idx = pick(probs, batch_size, rng=rng,
                   emb=None if emb is None else emb[pool], seed=seed)
        chosen = pool[idx]                     # "human" labels these
        labeled.extend(chosen.tolist())
        pool = np.setdiff1d(pool, chosen)
    return history
