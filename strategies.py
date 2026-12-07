"""Query strategies for active learning.

Every strategy takes the predicted class probabilities of the *unlabeled pool*
(shape: n_pool x n_classes) and returns the indices (into the pool) of the
k examples that should be sent to the human labeler.
"""
import numpy as np
from sklearn.cluster import KMeans


def random_sampling(probs, k, rng=None, **_):
    rng = rng or np.random.default_rng()
    return rng.choice(len(probs), size=k, replace=False)


def least_confidence(probs, k, **_):
    scores = 1.0 - probs.max(axis=1)
    return np.argsort(-scores)[:k]


def margin(probs, k, **_):
    s = np.sort(probs, axis=1)
    gap = s[:, -1] - s[:, -2]
    return np.argsort(gap)[:k]


def entropy(probs, k, **_):
    p = np.clip(probs, 1e-12, 1.0)
    scores = -(p * np.log(p)).sum(axis=1)
    return np.argsort(-scores)[:k]


def hybrid(probs, k, emb=None, pool_mult=5, seed=0, **_):
    """Uncertainty + diversity: take the pool_mult*k most uncertain examples,
    cluster their embeddings into k clusters, pick the most uncertain
    example from each cluster."""
    p = np.clip(probs, 1e-12, 1.0)
    scores = -(p * np.log(p)).sum(axis=1)
    n_cand = min(len(probs), k * pool_mult)
    cand = np.argsort(-scores)[:n_cand]
    if emb is None or n_cand <= k:
        return cand[:k]
    km = KMeans(n_clusters=k, n_init=1, random_state=seed).fit(emb[cand])
    chosen = []
    for c in range(k):
        members = cand[km.labels_ == c]
        if len(members):
            chosen.append(members[np.argmax(scores[members])])
    # clusters can come out empty -> top up with the most uncertain leftovers
    if len(chosen) < k:
        rest = [i for i in cand if i not in set(chosen)]
        chosen.extend(rest[: k - len(chosen)])
    return np.array(chosen[:k])


STRATEGIES = {
    "random": random_sampling,
    "least_confidence": least_confidence,
    "margin": margin,
    "entropy": entropy,
    "hybrid": hybrid,
}
