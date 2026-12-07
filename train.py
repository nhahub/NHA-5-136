"""SageMaker script-mode entry point (scikit-learn container).

Training: fits TF-IDF + logistic regression on the human labels collected by
the platform and reports test accuracy / macro F1.
Inference: the same file is the endpoint handler; send
{"texts": ["headline", ...]} and get labels + class probabilities back.
"""
import argparse
import csv
import json
import os

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


def train(data_dir, model_dir, C):
    texts = json.load(open(os.path.join(data_dir, "texts_train.json")))
    test_texts = json.load(open(os.path.join(data_dir, "texts_test.json")))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    names = json.load(open(os.path.join(data_dir, "labels.json")))
    with open(os.path.join(data_dir, "labels.csv")) as f:
        rows = [(int(r["idx"]), int(r["label"])) for r in csv.DictReader(f)]
    idx = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])

    # Fitted on the unlabeled pool, same settings as ml/prepare_data.py.
    vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2,
                          sublinear_tf=True, stop_words="english")
    X = vec.fit_transform(texts)
    clf = LogisticRegression(max_iter=500, C=C).fit(X[idx], y)
    pred = clf.predict(vec.transform(test_texts))
    metrics = {"n_labeled": int(len(rows)),
               "accuracy": float(accuracy_score(y_test, pred)),
               "macro_f1": float(f1_score(y_test, pred, average="macro"))}
    print("metrics:", json.dumps(metrics))
    print(f"test_accuracy={metrics['accuracy']:.4f}; test_macro_f1={metrics['macro_f1']:.4f};")
    joblib.dump({"vec": vec, "clf": clf, "labels": names}, os.path.join(model_dir, "model.joblib"))
    json.dump(metrics, open(os.path.join(model_dir, "metrics.json"), "w"))


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(body, content_type):
    if isinstance(body, (bytes, bytearray)):
        body = body.decode()
    data = json.loads(body)
    return data["texts"] if isinstance(data, dict) else data


def predict_fn(texts, model):
    probs = model["clf"].predict_proba(model["vec"].transform(texts))
    return [{"label": model["labels"][int(np.argmax(p))],
             "probs": {model["labels"][i]: round(float(v), 4) for i, v in enumerate(p)}}
            for p in probs]


def output_fn(prediction, accept):
    return json.dumps(prediction), "application/json"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, default=10.0)
    ap.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    ap.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    a, _ = ap.parse_known_args()
    train(a.train, a.model_dir, a.C)
