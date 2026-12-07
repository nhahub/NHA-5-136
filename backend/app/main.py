"""Active learning platform - backend (FastAPI).

Run: uvicorn backend.app.main:app --reload   (from the repo root)
Needs data/ produced by ml/prepare_data.py.
"""
import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from loop import make_model          # noqa: E402
from strategies import STRATEGIES    # noqa: E402

DATA = ROOT / "data"
DB_PATH = ROOT / "data" / "labels.db"
RESULTS = ROOT / "results"
COLD_START = int(os.environ.get("COLD_START", 50))  # random picks until this many labels

app = FastAPI(title="Active Learning Platform")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])

X_train = sp.load_npz(DATA / "X_train.npz").tocsr()
X_test = sp.load_npz(DATA / "X_test.npz").tocsr()
E_train = np.load(DATA / "E_train.npy")   # diversity only ('hybrid')
y_test = np.load(DATA / "y_test.npy")
texts = json.loads((DATA / "texts_train.json").read_text())
LABELS = json.loads((DATA / "labels.json").read_text())

state = {"model": None}


def db():
    con = sqlite3.connect(DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS labels (idx INTEGER PRIMARY KEY, label INTEGER NOT NULL)")
    con.execute("""CREATE TABLE IF NOT EXISTS rounds (
        id INTEGER PRIMARY KEY AUTOINCREMENT, n_labeled INTEGER, accuracy REAL,
        macro_f1 REAL, strategy TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return con


class LabelIn(BaseModel):
    idx: int
    label: int


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/app/")


@app.get("/health")
def health():
    return {"ok": True, "pool_size": len(texts), "labels": LABELS}


@app.get("/query")
def query(k: int = 10, strategy: str = "entropy"):
    """Return the k pool examples the human should label next."""
    if strategy not in STRATEGIES:
        raise HTTPException(400, f"unknown strategy; choose from {list(STRATEGIES)}")
    con = db()
    labeled = {r[0] for r in con.execute("SELECT idx FROM labels")}
    pool = np.array([i for i in range(len(texts)) if i not in labeled])
    if len(pool) == 0:
        return {"items": []}
    k = min(k, len(pool))
    rng = np.random.default_rng()
    warmup = len(labeled) < COLD_START
    if state["model"] is None or strategy == "random" or warmup:
        chosen = pool[STRATEGIES["random"](np.zeros((len(pool), 1)), k, rng=rng)]
        used = "random (warm-up)" if warmup and strategy != "random" else "random"
    else:
        probs = state["model"].predict_proba(X_train[pool])
        chosen = pool[STRATEGIES[strategy](probs, k, rng=rng, emb=E_train[pool])]
        used = strategy
    return {"items": [{"idx": int(i), "text": texts[i]} for i in chosen],
            "labels": LABELS, "strategy_used": used, "n_labeled": len(labeled),
            "cold_start": COLD_START}


@app.post("/label")
def label(item: LabelIn):
    if not 0 <= item.idx < len(texts) or not 0 <= item.label < len(LABELS):
        raise HTTPException(400, "bad idx or label")
    con = db()
    con.execute("INSERT OR REPLACE INTO labels (idx, label) VALUES (?, ?)",
                (item.idx, item.label))
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM labels").fetchone()[0]
    return {"n_labeled": n}


@app.post("/train")
def train(strategy: str = "entropy"):
    con = db()
    rows = con.execute("SELECT idx, label FROM labels").fetchall()
    if len({r[1] for r in rows}) < 2:
        raise HTTPException(400, "need labels from at least 2 classes")
    idx = np.array([r[0] for r in rows])
    y = np.array([r[1] for r in rows])
    model = make_model().fit(X_train[idx], y)
    pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, pred))
    f1 = float(f1_score(y_test, pred, average="macro"))
    state["model"] = model
    con.execute("INSERT INTO rounds (n_labeled, accuracy, macro_f1, strategy) VALUES (?,?,?,?)",
                (len(rows), acc, f1, strategy))
    con.commit()
    return {"n_labeled": len(rows), "accuracy": acc, "macro_f1": f1}


@app.get("/metrics")
def metrics():
    con = db()
    rows = con.execute(
        "SELECT n_labeled, accuracy, macro_f1, strategy, created_at FROM rounds ORDER BY id").fetchall()
    return [{"n_labeled": r[0], "accuracy": r[1], "macro_f1": r[2],
             "strategy": r[3], "created_at": r[4]} for r in rows]


class PredictIn(BaseModel):
    text: str


def _runner():
    if "sm" not in state:
        from .sagemaker_job import SageMakerRunner
        state["sm"] = SageMakerRunner(DATA, ROOT / "ml" / "sagemaker")
    return state["sm"]


@app.post("/sagemaker/train")
def sagemaker_train():
    """Launch a SageMaker Training Job on the collected labels, then deploy it to an endpoint."""
    rows = db().execute("SELECT idx, label FROM labels").fetchall()
    if len({r[1] for r in rows}) < 2:
        raise HTTPException(400, "need labels from at least 2 classes")
    try:
        return _runner().start(rows)
    except RuntimeError as e:
        raise HTTPException(409, str(e))


@app.get("/sagemaker/status")
def sagemaker_status():
    r = _runner()
    if r.status["stage"] in ("idle", "ready", "failed"):
        r.refresh_endpoint()
    return r.status


@app.post("/predict")
def predict(item: PredictIn):
    """Classify a headline with the model served by the SageMaker endpoint."""
    if not item.text.strip():
        raise HTTPException(400, "empty text")
    try:
        return _runner().predict([item.text])[0]
    except Exception as e:
        raise HTTPException(503, f"SageMaker endpoint not available: {str(e)[:200]}")


@app.get("/results")
def results():
    """Offline experiment summary from results/results.json (mean over seeds)."""
    raw = json.loads((RESULTS / "results.json").read_text())
    out = {}
    for strategy, runs in raw.items():
        n = [r["n_labeled"] for r in runs[0]]
        acc = np.mean([[r["accuracy"] for r in run] for run in runs], axis=0)
        f1 = np.mean([[r["macro_f1"] for r in run] for run in runs], axis=0)
        reach = next((n[i] for i, a in enumerate(acc) if a >= 0.80), None)
        out[strategy] = {"seeds": len(runs), "n_labeled": n, "accuracy": acc.round(4).tolist(),
                         "macro_f1": f1.round(4).tolist(), "labels_to_80": reach}
    return out


@app.get("/results/plot", include_in_schema=False)
def results_plot():
    return FileResponse(RESULTS / "learning_curves.png")


# labeling UI: http://127.0.0.1:8000/app/
app.mount("/app", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
