# Active Learning Platform on AWS (DEPI)

A platform that picks the most useful unlabeled news articles (AG News, 4 classes) for a
human to label, retrains after every batch, and trains/serves the model on Amazon SageMaker.

![architecture](docs/architecture.png)

## Results (20,000-article pool, 4,000 test articles, 5 seeds, 1,100 labels)
| Strategy | Accuracy | vs random |
|---|---|---|
| margin | 86.2% | +1.5 |
| least_confidence | 85.5% | +0.8 |
| hybrid | 85.4% | +0.7 |
| entropy | 85.3% | +0.6 |
| random | 84.7% | baseline |

![learning curves](results/learning_curves.png)

## Layout
- `ml/` – TF-IDF + Logistic Regression, query strategies, data prep, experiments
- `ml/sagemaker/train.py` – SageMaker training script and endpoint inference handler
- `backend/app/main.py` – FastAPI: `/query`, `/label`, `/train`, `/metrics`, `/results`, `/sagemaker/train`, `/sagemaker/status`, `/predict`
- `backend/app/sagemaker_job.py` – uploads labels to S3, runs a Training Job, deploys the endpoint
- `frontend/index.html` – labeling page, SageMaker panel, strategy comparison
- `data/` – prepared AG News data and `labels.db` (human labels)
- `docs/` – documentation (DOCX/PDF), slides, demo-day guide (Arabic), screenshots

## Run on AWS (SageMaker Notebook)
Open the notebook in Jupyter → Terminal:
```bash
cd ~/SageMaker && git clone https://github.com/ae241391-hub/al-platform.git
bash al-platform/start_platform.sh
```
Then open the Jupyter URL with the path `/proxy/8000/app/`.
Press **Train on SageMaker & deploy endpoint** to run the Training Job and deploy `al-platform-endpoint`.
Full steps: [docs/DEMO_DAY_AR.md](docs/DEMO_DAY_AR.md).

## Run locally
```bash
pip install -r requirements.txt
uvicorn backend.app.main:app --port 8000
# open http://127.0.0.1:8000/app/
```
