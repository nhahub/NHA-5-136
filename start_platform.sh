#!/bin/bash
# Start the Active Learning Platform on a SageMaker notebook instance.
cd "$(dirname "$0")"
[ -d .venv ] || { python3 -m venv .venv && .venv/bin/pip install -q numpy scipy scikit-learn fastapi "uvicorn[standard]" pydantic boto3; }
.venv/bin/python -c "import boto3" 2>/dev/null || .venv/bin/pip install -q boto3
pkill -f "uvicorn backend.app.main:app" 2>/dev/null
nohup .venv/bin/uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 > platform.log 2>&1 &
echo "Platform started. Open your Jupyter URL and replace the path with /proxy/8000/app/"
