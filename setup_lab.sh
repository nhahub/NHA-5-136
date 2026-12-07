#!/usr/bin/env bash
# Run at the start of EVERY new lab session (the lab disk is wiped between sessions).
# Usage: BUCKET=my-bucket bash scripts/setup_lab.sh
set -euo pipefail

: "${BUCKET:?set BUCKET to your S3 bucket name}"

pip install -q -r requirements.txt

# restore data + results from S3 (embeddings, labels.db, results)
bash scripts/sync_s3.sh pull

echo "Lab ready. Remember: git push + bash scripts/sync_s3.sh push before the session ends."
