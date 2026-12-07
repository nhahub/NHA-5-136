#!/usr/bin/env bash
# Sync data/ and results/ with S3 so nothing is lost when the lab session ends.
# Usage: BUCKET=my-bucket bash scripts/sync_s3.sh push|pull
set -euo pipefail

: "${BUCKET:?set BUCKET to your S3 bucket name}"
PREFIX="s3://${BUCKET}/al-platform"

case "${1:-}" in
  push)
    aws s3 sync data    "${PREFIX}/data"
    aws s3 sync results "${PREFIX}/results" 2>/dev/null || true
    ;;
  pull)
    mkdir -p data results
    aws s3 sync "${PREFIX}/data"    data    || true
    aws s3 sync "${PREFIX}/results" results || true
    ;;
  *)
    echo "usage: BUCKET=... bash scripts/sync_s3.sh push|pull"; exit 1 ;;
esac
