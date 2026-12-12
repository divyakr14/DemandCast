#!/usr/bin/env bash
# Ubuntu t2.micro bootstrap (serves the GBM models; train TFT/LSTM elsewhere and copy artifacts from S3)
set -euo pipefail
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2 awscli
sudo systemctl enable --now docker
# aws s3 cp s3://YOUR_BUCKET/gbm_quantile.joblib models/gbm_quantile.joblib
sudo docker compose up -d --build
