#!/bin/bash
set -e

echo "Starting Urban Infrastructure Audit System..."

if [ ! -f "models/checkpoints/best_model_v2.pth" ]; then
    echo "Downloading trained model from S3..."
    aws s3 cp s3://urban-infra-raw-images/models/best_model_v2.pth \
        models/checkpoints/best_model_v2.pth || \
    echo "Warning: Could not download model from S3. Add your model manually."
fi

echo "Starting API server..."
cd src/api && python3 main.py &

echo "Starting frontend server..."
cd /app/src/frontend && python3 -m http.server 3000 --bind 0.0.0.0 &

wait
