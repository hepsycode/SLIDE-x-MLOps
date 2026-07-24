#!/bin/bash
# Initialize MinIO buckets for SLIDE-x MLOps

set -e

# Wait for MinIO to be ready
until mc alias set local http://minio:9000 ${MINIO_ROOT_USER:-minioadmin} ${MINIO_ROOT_PASSWORD:-minioadmin} 2>/dev/null; do
    echo "Waiting for MinIO..."
    sleep 2
done

echo "MinIO is ready. Creating buckets..."

# Create buckets (ignore errors if they already exist)
mc mb -p local/raw || true
mc mb -p local/cleaned || true
mc mb -p local/features || true
mc mb -p local/artifacts || true
mc mb -p local/reports || true
mc mb -p local/mlflow || true

# Set bucket policies
# MLflow artifacts need to be accessible
mc anonymous set download local/mlflow || true

# Create directory structure in buckets
for isa in arm atmega leon3 riscv thumb artix7; do
    mc cp /dev/null local/raw/${isa}/.keep 2>/dev/null || true
    mc cp /dev/null local/cleaned/${isa}/.keep 2>/dev/null || true
    mc cp /dev/null local/features/${isa}/.keep 2>/dev/null || true
done

echo "MinIO buckets initialized successfully!"
