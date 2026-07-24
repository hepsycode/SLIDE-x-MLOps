FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir \
    bentoml>=1.2.0 \
    scikit-learn>=1.5.1 \
    pandas>=2.2.3 \
    numpy>=1.26.4 \
    mlflow>=2.15.1 \
    xgboost \
    lightgbm \
    catboost \
    minio \
    redis \
    pydantic>=2.0.0 \
    pydantic-settings>=2.3.4

# Copy SLIDE-x-ML code for model loading utilities
COPY repos/SLIDE-x-ML /app

ENV PYTHONPATH=/app
ENV MLFLOW_TRACKING_URI=http://mlflow:5000
ENV BENTOML_HOME=/bentoml

# Create BentoML home directory
RUN mkdir -p /bentoml

EXPOSE 3000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:3000/health || exit 1

# Start BentoML server
# By default, starts a simple HTTP server
# To serve a specific model, override with: bentoml serve <service>:svc
CMD ["python", "-m", "http.server", "3000"]
