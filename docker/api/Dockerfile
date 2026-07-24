FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    fastapi==0.111.0 \
    uvicorn[standard]==0.30.1 \
    pydantic-settings==2.3.4 \
    scikit-learn==1.5.1 \
    pandas==2.2.3 \
    numpy==1.26.4 \
    mlflow==2.15.1 \
    evidently==0.4.30 \
    minio \
    psycopg2-binary \
    redis

COPY src /app/src

ENV PYTHONPATH=/app/src
EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
