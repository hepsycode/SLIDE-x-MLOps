FROM apache/airflow:2.9.3-python3.11

USER root
RUN apt-get update && apt-get install -y --no-install-recommends build-essential docker.io && rm -rf /var/lib/apt/lists/*
USER airflow

RUN pip install --no-cache-dir \
    scikit-learn==1.5.1 \
    pandas==2.2.3 \
    numpy==1.26.4 \
    mlflow==2.15.1 \
    feast==0.39.1 \
    evidently==0.4.30 \
    minio \
    psycopg2-binary \
    redis \
    pydantic-settings \
    typer

ENV PYTHONPATH=/app/src
