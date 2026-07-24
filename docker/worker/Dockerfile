FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    scikit-learn==1.5.1 \
    pandas==2.2.3 \
    numpy==1.26.4 \
    pyarrow==15.0.2 \
    mlflow==2.15.1 \
    feast==0.39.1 \
    evidently==0.4.30 \
    minio \
    psycopg2-binary \
    redis \
    pydantic-settings \
    typer \
    xgboost \
    lightgbm

COPY src /app/src

ENV PYTHONPATH=/app/src

CMD ["python", "-m", "slidex.cli.main", "--help"]
