FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    mlflow==2.15.1 \
    psycopg2-binary \
    boto3

EXPOSE 5000

CMD ["mlflow", "server", \
     "--host", "0.0.0.0", \
     "--port", "5000", \
     "--backend-store-uri", "postgresql://mlops:mlops@postgres:5432/mlflow", \
     "--default-artifact-root", "s3://mlflow/"]
