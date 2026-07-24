-- Create databases for all services
-- This script runs on first PostgreSQL initialization

-- Airflow metadata database
CREATE DATABASE airflow;

-- MLflow metadata database
CREATE DATABASE mlflow;

-- SLIDE-x data and experiments database
CREATE DATABASE slidex;

-- Grant privileges
GRANT ALL PRIVILEGES ON DATABASE airflow TO mlops;
GRANT ALL PRIVILEGES ON DATABASE mlflow TO mlops;
GRANT ALL PRIVILEGES ON DATABASE slidex TO mlops;
