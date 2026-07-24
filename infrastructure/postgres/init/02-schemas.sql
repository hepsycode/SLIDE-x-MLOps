-- Connect to slidex database and create schemas
\c slidex;

-- Schema for data management
CREATE SCHEMA IF NOT EXISTS data;

-- Schema for feature store metadata
CREATE SCHEMA IF NOT EXISTS features;

-- Schema for experiment tracking (supplementary to MLflow)
CREATE SCHEMA IF NOT EXISTS experiments;

-- Schema for monitoring results
CREATE SCHEMA IF NOT EXISTS monitoring;

-- Grant schema privileges
GRANT ALL ON SCHEMA data TO mlops;
GRANT ALL ON SCHEMA features TO mlops;
GRANT ALL ON SCHEMA experiments TO mlops;
GRANT ALL ON SCHEMA monitoring TO mlops;
