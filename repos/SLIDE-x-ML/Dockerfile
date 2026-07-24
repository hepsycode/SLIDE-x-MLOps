# SLIDE-x-ML Service Dockerfile

FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    python3-tk \
    tk-dev \
    xvfb \
    xauth \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Docker CLI standalone binary
RUN curl -fsSL https://download.docker.com/linux/static/stable/x86_64/docker-27.5.1.tgz | \
    tar xzvf - --strip 1 -C /usr/local/bin docker/docker && \
    chmod +x /usr/local/bin/docker

# Copy project files
COPY pyproject.toml .
COPY config/ ./config/
COPY services/ ./services/
COPY cli/ ./cli/
COPY feature_store/ ./feature_store/

# Install Python dependencies
RUN pip install --no-cache-dir -e .

# Set environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Default command
CMD ["slidex-ml", "--help"]
