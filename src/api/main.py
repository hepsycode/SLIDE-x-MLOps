"""FastAPI application for SLIDE-x MLOps API."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from slidex.config import get_settings
from api.routes import data, features, models, inference, monitoring

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    settings = get_settings()
    logger.info(f"Starting SLIDE-x MLOps API (env: {settings.environment})")
    yield
    logger.info("Shutting down SLIDE-x MLOps API")


def create_app() -> FastAPI:
    """Create and configure FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="SLIDE-x MLOps API",
        description="Production-grade ML pipeline API for embedded systems",
        version=settings.version,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include routers
    app.include_router(data.router, prefix="/api/v1/data", tags=["Data"])
    app.include_router(features.router, prefix="/api/v1/features", tags=["Features"])
    app.include_router(models.router, prefix="/api/v1/models", tags=["Models"])
    app.include_router(inference.router, prefix="/api/v1/predict", tags=["Inference"])
    app.include_router(monitoring.router, prefix="/api/v1/monitoring", tags=["Monitoring"])

    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        return {"status": "healthy", "version": settings.version}

    @app.get("/")
    async def root():
        """Root endpoint."""
        return {
            "name": "SLIDE-x MLOps API",
            "version": settings.version,
            "docs": "/docs",
        }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.debug,
    )
