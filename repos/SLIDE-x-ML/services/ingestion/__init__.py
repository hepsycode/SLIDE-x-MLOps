"""Ingestion Service for SLIDE-x-ML."""

from services.ingestion.loader import DataLoader
from services.ingestion.parser import CSVParser

__all__ = ["DataLoader", "CSVParser"]
