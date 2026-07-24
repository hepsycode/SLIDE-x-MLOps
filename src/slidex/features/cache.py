"""Redis-based feature caching for SLIDE-x."""

from __future__ import annotations

import json
import logging
from typing import Optional

import redis

from slidex.config import get_settings, ISA

logger = logging.getLogger(__name__)


class FeatureCache:
    """Redis-based cache for feature vectors and inference results."""

    def __init__(self, settings=None):
        self.settings = settings or get_settings()
        self._client: Optional[redis.Redis] = None

    @property
    def client(self) -> redis.Redis:
        """Lazy initialization of Redis client."""
        if self._client is None:
            self._client = redis.from_url(
                self.settings.redis.url,
                decode_responses=True,
            )
        return self._client

    def _make_key(self, prefix: str, isa: ISA, identifier: str) -> str:
        """Create a cache key."""
        return f"slidex:{prefix}:{isa.value}:{identifier}"

    def get_features(
        self,
        isa: ISA,
        benchmark_id: str,
    ) -> Optional[dict]:
        """Get cached feature vector for a benchmark.

        Args:
            isa: ISA type
            benchmark_id: Unique benchmark identifier

        Returns:
            Feature dictionary or None if not cached
        """
        key = self._make_key("features", isa, benchmark_id)
        try:
            data = self.client.get(key)
            if data:
                return json.loads(data)
        except Exception as e:
            logger.warning(f"Redis get error: {e}")
        return None

    def set_features(
        self,
        isa: ISA,
        benchmark_id: str,
        features: dict,
        ttl_seconds: int = 3600,
    ) -> bool:
        """Cache feature vector for a benchmark.

        Args:
            isa: ISA type
            benchmark_id: Unique benchmark identifier
            features: Feature dictionary
            ttl_seconds: Time to live in seconds

        Returns:
            True if successful
        """
        key = self._make_key("features", isa, benchmark_id)
        try:
            self.client.setex(key, ttl_seconds, json.dumps(features))
            return True
        except Exception as e:
            logger.warning(f"Redis set error: {e}")
            return False

    def get_prediction(
        self,
        isa: ISA,
        feature_hash: str,
    ) -> Optional[dict]:
        """Get cached prediction for a feature hash.

        Args:
            isa: ISA type
            feature_hash: Hash of feature vector

        Returns:
            Prediction dictionary or None if not cached
        """
        key = self._make_key("prediction", isa, feature_hash)
        try:
            data = self.client.get(key)
            if data:
                return json.loads(data)
        except Exception as e:
            logger.warning(f"Redis get error: {e}")
        return None

    def set_prediction(
        self,
        isa: ISA,
        feature_hash: str,
        prediction: dict,
        ttl_seconds: int = 1800,
    ) -> bool:
        """Cache prediction for a feature hash.

        Args:
            isa: ISA type
            feature_hash: Hash of feature vector
            prediction: Prediction dictionary
            ttl_seconds: Time to live in seconds

        Returns:
            True if successful
        """
        key = self._make_key("prediction", isa, feature_hash)
        try:
            self.client.setex(key, ttl_seconds, json.dumps(prediction))
            return True
        except Exception as e:
            logger.warning(f"Redis set error: {e}")
            return False

    def invalidate_isa(self, isa: ISA) -> int:
        """Invalidate all cached data for an ISA.

        Args:
            isa: ISA type

        Returns:
            Number of keys deleted
        """
        pattern = f"slidex:*:{isa.value}:*"
        try:
            keys = list(self.client.scan_iter(match=pattern))
            if keys:
                return self.client.delete(*keys)
        except Exception as e:
            logger.warning(f"Redis invalidate error: {e}")
        return 0

    def get_stats(self) -> dict:
        """Get cache statistics."""
        try:
            info = self.client.info("memory")
            return {
                "used_memory": info.get("used_memory_human", "unknown"),
                "connected_clients": self.client.info("clients").get(
                    "connected_clients", 0
                ),
            }
        except Exception as e:
            logger.warning(f"Redis stats error: {e}")
            return {"error": str(e)}

    def ping(self) -> bool:
        """Check Redis connection."""
        try:
            return self.client.ping()
        except Exception:
            return False
