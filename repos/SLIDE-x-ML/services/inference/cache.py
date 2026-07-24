"""Prediction Cache for SLIDE-x-ML inference service."""

import json
import logging
from datetime import timedelta
from typing import Any, Optional

import redis

from config.settings import get_settings

logger = logging.getLogger(__name__)


class PredictionCache:
    """Redis-based cache for prediction results."""

    DEFAULT_TTL = 3600  # 1 hour

    def __init__(self, ttl: Optional[int] = None):
        self.settings = get_settings()
        self.ttl = ttl or self.DEFAULT_TTL
        self._client: Optional[redis.Redis] = None

    @property
    def client(self) -> redis.Redis:
        """Lazy-load Redis client."""
        if self._client is None:
            self._client = redis.Redis(
                host=self.settings.redis.host,
                port=self.settings.redis.port,
                db=self.settings.redis.db,
                decode_responses=True,
            )
        return self._client

    def _make_key(self, key: str) -> str:
        """Create namespaced cache key."""
        return f"slidex:prediction:{key}"

    def get(self, key: str) -> Optional[dict]:
        """Get cached prediction.

        Args:
            key: Cache key

        Returns:
            Cached result or None
        """
        try:
            data = self.client.get(self._make_key(key))
            if data:
                return json.loads(data)
            return None
        except redis.RedisError as e:
            logger.warning(f"Cache get failed: {e}")
            return None

    def set(
        self,
        key: str,
        value: dict,
        ttl: Optional[int] = None,
    ) -> bool:
        """Store prediction in cache.

        Args:
            key: Cache key
            value: Result to cache
            ttl: TTL in seconds (optional)

        Returns:
            True if successful
        """
        try:
            ttl = ttl or self.ttl
            self.client.setex(
                self._make_key(key),
                timedelta(seconds=ttl),
                json.dumps(value),
            )
            return True
        except redis.RedisError as e:
            logger.warning(f"Cache set failed: {e}")
            return False

    def delete(self, key: str) -> bool:
        """Delete cached prediction.

        Args:
            key: Cache key

        Returns:
            True if successful
        """
        try:
            self.client.delete(self._make_key(key))
            return True
        except redis.RedisError as e:
            logger.warning(f"Cache delete failed: {e}")
            return False

    def clear(self, pattern: str = "*") -> int:
        """Clear cache entries matching pattern.

        Args:
            pattern: Key pattern to match

        Returns:
            Number of keys deleted
        """
        try:
            keys = self.client.keys(f"slidex:prediction:{pattern}")
            if keys:
                return self.client.delete(*keys)
            return 0
        except redis.RedisError as e:
            logger.warning(f"Cache clear failed: {e}")
            return 0

    def get_stats(self) -> dict:
        """Get cache statistics.

        Returns:
            Stats dict
        """
        try:
            info = self.client.info("stats")
            keys = self.client.keys("slidex:prediction:*")
            return {
                "total_keys": len(keys),
                "hits": info.get("keyspace_hits", 0),
                "misses": info.get("keyspace_misses", 0),
                "hit_rate": info.get("keyspace_hits", 0)
                / max(
                    info.get("keyspace_hits", 0) + info.get("keyspace_misses", 0), 1
                ),
            }
        except redis.RedisError as e:
            logger.warning(f"Cache stats failed: {e}")
            return {}

    def health_check(self) -> bool:
        """Check cache health.

        Returns:
            True if healthy
        """
        try:
            return self.client.ping()
        except redis.RedisError:
            return False
