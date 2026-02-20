"""Caching layer with Redis integration for video analysis results."""
from typing import Any, Optional, Dict, List, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import hashlib
import pickle
import asyncio
from pathlib import Path

try:
    import redis
    from redis import asyncio as aioredis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class CacheEntry:
    """Cache entry metadata."""
    key: str
    value: Any
    ttl: int = 3600  # Time to live in seconds
    created_at: datetime = field(default_factory=datetime.utcnow)
    tags: List[str] = field(default_factory=list)
    version: str = "1.0"
    hit_count: int = 0


@dataclass
class CacheStats:
    """Cache statistics."""
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    total_entries: int = 0
    hit_rate: float = 0.0

    def update_hit_rate(self):
        """Update hit rate calculation."""
        total = self.hits + self.misses
        self.hit_rate = self.hits / total if total > 0 else 0.0


class CacheStrategy:
    """Base cache strategy for invalidation."""
    name = "base"

    def should_evict(self, entry: CacheEntry, stats: CacheStats) -> bool:
        """Determine if entry should be evicted."""
        return False

    def get_key(self, *args, **kwargs) -> str:
        """Generate cache key from arguments."""
        return ""


class TTLStrategy(CacheStrategy):
    """Time-to-live based eviction strategy."""
    name = "ttl"

    def should_evict(self, entry: CacheEntry, stats: CacheStats) -> bool:
        """Evict based on TTL expiration."""
        age = (datetime.utcnow() - entry.created_at).total_seconds()
        return age >= entry.ttl


class LFUStrategy(CacheStrategy):
    """Least frequently used eviction strategy."""
    name = "lfu"

    def should_evict(self, entry: CacheEntry, stats: CacheStats) -> bool:
        """Evict least frequently used entries when cache is full."""
        return entry.hit_count == 0


class LRUStrategy(CacheStrategy):
    """Least recently used eviction strategy."""
    name = "lru"

    def should_evict(self, entry: CacheEntry, stats: CacheStats) -> bool:
        """Evict least recently used entries when cache is full."""
        # This would need last_access timestamp
        return False


class VideoAnalysisCache:
    """
    Caching layer for video analysis results with Redis backend.

    Features:
    - Video analysis caching with configurable TTL
    - Redis integration with async support
    - Cache invalidation strategies (TTL, LFU, LRU)
    - Tag-based cache clearing
    - Fallback to in-memory cache if Redis unavailable
    """

    def __init__(
        self,
        redis_url: Optional[str] = None,
        default_ttl: int = 3600,
        strategy: str = "ttl",
        max_memory_entries: int = 1000,
        use_redis: bool = True
    ):
        """
        Initialize video analysis cache.

        Args:
            redis_url: Redis connection URL
            default_ttl: Default time-to-live in seconds
            strategy: Eviction strategy (ttl, lfu, lru)
            max_memory_entries: Max entries for in-memory fallback
            use_redis: Whether to use Redis (falls back to in-memory)
        """
        self.redis_url = redis_url or config.redis_url
        self.default_ttl = default_ttl
        self.strategy_name = strategy
        self.max_memory_entries = max_memory_entries
        self.use_redis = use_redis and REDIS_AVAILABLE

        # Initialize strategy
        strategies = {
            "ttl": TTLStrategy,
            "lfu": LFUStrategy,
            "lru": LRUStrategy
        }
        self.strategy = strategies.get(strategy, TTLStrategy)()

        # Redis clients
        self._redis_client = None
        self._async_redis_client = None

        # In-memory fallback
        self._memory_cache: Dict[str, CacheEntry] = {}
        self._stats = CacheStats()

        if self.use_redis:
            self._connect_redis()
        else:
            logger.info("Redis not available, using in-memory cache")

        logger.info(f"VideoAnalysisCache initialized (strategy: {strategy})")

    def _connect_redis(self):
        """Connect to Redis server."""
        try:
            self._redis_client = redis.from_url(
                self.redis_url,
                decode_responses=False,
                socket_timeout=5,
                socket_connect_timeout=5
            )
            # Test connection
            self._redis_client.ping()
            logger.info(f"Connected to Redis at {self.redis_url}")
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}, using in-memory cache")
            self.use_redis = False

    async def _connect_async_redis(self):
        """Connect to async Redis client."""
        if not REDIS_AVAILABLE:
            return

        try:
            self._async_redis_client = await aioredis.from_url(
                self.redis_url,
                decode_responses=False
            )
            await self._async_redis_client.ping()
            logger.info(f"Async Redis connected at {self.redis_url}")
        except Exception as e:
            logger.warning(f"Failed to connect async Redis: {e}")

    def generate_key(
        self,
        video_path: str,
        analysis_type: str = "enhanced",
        version: str = "2.0",
        **params
    ) -> str:
        """
        Generate cache key for video analysis.

        Args:
            video_path: Path to video file
            analysis_type: Type of analysis
            version: Analysis version
            **params: Additional parameters for analysis

        Returns:
            Cache key string
        """
        # Create base key
        key_parts = [analysis_type, version]

        # Add video identifier (hash of path for consistency)
        video_hash = hashlib.md5(video_path.encode()).hexdigest()[:12]
        key_parts.append(video_hash)

        # Add parameters if any
        if params:
            params_str = json.dumps(params, sort_keys=True)
            params_hash = hashlib.md5(params_str.encode()).hexdigest()[:8]
            key_parts.append(params_hash)

        return ":".join(key_parts)

    def get(self, key: str) -> Optional[Any]:
        """
        Get value from cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found
        """
        try:
            if self.use_redis and self._redis_client:
                # Try Redis first
                data = self._redis_client.get(key)
                if data:
                    entry = pickle.loads(data)
                    entry.hit_count += 1
                    # Update hit count in Redis
                    self._redis_client.set(key, pickle.dumps(entry), ex=entry.ttl)
                    self._stats.hits += 1
                    self._stats.update_hit_rate()
                    return entry.value

            # Fall back to memory cache
            if key in self._memory_cache:
                entry = self._memory_cache[key]
                # Check if expired
                if not self.strategy.should_evict(entry, self._stats):
                    entry.hit_count += 1
                    self._stats.hits += 1
                    self._stats.update_hit_rate()
                    return entry.value
                else:
                    # Remove expired entry
                    del self._memory_cache[key]
                    self._stats.evictions += 1

            self._stats.misses += 1
            self._stats.update_hit_rate()
            return None

        except Exception as e:
            logger.error(f"Cache get error: {e}")
            self._stats.misses += 1
            return None

    async def get_async(self, key: str) -> Optional[Any]:
        """Async get from cache."""
        if self.use_redis:
            if not self._async_redis_client:
                await self._connect_async_redis()

            if self._async_redis_client:
                try:
                    data = await self._async_redis_client.get(key)
                    if data:
                        entry = pickle.loads(data)
                        entry.hit_count += 1
                        await self._async_redis_client.set(key, pickle.dumps(entry), ex=entry.ttl)
                        self._stats.hits += 1
                        self._stats.update_hit_rate()
                        return entry.value
                except Exception as e:
                    logger.error(f"Async cache get error: {e}")

        # Fall back to sync get
        return self.get(key)

    def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        tags: Optional[List[str]] = None
    ) -> bool:
        """
        Set value in cache.

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time-to-live in seconds (uses default if None)
            tags: Tags for group invalidation

        Returns:
            True if successful
        """
        try:
            ttl = ttl or self.default_ttl
            entry = CacheEntry(
                key=key,
                value=value,
                ttl=ttl,
                tags=tags or []
            )

            if self.use_redis and self._redis_client:
                # Store in Redis
                self._redis_client.set(key, pickle.dumps(entry), ex=ttl)
                self._stats.total_entries += 1
                return True

            # Store in memory cache
            # Evict old entries if necessary
            if len(self._memory_cache) >= self.max_memory_entries:
                self._evict_lru_memory()

            self._memory_cache[key] = entry
            self._stats.total_entries = len(self._memory_cache)
            return True

        except Exception as e:
            logger.error(f"Cache set error: {e}")
            return False

    async def set_async(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None,
        tags: Optional[List[str]] = None
    ) -> bool:
        """Async set in cache."""
        if self.use_redis:
            if not self._async_redis_client:
                await self._connect_async_redis()

            if self._async_redis_client:
                try:
                    ttl = ttl or self.default_ttl
                    entry = CacheEntry(
                        key=key,
                        value=value,
                        ttl=ttl,
                        tags=tags or []
                    )
                    await self._async_redis_client.set(key, pickle.dumps(entry), ex=ttl)
                    self._stats.total_entries += 1
                    return True
                except Exception as e:
                    logger.error(f"Async cache set error: {e}")

        # Fall back to sync set
        return self.set(key, value, ttl, tags)

    def delete(self, key: str) -> bool:
        """Delete entry from cache."""
        try:
            if self.use_redis and self._redis_client:
                self._redis_client.delete(key)
                self._stats.total_entries = max(0, self._stats.total_entries - 1)
                return True

            if key in self._memory_cache:
                del self._memory_cache[key]
                self._stats.total_entries = len(self._memory_cache)
                return True

            return False

        except Exception as e:
            logger.error(f"Cache delete error: {e}")
            return False

    async def delete_async(self, key: str) -> bool:
        """Async delete from cache."""
        if self.use_redis and self._async_redis_client:
            try:
                await self._async_redis_client.delete(key)
                self._stats.total_entries = max(0, self._stats.total_entries - 1)
                return True
            except Exception as e:
                logger.error(f"Async cache delete error: {e}")

        return self.delete(key)

    def clear_by_tag(self, tag: str) -> int:
        """
        Clear all cache entries with a specific tag.

        Args:
            tag: Tag to clear

        Returns:
            Number of entries cleared
        """
        cleared = 0

        try:
            if self.use_redis and self._redis_client:
                # Scan for keys with tag
                for key in self._redis_client.scan_iter(f"*{tag}*"):
                    try:
                        data = self._redis_client.get(key)
                        if data:
                            entry = pickle.loads(data)
                            if tag in entry.tags:
                                self._redis_client.delete(key)
                                cleared += 1
                    except:
                        continue

            # Clear from memory cache
            keys_to_delete = [
                key for key, entry in self._memory_cache.items()
                if tag in entry.tags
            ]
            for key in keys_to_delete:
                del self._memory_cache[key]
                cleared += 1

            self._stats.total_entries = len(self._memory_cache) if not self.use_redis else self._stats.total_entries - cleared
            logger.info(f"Cleared {cleared} entries with tag: {tag}")

        except Exception as e:
            logger.error(f"Tag clear error: {e}")

        return cleared

    def clear_all(self) -> bool:
        """Clear all cache entries."""
        try:
            if self.use_redis and self._redis_client:
                self._redis_client.flushdb()
                self._stats.total_entries = 0
                return True

            self._memory_cache.clear()
            self._stats.total_entries = 0
            return True

        except Exception as e:
            logger.error(f"Cache clear error: {e}")
            return False

    def _evict_lru_memory(self):
        """Evict least recently used entry from memory cache."""
        if not self._memory_cache:
            return

        # Find entry with lowest hit count
        lru_key = min(self._memory_cache.keys(), key=lambda k: self._memory_cache[k].hit_count)
        del self._memory_cache[lru_key]
        self._stats.evictions += 1

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "hits": self._stats.hits,
            "misses": self._stats.misses,
            "hit_rate": self._stats.hit_rate,
            "evictions": self._stats.evictions,
            "total_entries": self._stats.total_entries,
            "backend": "redis" if self.use_redis else "memory",
            "strategy": self.strategy_name
        }

    def cache_video_analysis(
        self,
        video_path: str,
        analysis_result: Any,
        analysis_type: str = "enhanced",
        ttl: Optional[int] = None
    ) -> bool:
        """
        Cache video analysis result.

        Args:
            video_path: Path to video file
            analysis_result: Analysis result to cache
            analysis_type: Type of analysis performed
            ttl: Time-to-live in seconds

        Returns:
            True if cached successfully
        """
        key = self.generate_key(video_path, analysis_type)
        tags = [analysis_type, "video_analysis"]

        return self.set(key, analysis_result, ttl=ttl, tags=tags)

    def get_cached_analysis(
        self,
        video_path: str,
        analysis_type: str = "enhanced"
    ) -> Optional[Any]:
        """
        Get cached video analysis result.

        Args:
            video_path: Path to video file
            analysis_type: Type of analysis

        Returns:
            Cached analysis result or None
        """
        key = self.generate_key(video_path, analysis_type)
        return self.get(key)

    async def cache_video_analysis_async(
        self,
        video_path: str,
        analysis_result: Any,
        analysis_type: str = "enhanced",
        ttl: Optional[int] = None
    ) -> bool:
        """Async cache video analysis result."""
        key = self.generate_key(video_path, analysis_type)
        tags = [analysis_type, "video_analysis"]
        return await self.set_async(key, analysis_result, ttl=ttl, tags=tags)

    async def get_cached_analysis_async(
        self,
        video_path: str,
        analysis_type: str = "enhanced"
    ) -> Optional[Any]:
        """Async get cached video analysis result."""
        key = self.generate_key(video_path, analysis_type)
        return await self.get_async(key)

    def invalidate_video(self, video_path: str) -> bool:
        """Invalidate all cached analysis for a video."""
        # Clear all analysis types for this video
        video_hash = hashlib.md5(video_path.encode()).hexdigest()[:12]
        cleared = 0

        try:
            if self.use_redis and self._redis_client:
                for key in self._redis_client.scan_iter(f"*{video_hash}"):
                    self._redis_client.delete(key)
                    cleared += 1

            # Clear from memory
            keys_to_delete = [k for k in self._memory_cache if video_hash in k]
            for key in keys_to_delete:
                del self._memory_cache[key]
                cleared += 1

            logger.info(f"Invalidated {cleared} cache entries for video: {video_path}")

        except Exception as e:
            logger.error(f"Video invalidation error: {e}")

        return cleared > 0

    def warm_cache(
        self,
        video_paths: List[str],
        analysis_func: Callable,
        analysis_type: str = "enhanced"
    ) -> Dict[str, bool]:
        """
        Warm cache by pre-analyzing videos.

        Args:
            video_paths: List of video paths to analyze
            analysis_func: Function to call for analysis
            analysis_type: Type of analysis being performed

        Returns:
            Dictionary mapping video path to success status
        """
        results = {}

        for video_path in video_paths:
            # Check if already cached
            cached = self.get_cached_analysis(video_path, analysis_type)
            if cached is not None:
                results[video_path] = True
                continue

            # Perform analysis and cache
            try:
                analysis_result = analysis_func(video_path)
                success = self.cache_video_analysis(video_path, analysis_result, analysis_type)
                results[video_path] = success
            except Exception as e:
                logger.error(f"Cache warming failed for {video_path}: {e}")
                results[video_path] = False

        return results

    def close(self):
        """Close cache connections."""
        if self._redis_client:
            try:
                self._redis_client.close()
            except:
                pass

        if self._async_redis_client:
            try:
                # Close async client
                import asyncio
                asyncio.create_task(self._async_redis_client.close())
            except:
                pass

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


def create_video_analysis_cache(**kwargs) -> VideoAnalysisCache:
    """Factory function to create VideoAnalysisCache instance."""
    return VideoAnalysisCache(**kwargs)
