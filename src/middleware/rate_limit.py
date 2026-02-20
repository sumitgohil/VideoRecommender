"""Rate limiting middleware for FastAPI applications."""
from typing import Optional, Callable, Dict, Any, Tuple
from datetime import datetime, timezone, timedelta
from enum import Enum
import time
import hashlib
from dataclasses import dataclass

from fastapi import Request, Response, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class RateLimitStrategy(Enum):
    """Rate limiting strategies."""
    SLIDING_WINDOW = "sliding_window"
    TOKEN_BUCKET = "token_bucket"
    FIXED_WINDOW = "fixed_window"


@dataclass
class RateLimitResult:
    """Result of rate limit check."""
    allowed: bool
    remaining: int
    reset_at: Optional[datetime] = None
    limit: int = 1000
    window: int = 3600
    retry_after: Optional[float] = None


class RateLimiter:
    """
    Production rate limiter with multiple strategies.

    Supports:
    - Sliding window rate limiting
    - Token bucket algorithm
    - Fixed window rate limiting
    - Per-IP, per-user, per-API-key limits
    - Distributed rate limiting with Redis
    """

    def __init__(
        self,
        redis_url: Optional[str] = None,
        default_limit: int = 1000,
        default_window: int = 3600,  # seconds
        strategy: RateLimitStrategy = RateLimitStrategy.SLIDING_WINDOW
    ):
        """
        Initialize rate limiter.

        Args:
            redis_url: Redis URL for distributed rate limiting
            default_limit: Default request limit
            default_window: Default window in seconds
            strategy: Rate limiting strategy
        """
        self.redis_url = redis_url or config.redis_url
        self.default_limit = default_limit
        self.default_window = default_window
        self.strategy = strategy

        # Redis client
        self._redis = None
        self._connect_redis()

        # In-memory fallback
        self._memory_store: Dict[str, list] = {}
        self._last_cleanup = datetime.now(timezone.utc)

        logger.info(f"RateLimiter initialized with {strategy.value} strategy")

    def _connect_redis(self):
        """Connect to Redis for distributed rate limiting."""
        if not REDIS_AVAILABLE:
            logger.warning("Redis not available, using in-memory rate limiting")
            return

        try:
            self._redis = redis.from_url(
                self.redis_url,
                decode_responses=False,
                socket_timeout=5
            )
            self._redis.ping()
            logger.info("Connected to Redis for rate limiting")
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}")
            self._redis = None

    def check_rate_limit(
        self,
        identifier: str,
        limit: Optional[int] = None,
        window: Optional[int] = None
    ) -> RateLimitResult:
        """
        Check if request should be rate limited.

        Args:
            identifier: Unique identifier (user_id, api_key, ip_address)
            limit: Request limit (uses default if None)
            window: Time window in seconds (uses default if None)

        Returns:
            RateLimitResult with decision and metadata
        """
        limit = limit or self.default_limit
        window = window or self.default_window

        if self.strategy == RateLimitStrategy.SLIDING_WINDOW:
            return self._check_sliding_window(identifier, limit, window)
        elif self.strategy == RateLimitStrategy.TOKEN_BUCKET:
            return self._check_token_bucket(identifier, limit, window)
        else:
            return self._check_fixed_window(identifier, limit, window)

    def _check_sliding_window(
        self,
        identifier: str,
        limit: int,
        window: int
    ) -> RateLimitResult:
        """Sliding window rate limiting."""
        now = time.time()
        window_start = now - window

        if self._redis:
            # Redis implementation with sorted set
            key = f"ratelimit:sliding:{identifier}"
            pipe = self._redis.pipeline()

            # Remove old entries
            pipe.zremrangeb(key, 0, window_start)

            # Count current requests
            pipe.zcard(key)

            # Add current request
            pipe.zadd(key, {str(now): now})

            # Set expiry
            pipe.expire(key, window + 1)

            results = pipe.execute()
            current_count = results[1] + 1

            allowed = current_count <= limit
            remaining = max(0, limit - current_count)

            # Calculate reset time (when oldest request expires)
            if current_count > limit:
                oldest = self._redis.zrange(key, 0, 0, withscores=True)
                if oldest:
                    reset_at = oldest[0][1] + window
                else:
                    reset_at = now + window
            else:
                reset_at = None

            return RateLimitResult(
                allowed=allowed,
                remaining=remaining,
                reset_at=datetime.fromtimestamp(reset_at, tz=timezone.utc) if reset_at else None,
                limit=limit,
                window=window,
                retry_after=reset_at - now if not allowed and reset_at else None
            )

        # In-memory implementation
        if identifier not in self._memory_store:
            self._memory_store[identifier] = []

        # Clean old entries
        self._memory_store[identifier] = [
            t for t in self._memory_store[identifier]
            if t > window_start
        ]

        # Add current request
        self._memory_store[identifier].append(now)

        current_count = len(self._memory_store[identifier])
        allowed = current_count <= limit
        remaining = max(0, limit - current_count)

        # Calculate retry_after
        retry_after = None
        if not allowed and self._memory_store[identifier]:
            oldest = self._memory_store[identifier][0]
            retry_after = oldest + window - now

        return RateLimitResult(
            allowed=allowed,
            remaining=remaining,
            reset_at=datetime.fromtimestamp(now + window, tz=timezone.utc),
            limit=limit,
            window=window,
            retry_after=retry_after
        )

    def _check_token_bucket(
        self,
        identifier: str,
        limit: int,
        window: int
    ) -> RateLimitResult:
        """Token bucket rate limiting."""
        now = time.time()

        if self._redis:
            key = f"ratelimit:token:{identifier}"

            # Get current tokens and last refill
            pipe = self._redis.pipeline()
            pipe.hget(key, "tokens")
            pipe.hget(key, "last_refill")
            results = pipe.execute()

            tokens = float(results[0]) if results[0] else limit
            last_refill = float(results[1]) if results[1] else 0

            # Refill tokens based on time passed
            time_passed = now - last_refill
            refill_amount = (time_passed / window) * limit
            tokens = min(limit, tokens + refill_amount)

            # Consume one token
            allowed = tokens >= 1
            tokens = max(0, tokens - 1)

            # Update state
            self._redis.hset(key, mapping={
                "tokens": tokens,
                "last_refill": now
            })
            self._redis.expire(key, window * 2)

            return RateLimitResult(
                allowed=allowed,
                remaining=int(tokens),
                limit=limit,
                window=window,
                retry_after=(window * (1 - tokens / limit)) if not allowed else None
            )

        # In-memory fallback
        key = f"token:{identifier}"
        state = self._memory_store.get(key, {"tokens": limit, "last_refill": now})

        time_passed = now - state["last_refill"]
        refill_amount = (time_passed / window) * limit
        state["tokens"] = min(limit, state["tokens"] + refill_amount)
        state["last_refill"] = now

        allowed = state["tokens"] >= 1
        state["tokens"] = max(0, state["tokens"] - 1)

        self._memory_store[key] = state

        return RateLimitResult(
            allowed=allowed,
            remaining=int(state["tokens"]),
            limit=limit,
            window=window
        )

    def _check_fixed_window(
        self,
        identifier: str,
        limit: int,
        window: int
    ) -> RateLimitResult:
        """Fixed window rate limiting."""
        now = time.time()
        window_key = int(now // window)

        if self._redis:
            key = f"ratelimit:fixed:{identifier}:{window_key}"

            # Increment counter
            pipe = self._redis.pipeline()
            pipe.incr(key)
            pipe.expire(key, window + 1)
            results = pipe.execute()
            current_count = results[0]

            allowed = current_count <= limit
            remaining = max(0, limit - current_count)

            return RateLimitResult(
                allowed=allowed,
                remaining=remaining,
                reset_at=datetime.fromtimestamp((window_key + 1) * window, tz=timezone.utc),
                limit=limit,
                window=window
            )

        # In-memory fallback
        key = f"fixed:{identifier}:{window_key}"
        current_count = self._memory_store.get(key, 0) + 1
        self._memory_store[key] = current_count

        allowed = current_count <= limit
        remaining = max(0, limit - current_count)

        return RateLimitResult(
            allowed=allowed,
            remaining=remaining,
            reset_at=datetime.fromtimestamp((window_key + 1) * window, tz=timezone.utc),
            limit=limit,
            window=window
        )

    def reset_rate_limit(self, identifier: str):
        """Reset rate limit for identifier."""
        if self._redis:
            # Delete all keys for this identifier
            for key in self._redis.scan_iter(f"ratelimit:*:{identifier}"):
                self._redis.delete(key)

        # Clear memory store
        keys_to_delete = [k for k in self._memory_store.keys() if identifier in k]
        for key in keys_to_delete:
            del self._memory_store[key]


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    FastAPI middleware for rate limiting.

    Usage:
        app = FastAPI()
        app.add_middleware(RateLimitMiddleware)
    """

    def __init__(
        self,
        app: ASGIApp,
        redis_url: Optional[str] = None,
        default_limit: int = 1000,
        default_window: int = 3600,
        trust_proxies: int = 0
    ):
        """
        Initialize rate limiting middleware.

        Args:
            app: ASGI application
            redis_url: Redis URL
            default_limit: Default requests per window
            default_window: Window size in seconds
            trust_proxies: Number of trusted proxies for IP extraction
        """
        super().__init__(app)
        self.default_limit = default_limit
        self.default_window = default_window
        self.trust_proxies = trust_proxies

        self.limiter = RateLimiter(
            redis_url=redis_url,
            default_limit=default_limit,
            default_window=default_window
        )

    async def dispatch(self, request: Request, call_next):
        """Process request with rate limiting."""
        # Extract identifier
        identifier = self._get_identifier(request)

        # Check rate limit
        result = self.limiter.check_rate_limit(
            identifier,
            self.default_limit,
            self.default_window
        )

        # Add rate limit headers
        response = await call_next(request)

        response.headers["X-RateLimit-Limit"] = str(result.limit)
        response.headers["X-RateLimit-Remaining"] = str(result.remaining)
        response.headers["X-RateLimit-Reset"] = str(
            int(result.reset_at.timestamp()) if result.reset_at else ""
        )

        # Block if rate limited
        if not result.allowed:
            raise HTTPException(
                status_code=429,
                detail="Too many requests",
                headers={
                    "Retry-After": str(int(result.retry_after)) if result.retry_after else "60",
                    "X-RateLimit-Limit": str(result.limit),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(
                        int(result.reset_at.timestamp()) if result.reset_at else ""
                    ),
                }
            )

        return response

    def _get_identifier(self, request: Request) -> str:
        """Extract unique identifier from request."""
        # Priority: API key > user ID > IP address

        # Check for API key in header
        api_key = request.headers.get("X-API-Key", "")
        if api_key:
            return f"apikey:{api_key}"

        # Check for user ID from auth (would be set by auth middleware)
        user_id = getattr(request.state, "user_id", None)
        if user_id:
            return f"user:{user_id}"

        # Fall back to IP address
        ip = self._get_client_ip(request)
        return f"ip:{ip}"

    def _get_client_ip(self, request: Request) -> str:
        """Extract client IP address, handling proxies."""
        x_forwarded_for = request.headers.get("X-Forwarded-For")
        if x_forwarded_for:
            # X-Forwarded-For can contain multiple IPs
            ips = [ip.strip() for ip in x_forwarded_for.split(",")]
            # Get the rightmost IP that's not a trusted proxy
            if len(ips) > self.trust_proxies:
                return ips[-(1 + self.trust_proxies)]
            return ips[-1]

        return request.client.host if request.client else "unknown"


def create_rate_limiter(**kwargs) -> RateLimiter:
    """Factory function to create RateLimiter instance."""
    return RateLimiter(**kwargs)
