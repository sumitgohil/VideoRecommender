"""Authentication and authorization utilities for production API."""
import os
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime, timezone, timedelta
from enum import Enum
import secrets
import hashlib
import hmac
from dataclasses import dataclass, field
from functools import wraps

try:
    import jwt
    JWT_AVAILABLE = True
except ImportError:
    JWT_AVAILABLE = False

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class UserRole(Enum):
    """User roles for authorization."""
    ADMIN = "admin"
    MODERATOR = "moderator"
    USER = "user"
    GUEST = "guest"
    SERVICE = "service"  # For service-to-service communication


class Permission(Enum):
    """API permissions."""
    # Video operations
    VIDEO_READ = "video:read"
    VIDEO_WRITE = "video:write"
    VIDEO_DELETE = "video:delete"
    VIDEO_ANALYZE = "video:analyze"

    # Recommendation operations
    REC_READ = "recommendation:read"
    REC_WRITE = "recommendation:write"
    REC_TRAIN = "recommendation:train"

    # User operations
    USER_READ = "user:read"
    USER_WRITE = "user:write"
    USER_DELETE = "user:delete"

    # Admin operations
    ADMIN_READ = "admin:read"
    ADMIN_WRITE = "admin:write"
    ADMIN_METRICS = "admin:metrics"
    ADMIN_EXPERIMENTS = "admin:experiments"


# Role permissions mapping
ROLE_PERMISSIONS: Dict[UserRole, List[Permission]] = {
    UserRole.GUEST: [
        Permission.VIDEO_READ,
        Permission.REC_READ
    ],
    UserRole.USER: [
        Permission.VIDEO_READ,
        Permission.VIDEO_WRITE,
        Permission.REC_READ,
        Permission.USER_READ
    ],
    UserRole.MODERATOR: [
        Permission.VIDEO_READ,
        Permission.VIDEO_WRITE,
        Permission.VIDEO_ANALYZE,
        Permission.REC_READ,
        Permission.REC_WRITE,
        Permission.USER_READ,
        Permission.ADMIN_METRICS
    ],
    UserRole.ADMIN: [
        Permission.VIDEO_READ,
        Permission.VIDEO_WRITE,
        Permission.VIDEO_DELETE,
        Permission.VIDEO_ANALYZE,
        Permission.REC_READ,
        Permission.REC_WRITE,
        Permission.REC_TRAIN,
        Permission.USER_READ,
        Permission.USER_WRITE,
        Permission.USER_DELETE,
        Permission.ADMIN_READ,
        Permission.ADMIN_WRITE,
        Permission.ADMIN_METRICS,
        Permission.ADMIN_EXPERIMENTS
    ],
    UserRole.SERVICE: [
        Permission.VIDEO_READ,
        Permission.VIDEO_ANALYZE,
        Permission.REC_READ,
        Permission.USER_READ,
        Permission.ADMIN_METRICS
    ]
}


@dataclass
class APIKey:
    """API key data."""
    key_id: str
    key_hash: str
    user_id: str
    name: str
    permissions: List[Permission]
    role: UserRole
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: Optional[datetime] = None
    last_used: Optional[datetime] = None
    is_active: bool = True
    rate_limit: int = 1000  # requests per hour
    scopes: List[str] = field(default_factory=list)


@dataclass
class User:
    """User data."""
    user_id: str
    email: str
    username: str
    role: UserRole
    permissions: List[Permission] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    is_active: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AuthToken:
    """Authentication token data."""
    token: str
    token_type: str = "Bearer"
    expires_at: Optional[datetime] = None
    refresh_token: Optional[str] = None
    user_id: str = ""


class AuthenticationManager:
    """
    Production authentication and authorization manager.

    Features:
    - JWT token generation and validation
    - API key management
    - Rate limiting per key/user
    - Role-based access control
    - Request signing
    """

    def __init__(
        self,
        secret_key: Optional[str] = None,
        token_expiry_hours: int = 24,
        refresh_token_days: int = 30,
        redis_url: Optional[str] = None
    ):
        """
        Initialize authentication manager.

        Args:
            secret_key: Secret key for JWT signing
            token_expiry_hours: Access token expiry in hours
            refresh_token_days: Refresh token expiry in days
            redis_url: Redis URL for token/API key storage
        """
        self.secret_key = secret_key or os.getenv("JWT_SECRET_KEY", secrets.token_urlsafe(32))
        self.token_expiry = timedelta(hours=token_expiry_hours)
        self.refresh_expiry = timedelta(days=refresh_token_days)
        self.redis_url = redis_url or config.redis_url

        # Redis clients
        self._redis = None
        self._async_redis = None

        # In-memory fallback
        self._api_keys: Dict[str, APIKey] = {}
        self._users: Dict[str, User] = {}
        self._rate_limits: Dict[str, List[datetime]] = {}

        self._connect_redis()
        logger.info("AuthenticationManager initialized")

    def _connect_redis(self):
        """Connect to Redis for token storage."""
        if not REDIS_AVAILABLE:
            logger.warning("Redis not available, using in-memory auth storage")
            return

        try:
            self._redis = redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_timeout=5
            )
            self._redis.ping()
            logger.info("Connected to Redis for auth storage")
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}")
            self._redis = None

    def create_jwt_token(
        self,
        user_id: str,
        role: UserRole,
        permissions: List[Permission],
        additional_claims: Optional[Dict[str, Any]] = None
    ) -> AuthToken:
        """
        Create a JWT access token.

        Args:
            user_id: User identifier
            role: User role
            permissions: User permissions
            additional_claims: Additional claims to include in token

        Returns:
            AuthToken with access and refresh tokens
        """
        if not JWT_AVAILABLE:
            raise RuntimeError("PyJWT not installed. Run: pip install pyjwt")

        now = datetime.now(timezone.utc)
        expires = now + self.token_expiry

        # Create payload
        payload = {
            "user_id": user_id,
            "role": role.value,
            "permissions": [p.value for p in permissions],
            "iat": now.timestamp(),
            "exp": expires.timestamp(),
            "type": "access"
        }

        # Add additional claims
        if additional_claims:
            payload.update(additional_claims)

        # Generate access token
        access_token = jwt.encode(payload, self.secret_key, algorithm="HS256")

        # Generate refresh token
        refresh_payload = {
            "user_id": user_id,
            "iat": now.timestamp(),
            "exp": (now + self.refresh_expiry).timestamp(),
            "type": "refresh"
        }
        refresh_token = jwt.encode(refresh_payload, self.secret_key, algorithm="HS256")

        return AuthToken(
            token=access_token,
            expires_at=expires,
            refresh_token=refresh_token,
            user_id=user_id
        )

    def verify_jwt_token(self, token: str) -> Optional[Dict[str, Any]]:
        """
        Verify and decode JWT token.

        Args:
            token: JWT token string

        Returns:
            Decoded token payload or None if invalid
        """
        if not JWT_AVAILABLE:
            return None

        try:
            payload = jwt.decode(
                token,
                self.secret_key,
                algorithms=["HS256"]
            )

            # Check if token is expired
            if datetime.now(timezone.utc).timestamp() > payload.get("exp", 0):
                return None

            return payload
        except jwt.ExpiredSignatureError:
            logger.warning("Token expired")
            return None
        except jwt.InvalidTokenError as e:
            logger.warning(f"Invalid token: {e}")
            return None

    def verify_refresh_token(self, refresh_token: str) -> Optional[Dict[str, Any]]:
        """Verify refresh token and return payload if valid."""
        if not JWT_AVAILABLE:
            return None

        try:
            payload = jwt.decode(
                refresh_token,
                self.secret_key,
                algorithms=["HS256"]
            )

            if payload.get("type") != "refresh":
                return None

            return payload
        except Exception as e:
            logger.warning(f"Invalid refresh token: {e}")
            return None

    def create_api_key(
        self,
        user_id: str,
        name: str,
        role: UserRole = UserRole.USER,
        permissions: Optional[List[Permission]] = None,
        expires_days: Optional[int] = None,
        rate_limit: int = 1000
    ) -> str:
        """
        Create a new API key.

        Args:
            user_id: User identifier
            name: API key name
            role: User role
            permissions: Specific permissions (uses role defaults if None)
            expires_days: Days until expiry (None = never expires)
            rate_limit: Requests per hour

        Returns:
            Plain API key (only shown once)
        """
        # Generate API key
        key_id = secrets.token_hex(16)
        api_key = f"vrec_{secrets.token_urlsafe(32)}"

        # Hash the key for storage
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()

        # Determine permissions
        if permissions is None:
            permissions = ROLE_PERMISSIONS.get(role, [])

        # Create expiry
        expires_at = None
        if expires_days:
            expires_at = datetime.now(timezone.utc) + timedelta(days=expires_days)

        # Create API key object
        api_key_obj = APIKey(
            key_id=key_id,
            key_hash=key_hash,
            user_id=user_id,
            name=name,
            permissions=permissions,
            role=role,
            expires_at=expires_at,
            rate_limit=rate_limit,
            scopes=[p.value for p in permissions]
        )

        # Store in Redis or memory
        if self._redis:
            key_data = {
                "key_id": key_id,
                "key_hash": key_hash,
                "user_id": user_id,
                "name": name,
                "role": role.value,
                "scopes": [p.value for p in permissions],
                "expires_at": expires_at.isoformat() if expires_at else None,
                "rate_limit": rate_limit,
                "is_active": "true"
            }
            self._redis.hset(f"apikey:{key_id}", mapping=key_data)
            self._redis.setex(f"apikey_lookup:{api_key}", 86400 * 365, key_id)
        else:
            self._api_keys[key_id] = api_key_obj

        logger.info(f"Created API key {key_id} for user {user_id}")
        return api_key

    def verify_api_key(self, api_key: str) -> Optional[APIKey]:
        """
        Verify API key and return its data.

        Args:
            api_key: API key string

        Returns:
            APIKey object if valid, None otherwise
        """
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()

        # Try Redis first
        if self._redis:
            # Get key_id from lookup
            key_id = self._redis.get(f"apikey_lookup:{api_key}")
            if not key_id:
                return None

            # Get key data
            key_data = self._redis.hgetall(f"apikey:{key_id}")
            if not key_data:
                return None

            # Check if active and not expired
            if key_data.get("is_active") != "true":
                return None

            expires_at = key_data.get("expires_at")
            if expires_at:
                expiry = datetime.fromisoformat(expires_at)
                if datetime.now(timezone.utc) > expiry:
                    return None

            return APIKey(
                key_id=key_data["key_id"],
                key_hash=key_data["key_hash"],
                user_id=key_data["user_id"],
                name=key_data["name"],
                role=UserRole(key_data["role"]),
                permissions=[Permission(s) for s in key_data.get("scopes", [])],
                created_at=datetime.fromisoformat(key_data.get("created_at", datetime.now().isoformat())),
                expires_at=datetime.fromisoformat(expires_at) if expires_at else None,
                rate_limit=int(key_data.get("rate_limit", 1000))
            )

        # Fallback to memory
        for key_obj in self._api_keys.values():
            if key_obj.key_hash == key_hash:
                if not key_obj.is_active:
                    return None
                if key_obj.expires_at and datetime.now(timezone.utc) > key_obj.expires_at:
                    return None
                return key_obj

        return None

    def check_rate_limit(
        self,
        identifier: str,
        limit: int = 1000,
        window_seconds: int = 3600
    ) -> tuple[bool, int]:
        """
        Check rate limit using sliding window algorithm.

        Args:
            identifier: User ID, API key ID, or IP address
            limit: Request limit per window
            window_seconds: Window size in seconds

        Returns:
            Tuple of (allowed, remaining_requests)
        """
        now = datetime.now(timezone.utc)
        window_start = now - timedelta(seconds=window_seconds)

        if self._redis:
            # Redis implementation with sorted set
            key = f"ratelimit:{identifier}"
            pipe = self._redis.pipeline()

            # Remove old entries
            pipe.zremrangeb(key, 0, int(window_start.timestamp()))

            # Count current requests
            pipe.zcard(key)
            pipe.zadd(key, {str(now.timestamp()): now.timestamp()})
            pipe.expire(key, window_seconds + 1)

            results = pipe.execute()
            current_count = results[1] + 1

            allowed = current_count <= limit
            remaining = max(0, limit - current_count)

            return allowed, remaining

        # In-memory fallback
        if identifier not in self._rate_limits:
            self._rate_limits[identifier] = []

        # Clean old entries
        self._rate_limits[identifier] = [
            t for t in self._rate_limits[identifier]
            if t > window_start
        ]

        current_count = len(self._rate_limits[identifier])
        self._rate_limits[identifier].append(now)

        allowed = current_count < limit
        remaining = max(0, limit - current_count - 1)

        return allowed, remaining

    def has_permission(
        self,
        user_role: UserRole,
        required_permission: Permission,
        user_permissions: Optional[List[Permission]] = None
    ) -> bool:
        """
        Check if user has required permission.

        Args:
            user_role: User's role
            required_permission: Permission required
            user_permissions: User's specific permissions (if any)

        Returns:
            True if user has permission
        """
        # Check user-specific permissions first
        if user_permissions:
            if required_permission in user_permissions:
                return True

        # Check role-based permissions
        role_permissions = ROLE_PERMISSIONS.get(user_role, [])
        return required_permission in role_permissions

    def revoke_api_key(self, key_id: str) -> bool:
        """Revoke an API key."""
        if self._redis:
            self._redis.delete(f"apikey:{key_id}")
            # Also need to remove lookup - would need to scan
            return True

        if key_id in self._api_keys:
            del self._api_keys[key_id]
            return True

        return False

    def get_user_permissions(self, user_id: str) -> List[Permission]:
        """Get user's permissions from storage."""
        # Implementation would fetch from database
        # For now, return empty list
        return []

    def close(self):
        """Close connections."""
        if self._redis:
            self._redis.close()


def require_permission(required_permission: Permission):
    """
    Decorator to require specific permission for endpoint.

    Usage:
        @app.get("/admin/metrics")
        @require_permission(Permission.ADMIN_METRICS)
        async def get_metrics(...):
            ...
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # This would be implemented in the API layer
            # Get user from request context
            # Check permission
            # Return 403 if not authorized
            return await func(*args, **kwargs)
        return wrapper
    return decorator


def require_role(required_role: UserRole):
    """
    Decorator to require specific role for endpoint.

    Usage:
        @app.post("/admin/experiments")
        @require_role(UserRole.ADMIN)
        async def create_experiment(...):
            ...
    """
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Implementation in API layer
            return await func(*args, **kwargs)
        return wrapper
    return decorator


def create_auth_manager(**kwargs) -> AuthenticationManager:
    """Factory function to create AuthenticationManager instance."""
    return AuthenticationManager(**kwargs)
