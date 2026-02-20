"""Error tracking and monitoring integration."""
import os
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass, field
from enum import Enum
import traceback
import sys
import threading

try:
    import sentry_sdk
    from sentry_sdk.integrations.fastapi import FastApiIntegration
    from sentry_sdk.integrations.redis import RedisIntegration
    SENTRY_AVAILABLE = True
except ImportError:
    SENTRY_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ErrorSeverity(Enum):
    """Error severity levels."""
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"
    FATAL = "fatal"


@dataclass
class ErrorEvent:
    """Error event data."""
    event_id: str
    timestamp: datetime
    level: ErrorSeverity
    message: str
    exception_type: str
    exception_value: str
    traceback: str
    user_id: Optional[str] = None
    request_id: Optional[str] = None
    tags: Dict[str, str] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)
    platform: str = "python"
    environment: str = "production"


@dataclass
class PerformanceMetric:
    """Performance metric data."""
    name: str
    value: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    tags: Dict[str, str] = field(default_factory=dict)
    unit: str = "count"


class ErrorTracker:
    """
    Error tracking and monitoring integration.

    Features:
    - Sentry integration for error tracking
    - Custom error logging
    - Performance metrics tracking
    - Alert triggering
    - Error aggregation
    """

    def __init__(
        self,
        sentry_dsn: Optional[str] = None,
        environment: str = "production",
        sample_rate: float = 1.0,
        traces_sample_rate: float = 0.1,
        redis_url: Optional[str] = None
    ):
        """
        Initialize error tracker.

        Args:
            sentry_dsn: Sentry DSN for error tracking
            environment: Environment name (dev, staging, production)
            sample_rate: Error sampling rate (0-1)
            traces_sample_rate: Performance tracing sample rate
            redis_url: Redis URL for error storage
        """
        self.environment = environment
        self.sample_rate = sample_rate
        self.traces_sample_rate = traces_sample_rate
        self.redis_url = redis_url or config.redis_url

        # Initialize Sentry if available and configured
        self.sentry_enabled = False
        if SENTRY_AVAILABLE and sentry_dsn:
            try:
                sentry_sdk.init(
                    dsn=sentry_dsn,
                    environment=environment,
                    traces_sample_rate=traces_sample_rate,
                    sample_rate=sample_rate,
                    integrations=[
                        FastApiIntegration(),
                        RedisIntegration(),
                    ]
                )
                self.sentry_enabled = True
                logger.info("Sentry initialized for error tracking")
            except Exception as e:
                logger.warning(f"Failed to initialize Sentry: {e}")

        # In-memory error storage
        self._errors: List[ErrorEvent] = []
        self._metrics: List[PerformanceMetric] = []
        self._lock = threading.Lock()

        # Alert thresholds
        self.alert_thresholds = {
            ErrorSeverity.ERROR: 100,  # 100 errors per hour triggers alert
            ErrorSeverity.CRITICAL: 10,
            ErrorSeverity.FATAL: 1
        }

        # Reset counters
        self._error_counts: Dict[ErrorSeverity, int] = {
            severity: 0 for severity in ErrorSeverity
        }
        self._last_reset = datetime.now(timezone.utc)

    def capture_exception(
        self,
        exc: Exception,
        user_id: Optional[str] = None,
        request_id: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
        extra: Optional[Dict[str, Any]] = None,
        level: ErrorSeverity = ErrorSeverity.ERROR
    ) -> str:
        """
        Capture an exception.

        Args:
            exc: Exception to capture
            user_id: Associated user ID
            request_id: Associated request ID
            tags: Additional tags for the error
            extra: Additional context data
            level: Error severity level

        Returns:
            Event ID
        """
        import uuid
        event_id = str(uuid.uuid4())

        # Create error event
        error_event = ErrorEvent(
            event_id=event_id,
            timestamp=datetime.now(timezone.utc),
            level=level,
            message=str(exc),
            exception_type=type(exc).__name__,
            exception_value=str(exc),
            traceback=traceback.format_exc(),
            user_id=user_id,
            request_id=request_id,
            tags=tags or {},
            extra=extra or {},
            environment=self.environment
        )

        # Send to Sentry
        if self.sentry_enabled and self._should_sample():
            sentry_sdk.capture_exception(exc)

        # Store locally
        with self._lock:
            self._errors.append(error_event)
            # Keep only last 1000 errors
            if len(self._errors) > 1000:
                self._errors = self._errors[-1000:]

        # Update counters and check alerts
        self._increment_error_count(level)

        # Log locally
        logger.error(f"Error captured: {event_id} - {level.value} - {str(exc)}")

        return event_id

    def capture_message(
        self,
        message: str,
        level: ErrorSeverity = ErrorSeverity.INFO,
        user_id: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None
    ):
        """Capture a log message."""
        if self.sentry_enabled and self._should_sample():
            sentry_sdk.capture_message(
                level=level.value,
                message=message
            )

        logger.log(
            getattr(logging, level.value.upper(), logging.INFO),
            message
        )

    def record_metric(
        self,
        name: str,
        value: float,
        tags: Optional[Dict[str, str]] = None,
        unit: str = "count"
    ):
        """Record a performance metric."""
        metric = PerformanceMetric(
            name=name,
            value=value,
            tags=tags or {},
            unit=unit
        )

        with self._lock:
            self._metrics.append(metric)
            # Keep only last 10000 metrics
            if len(self._metrics) > 10000:
                self._metrics = self._metrics[-10000:]

        # Send to Sentry if enabled
        if self.sentry_enabled:
            from sentry_sdk import push_scope
            with push_scope() as scope:
                for key, value in (tags or {}).items():
                    scope.set_tag(key, value)
                sentry_sdk.metrics.gauge(name, value, unit=unit)

    def _should_sample(self) -> bool:
        """Determine if event should be sampled."""
        import random
        return random.random() < self.sample_rate

    def _increment_error_count(self, level: ErrorSeverity):
        """Increment error counter and check for alerts."""
        self._error_counts[level] += 1

        # Check if alert should be triggered
        threshold = self.alert_thresholds.get(level)
        if threshold and self._error_counts[level] >= threshold:
            self._trigger_alert(level, self._error_counts[level])

        # Reset counters every hour
        if (datetime.now(timezone.utc) - self._last_reset).total_seconds() >= 3600:
            for severity in self._error_counts:
                self._error_counts[severity] = 0
            self._last_reset = datetime.now(timezone.utc)

    def _trigger_alert(self, level: ErrorSeverity, count: int):
        """Trigger an alert for high error rate."""
        alert_message = (
            f"Alert: {count} {level.value} errors in last hour "
            f"(threshold: {self.alert_thresholds[level]})"
        )

        logger.critical(alert_message)

        # Send to Sentry as breadcrumb
        if self.sentry_enabled:
            sentry_sdk.add_breadcrumb(
                category="alert",
                message=alert_message,
                level="fatal",
                data={"count": count, "level": level.value}
            )

    def get_error_summary(self, hours: int = 24) -> Dict[str, Any]:
        """Get error summary for the time period."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)

        with self._lock:
            recent_errors = [
                e for e in self._errors
                if e.timestamp > cutoff
            ]

        # Aggregate by type
        by_type: Dict[str, int] = {}
        by_level: Dict[str, int] = {}
        by_user: Dict[str, int] = {}

        for error in recent_errors:
            by_type[error.exception_type] = by_type.get(error.exception_type, 0) + 1
            by_level[error.level.value] = by_level.get(error.level.value, 0) + 1
            if error.user_id:
                by_user[error.user_id] = by_user.get(error.user_id, 0) + 1

        return {
            "period_hours": hours,
            "total_errors": len(recent_errors),
            "by_type": dict(sorted(by_type.items(), key=lambda x: x[1], reverse=True)[:10]),
            "by_level": dict(by_level),
            "by_user": dict(sorted(by_user.items(), key=lambda x: x[1], reverse=True)[:10])
        }

    def get_metrics_summary(self, hours: int = 1) -> Dict[str, Any]:
        """Get metrics summary for the time period."""
        cutoff = datetime.now(timezone.utc) - timedelta(hours=hours)

        with self._lock:
            recent_metrics = [
                m for m in self._metrics
                if m.timestamp > cutoff
            ]

        if not recent_metrics:
            return {}

        # Aggregate by name
        by_name: Dict[str, List[float]] = {}
        for metric in recent_metrics:
            if metric.name not in by_name:
                by_name[metric.name] = []
            by_name[metric.name].append(metric.value)

        summary = {}
        for name, values in by_name.items():
            summary[name] = {
                "count": len(values),
                "min": min(values),
                "max": max(values),
                "avg": sum(values) / len(values),
                "p95": sorted(values)[int(len(values) * 0.95)] if len(values) > 20 else values[-1],
                "p99": sorted(values)[int(len(values) * 0.99)] if len(values) > 100 else values[-1]
            }

        return summary

    def get_recent_errors(
        self,
        limit: int = 50,
        level: Optional[ErrorSeverity] = None
    ) -> List[ErrorEvent]:
        """Get recent errors."""
        with self._lock:
            errors = self._errors[-limit:]

            if level:
                errors = [e for e in errors if e.level == level]

            return errors

    def flush(self):
        """Flush stored errors and metrics."""
        with self._lock:
            self._errors.clear()
            self._metrics.clear()


def create_error_tracker(**kwargs) -> ErrorTracker:
    """Factory function to create ErrorTracker instance."""
    return ErrorTracker(**kwargs)


# Global error tracker instance
_error_tracker: Optional[ErrorTracker] = None


def get_error_tracker() -> Optional[ErrorTracker]:
    """Get the global error tracker instance."""
    return _error_tracker


def init_error_tracker(sentry_dsn: Optional[str] = None):
    """Initialize the global error tracker."""
    global _error_tracker
    _error_tracker = ErrorTracker(sentry_dsn=sentry_dsn)
    return _error_tracker
