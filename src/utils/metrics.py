"""Metrics and monitoring for recommendation system performance."""
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from collections import defaultdict, deque
from datetime import datetime, timezone
from enum import Enum
import time
import threading

try:
    from prometheus_client import Counter, Histogram, Gauge, start_http_server
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class MetricType(Enum):
    """Types of metrics."""
    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


@dataclass
class MetricValue:
    """Single metric value with timestamp."""
    value: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    labels: Dict[str, str] = field(default_factory=dict)


@dataclass
class RecommendationMetrics:
    """Metrics for recommendation performance."""
    total_recommendations: int = 0
    unique_users: int = 0
    avg_candidates_considered: float = 0.0
    avg_recommendation_score: float = 0.0
    genre_coverage: Dict[str, int] = field(default_factory=dict)
    mood_coverage: Dict[str, int] = field(default_factory=dict)
    cold_start_rate: float = 0.0
    diversity_score: float = 0.0
    novelty_score: float = 0.0
    serendipity_score: float = 0.0


@dataclass
class EngagementMetrics:
    """Metrics for user engagement."""
    total_impressions: int = 0
    total_clicks: int = 0
    total_watches: int = 0
    total_completions: int = 0
    avg_watch_time: float = 0.0
    click_through_rate: float = 0.0
    watch_rate: float = 0.0
    completion_rate: float = 0.0
    bounce_rate: float = 0.0


@dataclass
class SystemMetrics:
    """System performance metrics."""
    avg_response_time: float = 0.0
    p95_response_time: float = 0.0
    p99_response_time: float = 0.0
    error_rate: float = 0.0
    cache_hit_rate: float = 0.0
    active_users: int = 0
    requests_per_second: float = 0.0


class MetricsCollector:
    """
    Collect and aggregate metrics for the recommendation system.

    Provides:
    - Recommendation coverage metrics
    - Diversity and novelty tracking
    - Cold-start rate monitoring
    - Engagement prediction accuracy
    - System performance metrics
    """

    def __init__(
        self,
        window_size: int = 1000,
        enable_prometheus: bool = False,
        prometheus_port: int = 9090
    ):
        """
        Initialize metrics collector.

        Args:
            window_size: Size of sliding window for metrics
            enable_prometheus: Enable Prometheus metrics export
            prometheus_port: Port for Prometheus metrics server
        """
        self.window_size = window_size
        self.enable_prometheus = enable_prometheus and PROMETHEUS_AVAILABLE

        # Metric storage
        self._counters: Dict[str, float] = defaultdict(float)
        self._gauges: Dict[str, float] = defaultdict(float)
        self._histograms: Dict[str, deque] = defaultdict(lambda: deque(maxlen=window_size))
        self._labelled_metrics: Dict[str, Dict[tuple, float]] = defaultdict(lambda: defaultdict(float))

        # Timing data
        self._response_times = deque(maxlen=window_size)
        self._request_timestamps = deque(maxlen=window_size)

        # Recommendation metrics
        self._rec_metrics = RecommendationMetrics()
        self._engagement_metrics = EngagementMetrics()
        self._system_metrics = SystemMetrics()

        # Thread lock
        self._lock = threading.Lock()

        # Prometheus metrics
        self._prometheus_metrics = {}

        if self.enable_prometheus:
            self._setup_prometheus()
            try:
                start_http_server(prometheus_port)
                logger.info(f"Prometheus metrics server started on port {prometheus_port}")
            except Exception as e:
                logger.warning(f"Failed to start Prometheus server: {e}")

        logger.info("MetricsCollector initialized")

    def _setup_prometheus(self):
        """Setup Prometheus metrics."""
        if not PROMETHEUS_AVAILABLE:
            return

        self._prometheus_metrics = {
            # Counters
            "recommendations_total": Counter("recommendations_total", "Total recommendations generated"),
            "impressions_total": Counter("impressions_total", "Total impressions served"),
            "clicks_total": Counter("clicks_total", "Total clicks"),
            "errors_total": Counter("errors_total", "Total errors"),

            # Histograms
            "response_time_seconds": Histogram("response_time_seconds", "Response time in seconds"),
            "candidates_considered": Histogram("candidates_considered", "Number of candidates considered"),
            "watch_time_seconds": Histogram("watch_time_seconds", "User watch time in seconds"),

            # Gauges
            "active_users": Gauge("active_users", "Currently active users"),
            "cache_hit_rate": Gauge("cache_hit_rate", "Cache hit rate"),
            "diversity_score": Gauge("diversity_score", "Recommendation diversity score"),
            "cold_start_rate": Gauge("cold_start_rate", "Rate of cold-start users")
        }

    def increment(
        self,
        name: str,
        value: float = 1.0,
        labels: Optional[Dict[str, str]] = None
    ):
        """
        Increment a counter metric.

        Args:
            name: Metric name
            value: Value to increment by
            labels: Optional labels for the metric
        """
        with self._lock:
            if labels:
                label_key = tuple(sorted(labels.items()))
                self._labelled_metrics[name][label_key] += value
            else:
                self._counters[name] += value

            # Update Prometheus
            prometheus_name = f"{name}_total"
            if prometheus_name in self._prometheus_metrics:
                self._prometheus_metrics[prometheus_name].inc(value)

    def set_gauge(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None
    ):
        """
        Set a gauge metric.

        Args:
            name: Metric name
            value: Value to set
            labels: Optional labels for the metric
        """
        with self._lock:
            if labels:
                label_key = tuple(sorted(labels.items()))
                self._labelled_metrics[name][label_key] = value
            else:
                self._gauges[name] = value

            # Update Prometheus
            if name in self._prometheus_metrics:
                self._prometheus_metrics[name].set(value)

    def observe_histogram(
        self,
        name: str,
        value: float,
        labels: Optional[Dict[str, str]] = None
    ):
        """
        Observe a value for a histogram metric.

        Args:
            name: Metric name
            value: Value to observe
            labels: Optional labels for the metric
        """
        with self._lock:
            if labels:
                label_key = tuple(sorted(labels.items()))
                if label_key not in self._labelled_metrics[name]:
                    self._labelled_metrics[name][label_key] = 0.0
                self._labelled_metrics[name][label_key] = value
            else:
                self._histograms[name].append(value)

            # Update Prometheus
            if name in self._prometheus_metrics:
                self._prometheus_metrics[name].observe(value)

    def time_it(self, name: str = "operation"):
        """Context manager for timing operations."""
        class Timer:
            def __init__(self, collector, metric_name):
                self.collector = collector
                self.metric_name = metric_name

            def __enter__(self):
                self.start = time.time()
                return self

            def __exit__(self, *args):
                duration = time.time() - self.start
                self.collector.observe_histogram(f"{self.metric_name}_duration", duration)
                self.collector.observe_histogram("response_time_seconds", duration)

        return Timer(self, name)

    def track_recommendation(
        self,
        user_id: str,
        num_candidates: int,
        num_recommendations: int,
        genres: List[str],
        moods: List[str],
        avg_score: float
    ):
        """
        Track recommendation generation metrics.

        Args:
            user_id: User identifier
            num_candidates: Number of candidates considered
            num_recommendations: Number of recommendations returned
            genres: Recommended genres
            moods: Recommended moods
            avg_score: Average recommendation score
        """
        with self._lock:
            self._rec_metrics.total_recommendations += 1
            self._rec_metrics.avg_candidates_considered = (
                self._rec_metrics.avg_candidates_considered * 0.9 + num_candidates * 0.1
            )
            self._rec_metrics.avg_recommendation_score = (
                self._rec_metrics.avg_recommendation_score * 0.9 + avg_score * 0.1
            )

            # Track genre coverage
            for genre in genres:
                self._rec_metrics.genre_coverage[genre] = (
                    self._rec_metrics.genre_coverage.get(genre, 0) + 1
                )

            # Track mood coverage
            for mood in moods:
                self._rec_metrics.mood_coverage[mood] = (
                    self._rec_metrics.mood_coverage.get(mood, 0) + 1
                )

        # Update counters
        self.increment("recommendations_generated", num_recommendations)
        self.observe_histogram("candidates_considered", num_candidates)

    def track_engagement(
        self,
        user_id: str,
        video_id: str,
        clicked: bool = False,
        watched: bool = False,
        completed: bool = False,
        watch_time: float = 0.0
    ):
        """
        Track user engagement metrics.

        Args:
            user_id: User identifier
            video_id: Video identifier
            clicked: Whether user clicked on recommendation
            watched: Whether user started watching
            completed: Whether user completed watching
            watch_time: Time spent watching in seconds
        """
        with self._lock:
            self._engagement_metrics.total_impressions += 1

            if clicked:
                self._engagement_metrics.total_clicks += 1

            if watched:
                self._engagement_metrics.total_watches += 1

            if completed:
                self._engagement_metrics.total_completions += 1

            if watch_time > 0:
                total = self._engagement_metrics.total_watches or 1
                self._engagement_metrics.avg_watch_time = (
                    self._engagement_metrics.avg_watch_time * 0.9 + watch_time * 0.1
                )

            # Calculate rates
            if self._engagement_metrics.total_impressions > 0:
                self._engagement_metrics.click_through_rate = (
                    self._engagement_metrics.total_clicks / self._engagement_metrics.total_impressions
                )
                self._engagement_metrics.watch_rate = (
                    self._engagement_metrics.total_watches / self._engagement_metrics.total_impressions
                )
                self._engagement_metrics.completion_rate = (
                    self._engagement_metrics.total_completions / self._engagement_metrics.total_watches
                    if self._engagement_metrics.total_watches > 0 else 0
                )

        # Update counters
        if clicked:
            self.increment("clicks")
        if watched:
            self.increment("watches")
        if completed:
            self.increment("completions")
        if watch_time > 0:
            self.observe_histogram("watch_time_seconds", watch_time)

    def track_cold_start(self, user_id: str, is_cold_start: bool):
        """
        Track cold-start user metrics.

        Args:
            user_id: User identifier
            is_cold_start: Whether this is a cold-start user
        """
        # Track cold-start rate using a simple approximation
        # In production, this would use proper tracking
        if is_cold_start:
            self.increment("cold_start_users")

        # Update cold-start rate (exponential moving average)
        current_rate = self._rec_metrics.cold_start_rate
        new_rate = 1.0 if is_cold_start else 0.0
        self._rec_metrics.cold_start_rate = current_rate * 0.95 + new_rate * 0.05
        self.set_gauge("cold_start_rate", self._rec_metrics.cold_start_rate)

    def track_diversity(
        self,
        recommendations: List[Dict[str, Any]],
        user_id: str
    ):
        """
        Track recommendation diversity metrics.

        Args:
            recommendations: List of recommendations
            user_id: User identifier
        """
        if not recommendations:
            return

        # Calculate intra-list diversity (average pairwise distance)
        diversity_scores = []

        for i, rec1 in enumerate(recommendations):
            for rec2 in recommendations[i+1:]:
                # Simple diversity based on genre/mood difference
                genres1 = set(rec1.get("genres", {}).keys())
                genres2 = set(rec2.get("genres", {}).keys())
                moods1 = set(rec1.get("moods", {}).keys())
                moods2 = set(rec2.get("moods", {}).keys())

                # Jaccard distance
                genre_dist = 1 - len(genres1 & genres2) / len(genres1 | genres2) if (genres1 | genres2) else 0
                mood_dist = 1 - len(moods1 & moods2) / len(moods1 | moods2) if (moods1 | moods2) else 0

                diversity_scores.append((genre_dist + mood_dist) / 2)

        if diversity_scores:
            avg_diversity = sum(diversity_scores) / len(diversity_scores)
            self._rec_metrics.diversity_score = (
                self._rec_metrics.diversity_score * 0.9 + avg_diversity * 0.1
            )
            self.set_gauge("diversity_score", self._rec_metrics.diversity_score)

    def calculate_coverage(self) -> Dict[str, float]:
        """
        Calculate catalog coverage metrics.

        Returns:
            Dictionary with coverage metrics
        """
        with self._lock:
            total_recs = self._rec_metrics.total_recommendations

            if total_recs == 0:
                return {"genre_coverage": 0.0, "mood_coverage": 0.0}

            # Genre coverage: proportion of genres recommended
            genre_coverage = len(self._rec_metrics.genre_coverage)
            # Assume ~20 genres in system
            genre_coverage_ratio = genre_coverage / 20

            # Mood coverage: proportion of moods recommended
            mood_coverage = len(self._rec_metrics.mood_coverage)
            # Assume ~12 moods in system
            mood_coverage_ratio = mood_coverage / 12

            return {
                "genre_coverage": min(1.0, genre_coverage_ratio),
                "mood_coverage": min(1.0, mood_coverage_ratio),
                "unique_genres": genre_coverage,
                "unique_moods": mood_coverage
            }

    def get_percentiles(self, data: List[float]) -> Dict[str, float]:
        """Calculate percentile statistics."""
        if not data:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}

        sorted_data = sorted(data)
        n = len(sorted_data)

        return {
            "p50": sorted_data[int(n * 0.5)] if n > 0 else 0.0,
            "p95": sorted_data[int(n * 0.95)] if n > 0 else 0.0,
            "p99": sorted_data[int(n * 0.99)] if n > 0 else 0.0
        }

    def get_all_metrics(self) -> Dict[str, Any]:
        """
        Get all collected metrics.

        Returns:
            Dictionary containing all metrics
        """
        with self._lock:
            # Calculate percentiles for response times
            response_times_list = list(self._response_times) if self._response_times else []
            percentiles = self.get_percentiles(response_times_list)

            # Calculate requests per second
            now = time.time()
            recent_requests = [t for t in self._request_timestamps if now - t < 60]
            rps = len(recent_requests) / 60

            return {
                "recommendation_metrics": {
                    "total_recommendations": self._rec_metrics.total_recommendations,
                    "avg_candidates_considered": self._rec_metrics.avg_candidates_considered,
                    "avg_recommendation_score": self._rec_metrics.avg_recommendation_score,
                    "genre_coverage": self._rec_metrics.genre_coverage,
                    "mood_coverage": self._rec_metrics.mood_coverage,
                    "cold_start_rate": self._rec_metrics.cold_start_rate,
                    "diversity_score": self._rec_metrics.diversity_score,
                    "coverage_metrics": self.calculate_coverage()
                },
                "engagement_metrics": {
                    "total_impressions": self._engagement_metrics.total_impressions,
                    "total_clicks": self._engagement_metrics.total_clicks,
                    "total_watches": self._engagement_metrics.total_watches,
                    "total_completions": self._engagement_metrics.total_completions,
                    "click_through_rate": self._engagement_metrics.click_through_rate,
                    "watch_rate": self._engagement_metrics.watch_rate,
                    "completion_rate": self._engagement_metrics.completion_rate,
                    "avg_watch_time": self._engagement_metrics.avg_watch_time
                },
                "system_metrics": {
                    "avg_response_time": percentiles.get("p50", 0.0),
                    "p95_response_time": percentiles.get("p95", 0.0),
                    "p99_response_time": percentiles.get("p99", 0.0),
                    "requests_per_second": rps,
                    "error_rate": self._counters.get("errors", 0) / max(1, self._counters.get("total_requests", 1))
                },
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "timestamp": datetime.now(timezone.utc).isoformat()
            }

    def reset_metrics(self):
        """Reset all metrics."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()
            self._labelled_metrics.clear()
            self._response_times.clear()
            self._request_timestamps.clear()
            self._rec_metrics = RecommendationMetrics()
            self._engagement_metrics = EngagementMetrics()
            self._system_metrics = SystemMetrics()

        logger.info("Metrics reset")


def create_metrics_collector(**kwargs) -> MetricsCollector:
    """Factory function to create MetricsCollector instance."""
    return MetricsCollector(**kwargs)


# Decorator for tracking function calls
def track_metric(
    collector: MetricsCollector,
    metric_name: str,
    metric_type: MetricType = MetricType.HISTOGRAM
):
    """
    Decorator to track function metrics.

    Args:
        collector: MetricsCollector instance
        metric_name: Name for the metric
        metric_type: Type of metric to track
    """
    def decorator(func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            start = time.time()

            try:
                result = func(*args, **kwargs)
                collector.increment(f"{metric_name}_success")
                return result
            except Exception as e:
                collector.increment(f"{metric_name}_error")
                collector.increment("errors_total")
                raise
            finally:
                duration = time.time() - start
                collector.observe_histogram(f"{metric_name}_duration", duration)

        return wrapper
    return decorator
