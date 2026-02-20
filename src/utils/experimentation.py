"""A/B testing framework for recommendation experiments."""
from typing import Dict, List, Optional, Any, Callable, Literal
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from enum import Enum
import hashlib
import json
import random
from collections import defaultdict

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ExperimentStatus(Enum):
    """Status of an experiment."""
    DRAFT = "draft"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    ARCHIVED = "archived"


@dataclass
class Variant:
    """Experiment variant configuration."""
    name: str
    weight: float = 0.5  # Traffic allocation (0-1)
    config: Dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass
class Metric:
    """Experiment metric to track."""
    name: str
    type: Literal["count", "rate", "value", "duration"]
    aggregation: Literal["sum", "avg", "p95", "p99"] = "avg"
    description: str = ""


@dataclass
class Experiment:
    """A/B experiment configuration."""
    name: str
    description: str
    variants: List[Variant] = field(default_factory=list)
    metrics: List[Metric] = field(default_factory=list)
    status: ExperimentStatus = ExperimentStatus.DRAFT
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    sample_size: int = 0
    min_sample_size: int = 100
    statistical_significance: float = 0.95
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExposureEvent:
    """User exposure to experiment variant."""
    experiment_name: str
    variant: str
    user_id: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OutcomeEvent:
    """User outcome event for experiment evaluation."""
    experiment_name: str
    variant: str
    user_id: str
    metric_name: str
    value: float
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentResults:
    """Results of an experiment."""
    experiment_name: str
    variant_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    metric_comparisons: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    winner: Optional[str] = None
    confidence: float = 0.0
    lift: Dict[str, float] = field(default_factory=dict)
    is_significant: bool = False
    recommendation: str = ""


class ExperimentationFramework:
    """
    A/B testing framework for recommendation experiments.

    Provides:
    - User variant assignment
    - Exposure and outcome logging
    - Statistical significance testing
    - Experiment configuration management
    - Redis-backed state persistence
    """

    def __init__(
        self,
        redis_url: Optional[str] = None,
        default_traffic_fraction: float = 1.0,
        salt: str = "default_salt"
    ):
        """
        Initialize experimentation framework.

        Args:
            redis_url: Redis connection URL for persistence
            default_traffic_fraction: Default fraction of traffic to include in experiments
            salt: Salt for consistent hashing
        """
        self.redis_url = redis_url or config.redis_url
        self.default_traffic_fraction = default_traffic_fraction
        self.salt = salt

        # Redis client
        self._redis_client = None
        self._connect_redis()

        # In-memory storage
        self._experiments: Dict[str, Experiment] = {}
        self._exposures: Dict[str, List[ExposureEvent]] = defaultdict(list)
        self._outcomes: Dict[str, List[OutcomeEvent]] = defaultdict(list)

        # User assignments cache
        self._user_assignments: Dict[str, Dict[str, str]] = {}

        logger.info("ExperimentationFramework initialized")

    def _connect_redis(self):
        """Connect to Redis for persistence."""
        if not REDIS_AVAILABLE:
            logger.warning("Redis not available, using in-memory storage only")
            return

        try:
            self._redis_client = redis.from_url(
                self.redis_url,
                decode_responses=True,
                socket_timeout=5
            )
            self._redis_client.ping()
            logger.info(f"Connected to Redis at {self.redis_url}")
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}")
            self._redis_client = None

    def create_experiment(
        self,
        name: str,
        description: str,
        variants: List[Dict[str, Any]],
        metrics: List[Dict[str, Any]],
        **kwargs
    ) -> Experiment:
        """
        Create a new experiment.

        Args:
            name: Experiment name
            description: Experiment description
            variants: List of variant configurations
            metrics: List of metrics to track
            **kwargs: Additional experiment parameters

        Returns:
            Created Experiment
        """
        # Validate variants
        variant_objects = []
        total_weight = 0
        for v in variants:
            weight = v.get("weight", 1.0 / len(variants))
            variant_objects.append(Variant(
                name=v["name"],
                weight=weight,
                config=v.get("config", {}),
                description=v.get("description", "")
            ))
            total_weight += weight

        # Normalize weights
        for v in variant_objects:
            v.weight = v.weight / total_weight if total_weight > 0 else 1.0 / len(variant_objects)

        # Create metric objects
        metric_objects = [
            Metric(
                name=m["name"],
                type=m.get("type", "count"),
                aggregation=m.get("aggregation", "sum"),
                description=m.get("description", "")
            )
            for m in metrics
        ]

        experiment = Experiment(
            name=name,
            description=description,
            variants=variant_objects,
            metrics=metric_objects,
            tags=kwargs.get("tags", []),
            min_sample_size=kwargs.get("min_sample_size", 100),
            statistical_significance=kwargs.get("statistical_significance", 0.95),
            metadata=kwargs.get("metadata", {})
        )

        self._experiments[name] = experiment

        # Persist to Redis
        if self._redis_client:
            self._save_experiment(experiment)

        logger.info(f"Created experiment: {name}")
        return experiment

    def _save_experiment(self, experiment: Experiment):
        """Save experiment to Redis."""
        if not self._redis_client:
            return

        key = f"experiment:{experiment.name}"
        data = {
            "name": experiment.name,
            "description": experiment.description,
            "status": experiment.status.value,
            "variants": [
                {
                    "name": v.name,
                    "weight": v.weight,
                    "config": v.config,
                    "description": v.description
                }
                for v in experiment.variants
            ],
            "metrics": [
                {
                    "name": m.name,
                    "type": m.type,
                    "aggregation": m.aggregation,
                    "description": m.description
                }
                for m in experiment.metrics
            ],
            "created_at": experiment.created_at.isoformat(),
            "started_at": experiment.started_at.isoformat() if experiment.started_at else None,
            "ended_at": experiment.ended_at.isoformat() if experiment.ended_at else None,
            "min_sample_size": experiment.min_sample_size,
            "statistical_significance": experiment.statistical_significance,
            "tags": experiment.tags,
            "metadata": experiment.metadata
        }
        self._redis_client.set(key, json.dumps(data))

    def _load_experiment(self, name: str) -> Optional[Experiment]:
        """Load experiment from Redis."""
        if not self._redis_client:
            return None

        key = f"experiment:{name}"
        data = self._redis_client.get(key)
        if not data:
            return None

        try:
            parsed = json.loads(data)
            variants = [
                Variant(
                    name=v["name"],
                    weight=v["weight"],
                    config=v.get("config", {}),
                    description=v.get("description", "")
                )
                for v in parsed["variants"]
            ]
            metrics = [
                Metric(
                    name=m["name"],
                    type=m["type"],
                    aggregation=m["aggregation"],
                    description=m.get("description", "")
                )
                for m in parsed["metrics"]
            ]

            return Experiment(
                name=parsed["name"],
                description=parsed["description"],
                variants=variants,
                metrics=metrics,
                status=ExperimentStatus(parsed["status"]),
                created_at=datetime.fromisoformat(parsed["created_at"]),
                started_at=datetime.fromisoformat(parsed["started_at"]) if parsed.get("started_at") else None,
                ended_at=datetime.fromisoformat(parsed["ended_at"]) if parsed.get("ended_at") else None,
                min_sample_size=parsed.get("min_sample_size", 100),
                statistical_significance=parsed.get("statistical_significance", 0.95),
                tags=parsed.get("tags", []),
                metadata=parsed.get("metadata", {})
            )
        except Exception as e:
            logger.error(f"Failed to load experiment {name}: {e}")
            return None

    def start_experiment(self, name: str):
        """Start an experiment."""
        experiment = self._get_experiment(name)
        if not experiment:
            raise ValueError(f"Experiment not found: {name}")

        experiment.status = ExperimentStatus.RUNNING
        experiment.started_at = datetime.now(timezone.utc)

        if self._redis_client:
            self._save_experiment(experiment)

        logger.info(f"Started experiment: {name}")

    def stop_experiment(self, name: str):
        """Stop an experiment."""
        experiment = self._get_experiment(name)
        if not experiment:
            raise ValueError(f"Experiment not found: {name}")

        experiment.status = ExperimentStatus.COMPLETED
        experiment.ended_at = datetime.now(timezone.utc)

        if self._redis_client:
            self._save_experiment(experiment)

        logger.info(f"Stopped experiment: {name}")

    def assign_variant(
        self,
        experiment_name: str,
        user_id: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Assign a user to an experiment variant.

        Args:
            experiment_name: Name of the experiment
            user_id: User identifier
            context: Optional context for assignment

        Returns:
            Assigned variant name or None if user not included
        """
        experiment = self._get_experiment(experiment_name)
        if not experiment or experiment.status != ExperimentStatus.RUNNING:
            return None

        # Check if user already assigned
        if experiment_name in self._user_assignments.get(user_id, {}):
            variant = self._user_assignments[user_id][experiment_name]
            logger.debug(f"User {user_id} already assigned to variant {variant}")
            return variant

        # Determine if user should be included
        if not self._should_include_user(user_id, experiment_name):
            return None

        # Assign variant using consistent hashing
        variant = self._hash_to_variant(user_id, experiment_name, experiment.variants)

        # Cache assignment
        if user_id not in self._user_assignments:
            self._user_assignments[user_id] = {}
        self._user_assignments[user_id][experiment_name] = variant

        # Log exposure
        self._log_exposure(experiment_name, variant, user_id, context)

        return variant

    def _should_include_user(self, user_id: str, experiment_name: str) -> bool:
        """Determine if user should be included in experiment."""
        # Use hash for consistent inclusion
        hash_input = f"{self.salt}:{experiment_name}:include:{user_id}"
        hash_value = int(hashlib.sha256(hash_input.encode()).hexdigest(), 16)
        return (hash_value % 100) < (self.default_traffic_fraction * 100)

    def _hash_to_variant(
        self,
        user_id: str,
        experiment_name: str,
        variants: List[Variant]
    ) -> str:
        """Hash user to variant based on variant weights."""
        hash_input = f"{self.salt}:{experiment_name}:variant:{user_id}"
        hash_value = int(hashlib.sha256(hash_input.encode()).hexdigest(), 16)
        bucket = (hash_value % 100) / 100.0

        # Find variant based on cumulative weights
        cumulative = 0.0
        for variant in variants:
            cumulative += variant.weight
            if bucket < cumulative:
                return variant.name

        return variants[-1].name if variants else "control"

    def _log_exposure(
        self,
        experiment_name: str,
        variant: str,
        user_id: str,
        context: Optional[Dict[str, Any]] = None
    ):
        """Log exposure event."""
        event = ExposureEvent(
            experiment_name=experiment_name,
            variant=variant,
            user_id=user_id,
            context=context or {}
        )

        self._exposures[experiment_name].append(event)

        # Persist to Redis
        if self._redis_client:
            key = f"exposures:{experiment_name}"
            data = {
                "variant": variant,
                "user_id": user_id,
                "timestamp": event.timestamp.isoformat(),
                "context": context
            }
            self._redis_client.lpush(key, json.dumps(data))
            # Trim to prevent unbounded growth
            self._redis_client.ltrim(key, 0, 10000)

    def log_outcome(
        self,
        experiment_name: str,
        variant: str,
        user_id: str,
        metric_name: str,
        value: float,
        context: Optional[Dict[str, Any]] = None
    ):
        """Log outcome event."""
        event = OutcomeEvent(
            experiment_name=experiment_name,
            variant=variant,
            user_id=user_id,
            metric_name=metric_name,
            value=value,
            context=context or {}
        )

        self._outcomes[experiment_name].append(event)

        # Persist to Redis
        if self._redis_client:
            key = f"outcomes:{experiment_name}:{metric_name}"
            data = {
                "variant": variant,
                "user_id": user_id,
                "value": value,
                "timestamp": event.timestamp.isoformat(),
                "context": context
            }
            self._redis_client.lpush(key, json.dumps(data))
            self._redis_client.ltrim(key, 0, 10000)

    def get_variant_config(
        self,
        experiment_name: str,
        variant: str
    ) -> Dict[str, Any]:
        """Get configuration for a variant."""
        experiment = self._get_experiment(experiment_name)
        if not experiment:
            return {}

        for v in experiment.variants:
            if v.name == variant:
                return v.config

        return {}

    def analyze_experiment(
        self,
        experiment_name: str
    ) -> ExperimentResults:
        """
        Analyze experiment results.

        Args:
            experiment_name: Name of experiment to analyze

        Returns:
            Experiment results with statistics
        """
        experiment = self._get_experiment(experiment_name)
        if not experiment:
            raise ValueError(f"Experiment not found: {experiment_name}")

        # Get outcomes for this experiment
        outcomes = self._outcomes.get(experiment_name, [])

        # Calculate statistics per variant
        variant_stats = {}
        for variant in experiment.variants:
            variant_outcomes = [o for o in outcomes if o.variant == variant.name]
            stats = self._calculate_variant_stats(variant_outcomes, experiment.metrics)
            variant_stats[variant.name] = stats

        # Compare variants
        comparisons = {}
        for metric in experiment.metrics:
            if len(experiment.variants) >= 2:
                control = experiment.variants[0]
                treatment = experiment.variants[1] if len(experiment.variants) > 1 else None

                if treatment:
                    control_val = variant_stats[control.name].get(metric.name, 0)
                    treatment_val = variant_stats[treatment.name].get(metric.name, 0)

                    # Calculate lift
                    if control_val > 0:
                        lift = (treatment_val - control_val) / control_val
                    else:
                        lift = 0.0

                    comparisons[metric.name] = {
                        "control": control_val,
                        "treatment": treatment_val,
                        "lift": lift,
                        "is_significant": self._is_statistically_significant(
                            control_val, treatment_val,
                            len([o for o in outcomes if o.variant == control.name]),
                            len([o for o in outcomes if o.variant == treatment.name]),
                            experiment.statistical_significance
                        )
                    }

        # Determine winner
        winner = None
        max_score = -float('inf')
        for variant_name, stats in variant_stats.items():
            # Simple scoring: sum of normalized metrics
            score = sum(stats.values())
            if score > max_score:
                max_score = score
                winner = variant_name

        return ExperimentResults(
            experiment_name=experiment_name,
            variant_stats=variant_stats,
            metric_comparisons=comparisons,
            winner=winner,
            is_significant=any(c.get("is_significant", False) for c in comparisons.values()),
            recommendation=self._generate_recommendation(comparisons)
        )

    def _calculate_variant_stats(
        self,
        outcomes: List[OutcomeEvent],
        metrics: List[Metric]
    ) -> Dict[str, float]:
        """Calculate statistics for a variant."""
        stats = {}

        for metric in metrics:
            metric_outcomes = [o.value for o in outcomes if o.metric_name == metric.name]

            if not metric_outcomes:
                stats[metric.name] = 0.0
                continue

            if metric.aggregation == "sum":
                stats[metric.name] = sum(metric_outcomes)
            elif metric.aggregation == "avg":
                stats[metric.name] = sum(metric_outcomes) / len(metric_outcomes)
            elif metric.aggregation == "p95":
                sorted_vals = sorted(metric_outcomes)
                idx = int(len(sorted_vals) * 0.95)
                stats[metric.name] = sorted_vals[min(idx, len(sorted_vals) - 1)]
            elif metric.aggregation == "p99":
                sorted_vals = sorted(metric_outcomes)
                idx = int(len(sorted_vals) * 0.99)
                stats[metric.name] = sorted_vals[min(idx, len(sorted_vals) - 1)]

        return stats

    def _is_statistically_significant(
        self,
        control_val: float,
        treatment_val: float,
        control_n: int,
        treatment_n: int,
        significance: float
    ) -> bool:
        """
        Check if difference is statistically significant using z-test.

        Simplified version - use proper statistics library in production.
        """
        if control_n < 30 or treatment_n < 30:
            return False

        # Simplified z-test
        diff = abs(treatment_val - control_val)
        # This is a placeholder - proper implementation requires proper statistical testing
        return diff > 0.05  # Simplified threshold

    def _generate_recommendation(self, comparisons: Dict[str, Any]) -> str:
        """Generate recommendation based on comparisons."""
        if not comparisons:
            return "Insufficient data for recommendation"

        positive_lift = [m for m, c in comparisons.items() if c.get("lift", 0) > 0]
        significant = [m for m, c in comparisons.items() if c.get("is_significant", False)]

        if not positive_lift:
            return "Control variant performed better across all metrics"
        elif significant:
            return f"Treatment variant shows statistically significant improvement in: {', '.join(significant)}"
        else:
            return f"Treatment variant shows positive lift in: {', '.join(positive_lift)}, but not statistically significant yet"

    def _get_experiment(self, name: str) -> Optional[Experiment]:
        """Get experiment from cache or Redis."""
        if name in self._experiments:
            return self._experiments[name]

        # Try loading from Redis
        experiment = self._load_experiment(name)
        if experiment:
            self._experiments[name] = experiment
            return experiment

        return None

    def list_experiments(self, status: Optional[ExperimentStatus] = None) -> List[Experiment]:
        """List all experiments, optionally filtered by status."""
        experiments = list(self._experiments.values())

        if status:
            experiments = [e for e in experiments if e.status == status]

        return experiments

    def delete_experiment(self, name: str) -> bool:
        """Delete an experiment."""
        if name in self._experiments:
            del self._experiments[name]

        if self._redis_client:
            self._redis_client.delete(f"experiment:{name}")
            self._redis_client.delete(f"exposures:{name}")
            # Delete outcome keys
            for key in self._redis_client.scan_iter(f"outcomes:{name}:*"):
                self._redis_client.delete(key)

        logger.info(f"Deleted experiment: {name}")
        return True


def create_experimentation_framework(**kwargs) -> ExperimentationFramework:
    """Factory function to create ExperimentationFramework instance."""
    return ExperimentationFramework(**kwargs)
