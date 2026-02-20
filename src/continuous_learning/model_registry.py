"""Model registry for managing model versions and deployments.

This module provides a centralized registry for tracking trained models,
managing version history, and handling model promotion.
"""
from typing import Dict, Optional, List, Any
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass, field
from enum import Enum
import json
import os
import shutil
import hashlib

from ...utils.logger import get_logger
from ...utils.config import config

logger = get_logger(__name__)


class ModelStatus(Enum):
    """Model deployment status."""
    TRAINING = "training"
    TRAINED = "trained"
    VALIDATING = "validating"
    VALIDATED = "validated"
    STAGED = "staged"
    DEPLOYED = "deployed"
    ARCHIVED = "archived"
    FAILED = "failed"


class ModelType(Enum):
    """Model type identifiers."""
    SASREC = "sasrec"
    LIGHTGCN = "lightgcn"
    NCF = "ncf"
    ITEM_CF = "item_cf"
    USER_CF = "user_cf"


@dataclass
class ModelMetadata:
    """Metadata for a trained model."""
    model_id: str
    model_type: ModelType
    version: int
    created_at: datetime
    trained_at: Optional[datetime] = None
    status: ModelStatus = ModelStatus.TRAINING
    metrics: Dict[str, float] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)
    data_hash: Optional[str] = None
    parent_model_id: Optional[str] = None
    training_samples: int = 0
    file_size_bytes: int = 0
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_id": self.model_id,
            "model_type": self.model_type.value,
            "version": self.version,
            "created_at": self.created_at.isoformat(),
            "trained_at": self.trained_at.isoformat() if self.trained_at else None,
            "status": self.status.value,
            "metrics": self.metrics,
            "config": self.config,
            "data_hash": self.data_hash,
            "parent_model_id": self.parent_model_id,
            "training_samples": self.training_samples,
            "file_size_bytes": self.file_size_bytes,
            "notes": self.notes
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelMetadata":
        """Create from dictionary."""
        return cls(
            model_id=data["model_id"],
            model_type=ModelType(data["model_type"]),
            version=data["version"],
            created_at=datetime.fromisoformat(data["created_at"]),
            trained_at=datetime.fromisoformat(data["trained_at"]) if data.get("trained_at") else None,
            status=ModelStatus(data.get("status", "trained")),
            metrics=data.get("metrics", {}),
            config=data.get("config", {}),
            data_hash=data.get("data_hash"),
            parent_model_id=data.get("parent_model_id"),
            training_samples=data.get("training_samples", 0),
            file_size_bytes=data.get("file_size_bytes", 0),
            notes=data.get("notes", "")
        )


class ModelRegistry:
    """
    Registry for managing model versions and deployments.

    Features:
    - Version tracking
    - Model promotion (staging -> production)
    - Rollback capability
    - A/B testing support
    - Metric tracking
    """

    def __init__(
        self,
        registry_path: Optional[str] = None,
        models_dir: Optional[str] = None
    ):
        """
        Initialize model registry.

        Args:
            registry_path: Path to registry database file
            models_dir: Directory for storing model files
        """
        self.registry_path = registry_path or os.path.join(
            config.models_dir, "registry.json"
        )
        self.models_dir = models_dir or config.models_dir

        # Create directory if needed
        os.makedirs(self.models_dir, exist_ok=True)

        # Load registry
        self._models: Dict[str, ModelMetadata] = {}
        self._deployed: Dict[ModelType, str] = {}  # model_type -> model_id
        self._staged: Dict[ModelType, str] = {}  # model_type -> model_id

        self._load_registry()

        logger.info(f"ModelRegistry initialized with {len(self._models)} models")

    def _load_registry(self):
        """Load registry from disk."""
        if os.path.exists(self.registry_path):
            try:
                with open(self.registry_path, 'r') as f:
                    data = json.load(f)

                for model_id, model_data in data.get("models", {}).items():
                    self._models[model_id] = ModelMetadata.from_dict(model_data)

                for model_type_str, model_id in data.get("deployed", {}).items():
                    self._deployed[ModelType(model_type_str)] = model_id

                for model_type_str, model_id in data.get("staged", {}).items():
                    self._staged[ModelType(model_type_str)] = model_id

                logger.info(f"Loaded registry with {len(self._models)} models")
            except Exception as e:
                logger.warning(f"Failed to load registry: {e}")

    def _save_registry(self):
        """Save registry to disk."""
        try:
            data = {
                "models": {
                    model_id: metadata.to_dict()
                    for model_id, metadata in self._models.items()
                },
                "deployed": {
                    model_type.value: model_id
                    for model_type, model_id in self._deployed.items()
                },
                "staged": {
                    model_type.value: model_id
                    for model_type, model_id in self._staged.items()
                },
                "updated_at": datetime.now(timezone.utc).isoformat()
            }

            # Atomic write
            temp_path = self.registry_path + ".tmp"
            with open(temp_path, 'w') as f:
                json.dump(data, f, indent=2)

            os.rename(temp_path, self.registry_path)

        except Exception as e:
            logger.error(f"Failed to save registry: {e}")

    def register_model(
        self,
        model_type: ModelType,
        version: int,
        metrics: Dict[str, float],
        config: Dict[str, Any],
        model_path: str,
        notes: str = ""
    ) -> str:
        """
        Register a new trained model.

        Args:
            model_type: Type of model
            version: Model version number
            metrics: Training/validation metrics
            config: Model configuration
            model_path: Path to model file
            notes: Additional notes

        Returns:
            Model ID
        """
        # Generate model ID
        model_id = f"{model_type.value}_v{version}_{int(datetime.now().timestamp())}"

        # Get file size
        file_size = os.path.getsize(model_path) if os.path.exists(model_path) else 0

        # Create metadata
        metadata = ModelMetadata(
            model_id=model_id,
            model_type=model_type,
            version=version,
            created_at=datetime.now(timezone.utc),
            trained_at=datetime.now(timezone.utc),
            status=ModelStatus.TRAINED,
            metrics=metrics,
            config=config,
            training_samples=config.get("training_samples", 0),
            file_size_bytes=file_size,
            notes=notes
        )

        # Copy model to registry
        dest_path = os.path.join(self.models_dir, f"{model_id}.pt")
        if os.path.exists(model_path) and model_path != dest_path:
            shutil.copy2(model_path, dest_path)
            logger.info(f"Copied model to {dest_path}")

        # Register
        self._models[model_id] = metadata
        self._save_registry()

        logger.info(f"Registered model {model_id} (version {version})")
        return model_id

    def get_model(self, model_id: str) -> Optional[ModelMetadata]:
        """Get model metadata by ID."""
        return self._models.get(model_id)

    def get_models_by_type(
        self,
        model_type: ModelType,
        status: Optional[ModelStatus] = None
    ) -> List[ModelMetadata]:
        """Get all models of a type, optionally filtered by status."""
        models = [
            m for m in self._models.values()
            if m.model_type == model_type and (status is None or m.status == status)
        ]
        return sorted(models, key=lambda x: x.version, reverse=True)

    def get_latest_model(
        self,
        model_type: ModelType,
        status: Optional[ModelStatus] = None
    ) -> Optional[ModelMetadata]:
        """Get the latest model of a type."""
        models = self.get_models_by_type(model_type, status)
        return models[0] if models else None

    def stage_model(self, model_id: str) -> bool:
        """
        Stage a model for deployment.

        Args:
            model_id: Model ID to stage

        Returns:
            True if successful
        """
        metadata = self._models.get(model_id)
        if not metadata:
            logger.warning(f"Model {model_id} not found")
            return False

        # Update status
        metadata.status = ModelStatus.STAGED
        self._staged[metadata.model_type] = model_id
        self._save_registry()

        logger.info(f"Staged model {model_id}")
        return True

    def deploy_model(self, model_id: str) -> bool:
        """
        Deploy a model to production.

        Args:
            model_id: Model ID to deploy

        Returns:
            True if successful
        """
        metadata = self._models.get(model_id)
        if not metadata:
            logger.warning(f"Model {model_id} not found")
            return False

        # Archive currently deployed model
        current_deployed = self._deployed.get(metadata.model_type)
        if current_deployed and current_deployed in self._models:
            self._models[current_deployed].status = ModelStatus.ARCHIVED

        # Deploy new model
        metadata.status = ModelStatus.DEPLOYED
        self._deployed[metadata.model_type] = model_id
        del self._staged[metadata.model_type]

        self._save_registry()

        logger.info(f"Deployed model {model_id} (version {metadata.version})")
        return True

    def rollback_model(
        self,
        model_type: ModelType,
        to_version: Optional[int] = None
    ) -> Optional[str]:
        """
        Rollback to a previous model version.

        Args:
            model_type: Type of model to rollback
            to_version: Specific version to rollback to (None for previous)

        Returns:
            Model ID of rolled back model, or None
        """
        # Get currently deployed model
        current_id = self._deployed.get(model_type)
        if not current_id:
            logger.warning(f"No deployed model to rollback from for {model_type.value}")
            return None

        current_version = self._models[current_id].version

        # Find target version
        if to_version is None:
            to_version = current_version - 1

        # Find model
        target_model = None
        for model in self.get_models_by_type(model_type):
            if model.version == to_version:
                target_model = model
                break

        if not target_model:
            logger.warning(f"Model version {to_version} not found for {model_type.value}")
            return None

        # Deploy the target model
        self.deploy_model(target_model.model_id)

        logger.info(f"Rolled back {model_type.value} from v{current_version} to v{to_version}")
        return target_model.model_id

    def get_deployed_model(self, model_type: ModelType) -> Optional[ModelMetadata]:
        """Get the currently deployed model for a type."""
        model_id = self._deployed.get(model_type)
        return self._models.get(model_id) if model_id else None

    def get_model_path(self, model_id: str) -> Optional[str]:
        """Get the file path for a model."""
        path = os.path.join(self.models_dir, f"{model_id}.pt")
        return path if os.path.exists(path) else None

    def calculate_data_hash(self, data_path: str) -> str:
        """Calculate hash of training data for change detection."""
        hasher = hashlib.sha256()

        try:
            with open(data_path, 'rb') as f:
                while chunk := f.read(8192):
                    hasher.update(chunk)
            return hasher.hexdigest()
        except Exception as e:
            logger.warning(f"Failed to calculate data hash: {e}")
            return ""

    def should_retrain(
        self,
        model_type: ModelType,
        min_hours: int = 24,
        min_samples: int = 1000,
        current_data_hash: Optional[str] = None
    ) -> bool:
        """
        Determine if a model should be retrained.

        Args:
            model_type: Type of model to check
            min_hours: Minimum hours since last training
            min_samples: Minimum new samples needed
            current_data_hash: Hash of current training data

        Returns:
            True if retraining is recommended
        """
        deployed = self.get_deployed_model(model_type)

        if not deployed:
            logger.info(f"No deployed model for {model_type.value}, should train")
            return True

        # Check time since last training
        if deployed.trained_at:
            hours_since = (datetime.now(timezone.utc) - deployed.trained_at).total_seconds() / 3600
            if hours_since >= min_hours:
                logger.info(f"{model_type.value} last trained {hours_since:.1f}h ago, should retrain")
                return True

        # Check data hash (for change detection)
        if current_data_hash and deployed.data_hash:
            if current_data_hash != deployed.data_hash:
                logger.info(f"Data hash changed for {model_type.value}, should retrain")
                return True

        return False

    def cleanup_old_models(
        self,
        model_type: ModelType,
        keep_n: int = 5,
        days_old: int = 30
    ):
        """
        Clean up old model versions.

        Args:
            model_type: Type of model to cleanup
            keep_n: Keep this many most recent versions
            days_old: Delete models older than this many days
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=days_old)

        models = self.get_models_by_type(model_type)
        models_to_delete = []

        # Find old models
        for model in models:
            # Skip deployed models
            if self._deployed.get(model_type) == model.model_id:
                continue

            # Skip if within keep window
            if model.version > max([m.version for m in models]) - keep_n:
                continue

            # Check age
            if model.created_at < cutoff:
                models_to_delete.append(model)

        # Delete files and remove from registry
        for model in models_to_delete:
            path = self.get_model_path(model.model_id)
            if path and os.path.exists(path):
                os.remove(path)

            del self._models[model.model_id]

        if models_to_delete:
            self._save_registry()
            logger.info(f"Cleaned up {len(models_to_delete)} old models for {model_type.value}")

    def get_statistics(self) -> Dict[str, Any]:
        """Get registry statistics."""
        stats = {
            "total_models": len(self._models),
            "by_type": {},
            "by_status": {},
            "deployed_count": len(self._deployed),
            "staged_count": len(self._staged)
        }

        for model_type in ModelType:
            type_models = [m for m in self._models.values() if m.model_type == model_type]
            stats["by_type"][model_type.value] = len(type_models)

        for status in ModelStatus:
            status_models = [m for m in self._models.values() if m.status == status]
            stats["by_status"][status.value] = len(status_models)

        return stats


def create_model_registry(**kwargs) -> ModelRegistry:
    """Factory function to create ModelRegistry."""
    return ModelRegistry(**kwargs)
