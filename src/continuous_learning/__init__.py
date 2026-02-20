"""Continuous learning orchestrator.

This module provides the main orchestrator that combines:
- Model registry for versioning
- Training scheduler for periodic retraining
- Data pipeline for preparing training data
- Training pipeline for executing training
- Online learning for real-time updates
"""
from typing import Dict, Optional, List, Any
import asyncio

from .model_registry import (
    ModelRegistry,
    ModelType,
    ModelStatus,
    create_model_registry
)
from .training_scheduler import (
    TrainingScheduler,
    ScheduleType,
    create_training_scheduler
)
from .data_pipeline import (
    DataPreparationPipeline,
    create_data_pipeline
)
from .training_pipeline import (
    TrainingPipeline,
    create_training_pipeline
)
from .online_learning import (
    OnlineLearningBuffer,
    OnlineLearner,
    SASRecOnlineLearner,
    LightGCNOnlineLearner,
    create_online_buffer,
    create_sasrec_online_learner,
    create_lightgcn_online_learner
)
from ...utils.logger import get_logger
from ...utils.config import config

logger = get_logger(__name__)


class ContinuousLearningOrchestrator:
    """
    Main orchestrator for continuous learning.

    Coordinates:
    - Periodic model retraining
    - Online/incremental learning
    - Model versioning and promotion
    - Data pipeline management

    Usage:
        orchestrator = ContinuousLearningOrchestrator()
        await orchestrator.start()

        # Add new interactions
        orchestrator.add_interaction(user_id, video_id, rating)

        # Trigger manual training
        model_id = await orchestrator.train_model(ModelType.SASREC)
    """

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        enable_online_learning: bool = True,
        enable_periodic_training: bool = True
    ):
        """
        Initialize continuous learning orchestrator.

        Args:
            registry: Model registry instance
            enable_online_learning: Enable real-time online learning
            enable_periodic_training: Enable scheduled periodic training
        """
        self.registry = registry or ModelRegistry()

        # Initialize components
        self.data_pipeline = DataPreparationPipeline()
        self.training_pipeline = TrainingPipeline(registry=self.registry)
        self.scheduler = TrainingScheduler(registry=self.registry)

        # Online learning
        self.enable_online_learning = enable_online_learning
        self.enable_periodic_training = enable_periodic_training

        self._online_learners: Dict[ModelType, OnlineLearner] = {}
        self._online_buffers: Dict[ModelType, OnlineLearningBuffer] = {}

        # State
        self._running = False
        self._tasks: List[asyncio.Task] = []

        logger.info("ContinuousLearningOrchestrator initialized")

    async def start(self):
        """Start the continuous learning system."""
        if self._running:
            return

        self._running = True
        logger.info("Starting continuous learning system...")

        # Setup schedules
        if self.enable_periodic_training:
            self._setup_schedules()

        # Start scheduler
        if self.enable_periodic_training:
            await self.scheduler.start()

        logger.info("Continuous learning system started")

    async def stop(self):
        """Stop the continuous learning system."""
        if not self._running:
            return

        self._running = False

        # Stop scheduler
        await self.scheduler.stop()

        # Cancel tasks
        for task in self._tasks:
            task.cancel()

        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

        logger.info("Continuous learning system stopped")

    def _setup_schedules(self):
        """Setup training schedules."""
        # SASRec - Train daily
        async def train_sasrec(model_type):
            return await self.training_pipeline.train_sasrec()

        self.scheduler.add_schedule(
            model_type=ModelType.SASREC,
            schedule_type=ScheduleType.DAILY,
            interval_hours=24,
            min_samples=1000,
            training_function=train_sasrec
        )

        # LightGCN - Train weekly (more expensive)
        async def train_lightgcn(model_type):
            return await self.training_pipeline.train_lightgcn()

        self.scheduler.add_schedule(
            model_type=ModelType.LIGHTGCN,
            schedule_type=ScheduleType.WEEKLY,
            interval_hours=168,  # 7 days
            min_samples=5000,
            training_function=train_lightgcn
        )

        logger.info("Training schedules configured")

    def setup_online_learning(
        self,
        sasrec_model=None,
        lightgcn_model=None
    ):
        """
        Setup online learning for models.

        Args:
            sasrec_model: SASRec model instance (optional)
            lightgcn_model: LightGCN model instance (optional)
        """
        if not self.enable_online_learning:
            return

        if sasrec_model:
            buffer_sasrec = create_online_buffer(max_size=10000)
            learner_sasrec = create_sasrec_online_learner(
                model=sasrec_model,
                buffer=buffer_sasrec
            )
            self._online_buffers[ModelType.SASREC] = buffer_sasrec
            self._online_learners[ModelType.SASREC] = learner_sasrec
            logger.info("SASRec online learning enabled")

        if lightgcn_model:
            buffer_lightgcn = create_online_buffer(max_size=10000)
            learner_lightgcn = create_lightgcn_online_learner(
                model=lightgcn_model,
                buffer=buffer_lightgcn
            )
            self._online_buffers[ModelType.LIGHTGCN] = buffer_lightgcn
            self._online_learners[ModelType.LIGHTGCN] = learner_lightgcn
            logger.info("LightGCN online learning enabled")

    def add_interaction(
        self,
        user_id: str,
        video_id: str,
        rating: float = 1.0
    ):
        """
        Add a new interaction and trigger online learning if enabled.

        Args:
            user_id: User identifier
            video_id: Video identifier
            rating: Interaction rating

        Returns:
            List of model types that were triggered for retraining
        """
        triggered_retraining = []

        # Add to online learners
        for model_type, learner in self._online_learners.items():
            try:
                should_retrain = learner.add_interaction(user_id, video_id, rating)

                if should_retrain:
                    logger.info(f"Online learning triggered retraining for {model_type.value}")
                    triggered_retraining.append(model_type)
            except Exception as e:
                logger.error(f"Online learning error for {model_type.value}: {e}")

        return triggered_retraining

    async def train_model(
        self,
        model_type: ModelType,
        force: bool = False
    ) -> Optional[str]:
        """
        Manually trigger training for a model type.

        Args:
            model_type: Type of model to train
            force: Force training even if not scheduled

        Returns:
            Model ID if training started
        """
        logger.info(f"Manual training triggered for {model_type.value}")

        if model_type == ModelType.SASREC:
            return await self.training_pipeline.train_sasrec()
        elif model_type == ModelType.LIGHTGCN:
            return await self.training_pipeline.train_lightgcn()
        else:
            logger.warning(f"Training not implemented for {model_type.value}")
            return None

    def promote_model(
        self,
        model_type: ModelType,
        model_id: str
    ) -> bool:
        """
        Promote a model to production.

        Args:
            model_type: Type of model
            model_id: Model ID to promote

        Returns:
            True if successful
        """
        # Deploy model
        success = self.registry.deploy_model(model_id)

        if success:
            logger.info(f"Promoted model {model_id} to production")

            # In production, you would:
            # 1. Update the API to use the new model
            # 2. Run validation tests
            # 3. Monitor performance
            # 4. Keep old model for rollback

        return success

    def get_status(self) -> Dict[str, Any]:
        """Get overall system status."""
        status = {
            "running": self._running,
            "online_learning_enabled": self.enable_online_learning,
            "periodic_training_enabled": self.enable_periodic_training,
            "scheduler": self.scheduler.get_status() if self.scheduler else {},
            "registry": self.registry.get_statistics(),
            "online_buffers": {}
        }

        for model_type, buffer in self._online_buffers.items():
            status["online_buffers"][model_type.value] = buffer.get_statistics()

        return status

    def get_training_recommendations(self) -> Dict[str, Any]:
        """
        Get recommendations for which models need training.

        Returns:
            Dictionary with training recommendations
        """
        recommendations = {
            "immediate": [],  # Train now
            "soon": [],       # Train soon
            "scheduled": []   # Already scheduled
        }

        # Check each model type
        for model_type in [ModelType.SASREC, ModelType.LIGHTGCN]:
            # Check if should train based on registry
            if self.registry.should_retrain(model_type, min_hours=6):
                recommendations["immediate"].append(model_type.value)
            elif self.registry.should_retrain(model_type, min_hours=24):
                recommendations["soon"].append(model_type.value)

            # Check scheduled
            schedule = self.scheduler._schedules.get(model_type)
            if schedule and schedule.enabled:
                recommendations["scheduled"].append({
                    "model": model_type.value,
                    "next_run": schedule.next_run.isoformat() if schedule.next_run else None
                })

        return recommendations


def create_continuous_learning_orchestrator(**kwargs) -> ContinuousLearningOrchestrator:
    """Factory function to create ContinuousLearningOrchestrator."""
    return ContinuousLearningOrchestrator(**kwargs)


__all__ = [
    "ModelRegistry",
    "ModelType",
    "ModelStatus",
    "TrainingScheduler",
    "ScheduleType",
    "DataPreparationPipeline",
    "TrainingPipeline",
    "OnlineLearningBuffer",
    "OnlineLearner",
    "SASRecOnlineLearner",
    "LightGCNOnlineLearner",
    "ContinuousLearningOrchestrator",
    "create_model_registry",
    "create_training_scheduler",
    "create_data_pipeline",
    "create_training_pipeline",
    "create_online_buffer",
    "create_sasrec_online_learner",
    "create_lightgcn_online_learner",
    "create_continuous_learning_orchestrator"
]
