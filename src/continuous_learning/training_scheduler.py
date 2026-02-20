"""Training scheduler for periodic model retraining.

This module provides a scheduler that automatically retrains models
on a periodic basis or when triggered by data changes.
"""
from typing import Dict, Optional, Callable, Any, List
from datetime import datetime, timezone, timedelta
from dataclasses import dataclass
from enum import Enum
import asyncio
import traceback

from .model_registry import ModelRegistry, ModelType, ModelStatus
from ...utils.logger import get_logger
from ...utils.config import config

logger = get_logger(__name__)


class ScheduleType(Enum):
    """Schedule type."""
    HOURLY = "hourly"
    DAILY = "daily"
    WEEKLY = "weekly"
    INTERVAL = "interval"


@dataclass
class TrainingSchedule:
    """Schedule configuration for a model type."""
    model_type: ModelType
    schedule_type: ScheduleType
    interval_hours: int = 24
    min_samples: int = 1000
    enabled: bool = True
    last_run: Optional[datetime] = None
    next_run: Optional[datetime] = None
    training_function: Optional[Callable] = None


class TrainingScheduler:
    """
    Scheduler for periodic model retraining.

    Features:
    - Configurable schedules (hourly, daily, weekly, custom interval)
    - Data-driven triggers (sample count, data hash changes)
    - Asynchronous training execution
    - Training status tracking
    - Automatic model promotion
    """

    def __init__(
        self,
        model_registry: Optional[ModelRegistry] = None
    ):
        """
        Initialize training scheduler.

        Args:
            model_registry: Model registry for managing trained models
        """
        self.model_registry = model_registry or ModelRegistry()

        # Schedule configurations
        self._schedules: Dict[ModelType, TrainingSchedule] = {}

        # Training status
        self._training_in_progress: Dict[ModelType, bool] = {}
        self._training_locks: Dict[ModelType, asyncio.Lock] = {}

        # Background task
        self._scheduler_task: Optional[asyncio.Task] = None
        self._running = False

        logger.info("TrainingScheduler initialized")

    def add_schedule(
        self,
        model_type: ModelType,
        schedule_type: ScheduleType = ScheduleType.DAILY,
        interval_hours: int = 24,
        min_samples: int = 1000,
        training_function: Optional[Callable] = None
    ):
        """
        Add a training schedule for a model type.

        Args:
            model_type: Type of model to schedule
            schedule_type: Type of schedule
            interval_hours: Hours between trainings (for INTERVAL type)
            min_samples: Minimum samples needed to trigger training
            training_function: Async function to call for training
        """
        schedule = TrainingSchedule(
            model_type=model_type,
            schedule_type=schedule_type,
            interval_hours=interval_hours,
            min_samples=min_samples,
            training_function=training_function
        )

        # Calculate next run time
        schedule.next_run = self._calculate_next_run(schedule)

        self._schedules[model_type] = schedule
        self._training_locks[model_type] = asyncio.Lock()

        logger.info(
            f"Added schedule for {model_type.value}: "
            f"{schedule_type.value} every {interval_hours}h, "
            f"next run at {schedule.next_run}"
        )

    def _calculate_next_run(
        self,
        schedule: TrainingSchedule
    ) -> datetime:
        """Calculate the next run time for a schedule."""
        now = datetime.now(timezone.utc)

        if schedule.schedule_type == ScheduleType.HOURLY:
            return now + timedelta(hours=1)
        elif schedule.schedule_type == ScheduleType.DAILY:
            return now + timedelta(days=1)
        elif schedule.schedule_type == ScheduleType.WEEKLY:
            return now + timedelta(weeks=1)
        else:  # INTERVAL
            return now + timedelta(hours=schedule.interval_hours)

    def remove_schedule(self, model_type: ModelType):
        """Remove a training schedule."""
        if model_type in self._schedules:
            del self._schedules[model_type]
            logger.info(f"Removed schedule for {model_type.value}")

    def should_train(self, model_type: ModelType) -> bool:
        """
        Check if a model type should be trained now.

        Args:
            model_type: Type of model to check

        Returns:
            True if training should be triggered
        """
        schedule = self._schedules.get(model_type)
        if not schedule or not schedule.enabled:
            return False

        # Check if training is already in progress
        if self._training_in_progress.get(model_type, False):
            return False

        # Check time
        now = datetime.now(timezone.utc)
        if schedule.next_run and now < schedule.next_run:
            return False

        # Check sample count using registry
        if not self.model_registry.should_retrain(
            model_type,
            min_hours=0,  # We handle timing via schedule
            min_samples=schedule.min_samples
        ):
            return False

        return True

    async def train_model(
        self,
        model_type: ModelType,
        force: bool = False
    ) -> Optional[str]:
        """
        Train a model type.

        Args:
            model_type: Type of model to train
            force: Force training even if not scheduled

        Returns:
            Model ID if training started, None otherwise
        """
        if not force and not self.should_train(model_type):
            logger.debug(f"Skipping training for {model_type.value}")
            return None

        schedule = self._schedules.get(model_type)
        if not schedule:
            logger.warning(f"No schedule found for {model_type.value}")
            return None

        # Check if training is already in progress
        async with self._training_locks.get(model_type, asyncio.Lock()):
            if self._training_in_progress.get(model_type, False):
                logger.info(f"Training already in progress for {model_type.value}")
                return None

            self._training_in_progress[model_type] = True

            try:
                logger.info(f"Starting training for {model_type.value}")

                # Call training function if provided
                if schedule.training_function:
                    model_id = await schedule.training_function(model_type)

                    if model_id:
                        # Update schedule
                        schedule.last_run = datetime.now(timezone.utc)
                        schedule.next_run = self._calculate_next_run(schedule)

                        # Stage the model
                        self.model_registry.stage_model(model_id)

                        logger.info(f"Training completed for {model_type.value}: {model_id}")
                        return model_id
                else:
                    logger.warning(f"No training function for {model_type.value}")
                    return None

            except Exception as e:
                logger.error(f"Training failed for {model_type.value}: {e}")
                logger.error(traceback.format_exc())
                return None
            finally:
                self._training_in_progress[model_type] = False

    async def start(self):
        """Start the background scheduler."""
        if self._running:
            return

        self._running = True
        self._scheduler_task = asyncio.create_task(self._scheduler_loop())
        logger.info("Training scheduler started")

    async def stop(self):
        """Stop the background scheduler."""
        if not self._running:
            return

        self._running = False

        if self._scheduler_task:
            self._scheduler_task.cancel()
            try:
                await self._scheduler_task
            except asyncio.CancelledError:
                pass

        logger.info("Training scheduler stopped")

    async def _scheduler_loop(self):
        """Background scheduler loop."""
        logger.info("Scheduler loop started")

        while self._running:
            try:
                now = datetime.now(timezone.utc)

                # Check each schedule
                for model_type, schedule in self._schedules.items():
                    if not schedule.enabled:
                        continue

                    # Check if it's time to train
                    if schedule.next_run and now >= schedule.next_run:
                        logger.info(f"Triggering training for {model_type.value}")
                        asyncio.create_task(self.train_model(model_type))

                # Wait before next check
                await asyncio.sleep(60)  # Check every minute

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Scheduler loop error: {e}")
                await asyncio.sleep(60)

        logger.info("Scheduler loop stopped")

    def get_status(self) -> Dict[str, Any]:
        """Get scheduler status."""
        status = {
            "running": self._running,
            "schedules": {},
            "training_in_progress": self._training_in_progress.copy()
        }

        for model_type, schedule in self._schedules.items():
            status["schedules"][model_type.value] = {
                "schedule_type": schedule.schedule_type.value,
                "interval_hours": schedule.interval_hours,
                "enabled": schedule.enabled,
                "last_run": schedule.last_run.isoformat() if schedule.last_run else None,
                "next_run": schedule.next_run.isoformat() if schedule.next_run else None,
                "min_samples": schedule.min_samples
            }

        return status

    async def trigger_training(
        self,
        model_type: ModelType
    ) -> Optional[str]:
        """
        Manually trigger training for a model type.

        Args:
            model_type: Type of model to train

        Returns:
            Model ID if training started
        """
        return await self.train_model(model_type, force=True)


def create_training_scheduler(**kwargs) -> TrainingScheduler:
    """Factory function to create TrainingScheduler."""
    return TrainingScheduler(**kwargs)
