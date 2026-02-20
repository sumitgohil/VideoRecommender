"""Async task queue for processing video analysis and other long-running tasks."""
from typing import Optional, Dict, Any, List, Callable, Awaitable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from collections import deque
import asyncio
import uuid
import json
import traceback
import pickle

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class TaskStatus(Enum):
    """Task status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRYING = "retrying"


class TaskPriority(Enum):
    """Task priority levels."""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    URGENT = 4


@dataclass
class TaskResult:
    """Result of a completed task."""
    success: bool
    data: Any = None
    error: Optional[str] = None
    traceback_str: Optional[str] = None
    execution_time: float = 0.0
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


@dataclass
class AsyncTask:
    """Async task definition."""
    task_id: str
    func: Callable
    args: tuple = field(default_factory=tuple)
    kwargs: dict = field(default_factory=dict)
    status: TaskStatus = TaskStatus.PENDING
    priority: TaskPriority = TaskPriority.NORMAL
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    result: Optional[TaskResult] = None
    retry_count: int = 0
    max_retries: int = 3
    timeout: float = 300.0  # seconds
    depends_on: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class AsyncTaskQueue:
    """
    In-memory and Redis-backed async task queue.

    Features:
    - Task enqueueing with priority
    - Worker processes for task execution
    - Task dependency management
    - Retry logic with exponential backoff
    - Dead letter queue for failed tasks
    - Task result persistence
    """

    def __init__(
        self,
        redis_url: Optional[str] = None,
        num_workers: int = 4,
        max_queue_size: int = 10000
    ):
        """
        Initialize async task queue.

        Args:
            redis_url: Redis URL for persistence
            num_workers: Number of worker processes
            max_queue_size: Maximum queue size
        """
        self.redis_url = redis_url or config.redis_url
        self.num_workers = num_workers
        self.max_queue_size = max_queue_size

        # Task queues
        self._pending_tasks: deque[AsyncTask] = deque()
        self._running_tasks: Dict[str, AsyncTask] = {}
        self._completed_tasks: Dict[str, AsyncTask] = {}

        # Redis connection
        self._redis = None
        self._connect_redis()

        # Workers
        self._workers: List[asyncio.Task] = []
        self._running = False

        logger.info(f"AsyncTaskQueue initialized with {num_workers} workers")

    def _connect_redis(self):
        """Connect to Redis for task persistence."""
        if not REDIS_AVAILABLE:
            logger.warning("Redis not available, task queue will be in-memory only")
            return

        try:
            self._redis = redis.from_url(
                self.redis_url,
                decode_responses=False,
                socket_timeout=5
            )
            self._redis.ping()
            logger.info("Connected to Redis for task queue")
        except Exception as e:
            logger.warning(f"Failed to connect to Redis: {e}")
            self._redis = None

    async def start(self):
        """Start the task queue workers."""
        if self._running:
            return

        self._running = True
        logger.info(f"Starting {self.num_workers} task queue workers")

        for i in range(self.num_workers):
            worker = asyncio.create_task(self._worker(f"worker-{i}"))
            self._workers.append(worker)

    async def stop(self):
        """Stop the task queue workers."""
        if not self._running:
            return

        logger.info("Stopping task queue workers...")
        self._running = False

        # Cancel all workers
        for worker in self._workers:
            worker.cancel()

        # Wait for workers to finish
        await asyncio.gather(*self._workers, return_exceptions=True)

        self._workers.clear()
        logger.info("Task queue workers stopped")

    async def enqueue(
        self,
        func: Callable,
        *args,
        priority: TaskPriority = TaskPriority.NORMAL,
        max_retries: int = 3,
        timeout: float = 300.0,
        depends_on: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> str:
        """
        Enqueue a task for async execution.

        Args:
            func: Async function to execute
            *args: Function arguments
            priority: Task priority
            max_retries: Maximum retry attempts
            timeout: Task timeout in seconds
            depends_on: List of task IDs this task depends on
            metadata: Additional metadata
            **kwargs: Function keyword arguments

        Returns:
            Task ID
        """
        if len(self._pending_tasks) >= self.max_queue_size:
            raise RuntimeError("Task queue is full")

        task_id = f"task_{uuid.uuid4().hex}"

        task = AsyncTask(
            task_id=task_id,
            func=func,
            args=args,
            kwargs=kwargs,
            priority=priority,
            max_retries=max_retries,
            timeout=timeout,
            depends_on=depends_on or [],
            metadata=metadata or {}
        )

        # Add to queue based on priority
        self._pending_tasks.append(task)

        # Sort by priority (higher first)
        self._pending_tasks = deque(
            sorted(self._pending_tasks, key=lambda t: t.priority.value, reverse=True)
        )

        # Persist to Redis
        if self._redis:
            self._save_task_to_redis(task)

        logger.info(f"Enqueued task {task_id} (priority: {priority.name})")
        return task_id

    async def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """
        Get the status of a task.

        Args:
            task_id: Task identifier

        Returns:
            Task status dict or None if not found
        """
        # Check running tasks
        if task_id in self._running_tasks:
            task = self._running_tasks[task_id]
            return self._task_to_dict(task)

        # Check completed tasks
        if task_id in self._completed_tasks:
            task = self._completed_tasks[task_id]
            return self._task_to_dict(task)

        # Check pending tasks
        for task in self._pending_tasks:
            if task.task_id == task_id:
                return self._task_to_dict(task)

        # Check Redis
        if self._redis:
            task_data = self._redis.get(f"task:{task_id}")
            if task_data:
                return pickle.loads(task_data)

        return None

    async def get_task_result(self, task_id: str, timeout: Optional[float] = None) -> Optional[TaskResult]:
        """
        Get task result, waiting if task is pending/running.

        Args:
            task_id: Task identifier
            timeout: Max wait time in seconds

        Returns:
            Task result or None if timeout/not found
        """
        start_time = asyncio.get_event_loop().time()

        while True:
            status = await self.get_task_status(task_id)

            if not status:
                return None

            if status["status"] in [TaskStatus.COMPLETED.value, TaskStatus.FAILED.value]:
                return TaskResult(
                    success=status["status"] == TaskStatus.COMPLETED.value,
                    data=status.get("result"),
                    error=status.get("error"),
                    traceback_str=status.get("traceback"),
                    execution_time=status.get("execution_time", 0.0),
                    started_at=status.get("started_at"),
                    completed_at=status.get("completed_at")
                )

            if timeout and (asyncio.get_event_loop().time() - start_time) > timeout:
                return None

            # Wait before checking again
            await asyncio.sleep(0.5)

    def _task_to_dict(self, task: AsyncTask) -> Dict[str, Any]:
        """Convert task to dictionary."""
        return {
            "task_id": task.task_id,
            "status": task.status.value,
            "priority": task.priority.value,
            "created_at": task.created_at.isoformat(),
            "started_at": task.started_at.isoformat() if task.started_at else None,
            "completed_at": task.completed_at.isoformat() if task.completed_at else None,
            "retry_count": task.retry_count,
            "max_retries": task.max_retries,
            "result": task.result.data if task.result else None,
            "error": task.result.error if task.result else None,
            "execution_time": task.result.execution_time if task.result else 0,
            "depends_on": task.depends_on,
            "metadata": task.metadata
        }

    def _save_task_to_redis(self, task: AsyncTask):
        """Save task state to Redis."""
        if not self._redis:
            return

        key = f"task:{task.task_id}"
        data = pickle.dumps(task)
        self._redis.setex(key, 86400, data)  # 24 hour expiry

    async def _worker(self, worker_id: str):
        """Worker coroutine that processes tasks from the queue."""
        logger.info(f"Worker {worker_id} started")

        while self._running:
            try:
                # Get next task
                task = self._get_next_task()

                if not task:
                    await asyncio.sleep(0.1)
                    continue

                # Check dependencies
                if task.depends_on:
                    deps_complete = await self._check_dependencies(task)
                    if not deps_complete:
                        # Put back in queue and check later
                        await asyncio.sleep(1)
                        self._pending_tasks.append(task)
                        continue

                # Execute task
                await self._execute_task(task)

            except Exception as e:
                logger.error(f"Worker {worker_id} error: {e}")
                await asyncio.sleep(1)

        logger.info(f"Worker {worker_id} stopped")

    def _get_next_task(self) -> Optional[AsyncTask]:
        """Get next task from queue."""
        if not self._pending_tasks:
            return None

        # Get highest priority task that's ready
        ready_tasks = []
        for task in self._pending_tasks:
            if not task.depends_on:
                ready_tasks.append(task)

        if ready_tasks:
            # Get highest priority
            ready_tasks.sort(key=lambda t: t.priority.value, reverse=True)
            task = ready_tasks[0]

            # Remove from queue
            for i, t in enumerate(self._pending_tasks):
                if t.task_id == task.task_id:
                    del self._pending_tasks[i]
                    break

            return task

        return None

    async def _check_dependencies(self, task: AsyncTask) -> bool:
        """Check if task dependencies are complete."""
        for dep_id in task.depends_on:
            dep_status = await self.get_task_status(dep_id)
            if not dep_status:
                return False
            if dep_status["status"] != TaskStatus.COMPLETED.value:
                return False
        return True

    async def _execute_task(self, task: AsyncTask):
        """Execute a task."""
        task.status = TaskStatus.RUNNING
        task.started_at = datetime.now(timezone.utc)
        self._running_tasks[task.task_id] = task

        try:
            # Run with timeout
            result = await asyncio.wait_for(
                task.func(*task.args, **task.kwargs),
                timeout=task.timeout
            )

            task.result = TaskResult(
                success=True,
                data=result,
                execution_time=(datetime.now(timezone.utc) - task.started_at).total_seconds()
            )
            task.status = TaskStatus.COMPLETED
            logger.info(f"Task {task.task_id} completed successfully")

        except asyncio.TimeoutError:
            task.result = TaskResult(
                success=False,
                error="Task timed out",
                execution_time=(datetime.now(timezone.utc) - task.started_at).total_seconds()
            )
            task.status = TaskStatus.FAILED
            logger.warning(f"Task {task.task_id} timed out")

        except Exception as e:
            task.result = TaskResult(
                success=False,
                error=str(e),
                traceback_str=traceback.format_exc(),
                execution_time=(datetime.now(timezone.utc) - task.started_at).total_seconds()
            )
            task.status = TaskStatus.FAILED
            logger.error(f"Task {task.task_id} failed: {e}")

        finally:
            task.completed_at = datetime.now(timezone.utc)
            del self._running_tasks[task.task_id]
            self._completed_tasks[task.task_id] = task

            # Update Redis
            if self._redis:
                self._save_task_to_redis(task)

            # Retry if needed
            if not task.result.success and task.retry_count < task.max_retries:
                task.status = TaskStatus.RETRYING
                task.retry_count += 1
                # Exponential backoff
                await asyncio.sleep(2 ** task.retry_count)

                # Re-queue
                self._pending_tasks.append(task)

    def get_queue_stats(self) -> Dict[str, Any]:
        """Get queue statistics."""
        return {
            "pending": len(self._pending_tasks),
            "running_tasks": len(self._running_tasks),
            "completed": len(self._completed_tasks),
            "workers": len(self._workers),
            "running": self._running,
            "max_queue_size": self.max_queue_size
        }


# Singleton instance
_task_queue: Optional[AsyncTaskQueue] = None


def get_task_queue() -> Optional[AsyncTaskQueue]:
    """Get the global task queue instance."""
    return _task_queue


async def start_task_queue(num_workers: int = 4):
    """Start the global task queue."""
    global _task_queue
    if _task_queue is None:
        _task_queue = AsyncTaskQueue(num_workers=num_workers)
        await _task_queue.start()


async def stop_task_queue():
    """Stop the global task queue."""
    global _task_queue
    if _task_queue:
        await _task_queue.stop()
        _task_queue = None


async def enqueue_task(
    func: Callable[..., Awaitable[Any]],
    *args,
    priority: TaskPriority = TaskPriority.NORMAL,
    **kwargs
) -> str:
    """
    Enqueue a task to the global task queue.

    Usage:
        result = await enqueue_task(my_async_function, arg1, arg2)
    """
    task_queue = get_task_queue()
    if not task_queue:
        raise RuntimeError("Task queue not initialized. Call start_task_queue() first.")

    return await task_queue.enqueue(
        func,
        *args,
        priority=priority,
        **kwargs
    )


def create_task_queue(**kwargs) -> AsyncTaskQueue:
    """Factory function to create AsyncTaskQueue instance."""
    return AsyncTaskQueue(**kwargs)
