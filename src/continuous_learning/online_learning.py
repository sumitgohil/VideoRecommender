"""Online learning hooks for incremental model updates.

This module provides online/incremental learning capabilities for
real-time model updates as new interactions arrive.
"""
from typing import Dict, Optional, List
from collections import deque
import numpy as np

from ...utils.logger import get_logger

logger = get_logger(__name__)


class OnlineLearningBuffer:
    """
    Buffer for storing recent interactions for online learning.

    Features:
    - Sliding window of recent interactions
    - Per-user and per-item buffers
    - Efficient sampling for training
    """

    def __init__(
        self,
        max_size: int = 10000,
        per_user_buffer_size: int = 100
    ):
        """
        Initialize online learning buffer.

        Args:
            max_size: Maximum total interactions to store
            per_user_buffer_size: Max interactions per user
        """
        self.max_size = max_size
        self.per_user_buffer_size = per_user_buffer_size

        # Global buffer (sliding window)
        self._buffer: deque = deque(maxlen=max_size)

        # Per-user buffers
        self._user_buffers: Dict[str, deque] = {}

        # Statistics
        self._total_added = 0
        self._total_dropped = 0

        logger.info(f"OnlineLearningBuffer initialized (max_size={max_size})")

    def add_interaction(
        self,
        user_id: str,
        item_id: str,
        rating: float = 1.0
    ):
        """
        Add an interaction to the buffer.

        Args:
            user_id: User identifier
            item_id: Item identifier
            rating: Interaction rating/score
        """
        interaction = {
            "user_id": user_id,
            "item_id": item_id,
            "rating": rating
        }

        # Add to global buffer
        dropped = len(self._buffer) >= self._buffer.maxlen
        self._buffer.append(interaction)
        self._total_added += 1
        if dropped:
            self._total_dropped += 1

        # Add to per-user buffer
        if user_id not in self._user_buffers:
            self._user_buffers[user_id] = deque(maxlen=self.per_user_buffer_size)

        self._user_buffers[user_id].append(interaction)

    def get_user_interactions(
        self,
        user_id: str,
        limit: Optional[int] = None
    ) -> List[Dict]:
        """Get recent interactions for a user."""
        if user_id not in self._user_buffers:
            return []

        interactions = list(self._user_buffers[user_id])
        if limit:
            return interactions[-limit:]
        return interactions

    def sample_batch(
        self,
        batch_size: int,
        recent_only: bool = True
    ) -> List[Dict]:
        """
        Sample a batch of interactions for training.

        Args:
            batch_size: Number of interactions to sample
            recent_only: Only sample from most recent additions

        Returns:
            List of sampled interactions
        """
        buffer_list = list(self._buffer)

        if recent_only:
            # Sample from most recent 10%
            recent_count = max(1, len(buffer_list) // 10)
            buffer_list = buffer_list[-recent_count:]

        if len(buffer_list) < batch_size:
            return buffer_list

        # Sample with replacement if needed
        indices = np.random.choice(len(buffer_list), size=batch_size, replace=True)
        return [buffer_list[i] for i in indices]

    def get_statistics(self) -> Dict[str, int]:
        """Get buffer statistics."""
        return {
            "current_size": len(self._buffer),
            "total_added": self._total_added,
            "total_dropped": self._total_dropped,
            "num_users": len(self._user_buffers),
            "utilization": len(self._buffer) / self.max_size
        }

    def clear(self):
        """Clear all buffers."""
        self._buffer.clear()
        self._user_buffers.clear()
        logger.info("OnlineLearningBuffer cleared")


class OnlineLearner:
    """
    Base class for online learning.

    Provides hooks for incrementally updating models as new
    interactions arrive.
    """

    def __init__(
        self,
        buffer: Optional[OnlineLearningBuffer] = None,
        update_interval: int = 100,
        min_updates_for_retraining: int = 1000
    ):
        """
        Initialize online learner.

        Args:
            buffer: Interaction buffer
            update_interval: Update model every N new interactions
            min_updates_for_retraining: Minimum updates before full retrain
        """
        self.buffer = buffer or OnlineLearningBuffer()
        self.update_interval = update_interval
        self.min_updates_for_retraining = min_updates_for_retraining

        self._update_count = 0
        self._last_update_size = 0

    def add_interaction(
        self,
        user_id: str,
        item_id: str,
        rating: float = 1.0
    ) -> bool:
        """
        Add an interaction and potentially trigger an update.

        Args:
            user_id: User identifier
            item_id: Item identifier
            rating: Interaction rating

        Returns:
            True if an update was triggered
        """
        self.buffer.add_interaction(user_id, item_id, rating)

        # Check if we should update
        buffer_size = len(self.buffer)
        if buffer_size - self._last_update_size >= self.update_interval:
            self._last_update_size = buffer_size
            self._update_count += 1

            # Perform incremental update
            should_retrain = self._incremental_update()

            if should_retrain and self._update_count >= self.min_updates_for_retraining:
                logger.info("Triggering full retrain based on online learning")
                self._update_count = 0
                return True

        return False

    def _incremental_update(self) -> bool:
        """
        Perform incremental model update.

        Override in subclasses.

        Returns:
            True if full retrain is needed
        """
        # Default: no-op, return True to trigger retrain
        return True


class SASRecOnlineLearner(OnlineLearner):
    """Online learning hooks for SASRec model."""

    def __init__(
        self,
        model,
        buffer: Optional[OnlineLearningBuffer] = None,
        learning_rate: float = 0.0001
    ):
        """
        Initialize SASRec online learner.

        Args:
            model: SASRec model instance
            buffer: Interaction buffer
            learning_rate: Learning rate for online updates
        """
        super().__init__(buffer)
        self.model = model
        self.learning_rate = learning_rate

        # Optimizer for online updates
        import torch
        import torch.optim as optim

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

    def _incremental_update(self) -> bool:
        """
        Perform incremental update for SASRec.

        For SASRec, true online learning is challenging. We use a simple
        approach: periodically sample recent interactions and do a few
        gradient steps.

        Returns:
            True if full retrain is needed
        """
        import torch
        from torch.utils.data import DataLoader

        # Sample recent interactions
        batch_size = min(64, len(self.buffer))
        interactions = self.buffer.sample_batch(batch_size)

        if len(interactions) < 10:
            return False

        # Convert to training format (simplified)
        # Group by user
        user_sequences: Dict[str, List[int]] = {}
        for interaction in interactions:
            user_id = interaction["user_id"]
            item_id = interaction["item_id"]

            if user_id not in user_sequences:
                user_sequences[user_id] = []
            user_sequences[user_id].append(hash(item_id) % 100000)  # Simple hashing

        # Do a few gradient steps
        self.model.train()
        for _ in range(3):  # Few steps to avoid catastrophic forgetting
            for sequence in user_sequences.values():
                if len(sequence) < 2:
                    continue

                # Prepare input
                if len(sequence) > self.model.max_len:
                    sequence = sequence[-self.model.max_len:]

                padded = sequence + [0] * (self.model.max_len - len(sequence))
                input_tensor = torch.tensor([padded], dtype=torch.long)

                # Forward pass (simplified - no target)
                try:
                    logits = self.model(input_tensor)

                    # Dummy loss (just to keep embeddings fresh)
                    loss = logits.mean()

                    # Backward pass
                    self.optimizer.zero_grad()
                    loss.backward()

                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                    self.optimizer.step()
                except Exception as e:
                    logger.debug(f"Online update step failed: {e}")

        # Return True periodically to trigger full retrain
        return self._update_count % 10 == 0


class LightGCNOnlineLearner(OnlineLearner):
    """Online learning hooks for LightGCN model."""

    def __init__(
        self,
        model,
        buffer: Optional[OnlineLearningBuffer] = None,
        learning_rate: float = 0.0001
    ):
        """
        Initialize LightGCN online learner.

        Args:
            model: LightGCN model instance
            buffer: Interaction buffer
            learning_rate: Learning rate for online updates
        """
        super().__init__(buffer)
        self.model = model
        self.learning_rate = learning_rate

        # Optimizer for embeddings only (fast update)
        import torch
        import torch.optim as optim

        self.embedding_optimizer = optim.SGD(
            list(self.model.user_embedding.parameters()) +
            list(self.model.item_embedding.parameters()),
            lr=learning_rate,
            momentum=0.9
        )

    def _incremental_update(self) -> bool:
        """
        Perform incremental update for LightGCN.

        For LightGCN, we can efficiently update embeddings using
        the new interactions via gradient steps on the BPR loss.

        Returns:
            True if full retrain is needed
        """
        import torch

        # Sample recent interactions
        batch_size = min(512, len(self.buffer))
        interactions = self.buffer.sample_batch(batch_size)

        if len(interactions) < 10:
            return False

        # Get mappings (need to have these from training)
        # This is simplified - in production you'd maintain the mappings
        self.model.train()

        # Do a few gradient steps on new interactions
        for _ in range(5):
            for interaction in interactions:
                # Simple hash-based index (in production, use actual mappings)
                user_idx = hash(interaction["user_id"]) % self.model.num_users
                pos_item_idx = hash(interaction["item_id"]) % self.model.num_items

                # Sample negative item
                neg_item_idx = torch.randint(0, self.model.num_items, (1,)).item()

                # Compute BPR loss
                import torch.nn.functional as F

                try:
                    user_emb = self.model.user_embedding.weight[user_idx]
                    pos_item_emb = self.model.item_embedding.weight[pos_item_idx]
                    neg_item_emb = self.model.item_embedding.weight[neg_item_idx]

                    pos_score = (user_emb * pos_item_emb).sum()
                    neg_score = (user_emb * neg_item_emb).sum()

                    loss = -F.logsigmoid(pos_score - neg_score)

                    # Backward pass (only embeddings)
                    self.embedding_optimizer.zero_grad()
                    loss.backward()
                    self.embedding_optimizer.step()
                except Exception as e:
                    logger.debug(f"Online update step failed: {e}")

        # Return True periodically to trigger full retrain
        # Full retrain rebuilds the graph structure
        return self._update_count % 20 == 0


def create_online_buffer(**kwargs) -> OnlineLearningBuffer:
    """Factory function to create OnlineLearningBuffer."""
    return OnlineLearningBuffer(**kwargs)


def create_sasrec_online_learner(**kwargs) -> SASRecOnlineLearner:
    """Factory function to create SASRecOnlineLearner."""
    return SASRecOnlineLearner(**kwargs)


def create_lightgcn_online_learner(**kwargs) -> LightGCNOnlineLearner:
    """Factory function to create LightGCNOnlineLearner."""
    return LightGCNOnlineLearner(**kwargs)
