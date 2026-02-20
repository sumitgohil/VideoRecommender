"""Session-based recommendation service using SASRec.

This module provides a service for using SASRec models to generate
session-based and sequential recommendations.
"""
from typing import List, Dict, Any, Optional, Tuple
from collections import deque
import numpy as np

from .sasrec_model import SASRecModel
from ..interaction_store import InteractionStore
from ...utils.logger import get_logger

logger = get_logger(__name__)


class SessionBasedRecommender:
    """
    Session-based recommendation service using SASRec.

    Features:
    - Real-time session tracking
    - Sequential prediction
    - Cold-start handling for sessions
    - Session state management
    """

    def __init__(
        self,
        model: Optional[SASRecModel] = None,
        interaction_store: Optional[InteractionStore] = None,
        max_session_items: int = 100,
        min_session_items: int = 3
    ):
        """
        Initialize session-based recommender.

        Args:
            model: Trained SASRec model
            interaction_store: Interaction data store
            max_session_items: Maximum items to keep in session
            min_session_items: Minimum items before using sequential model
        """
        self.model = model
        self.interaction_store = interaction_store
        self.max_session_items = max_session_items
        self.min_session_items = min_session_items

        # User session tracking (user_id -> deque of item_ids)
        self._user_sessions: Dict[str, deque] = {}

        # Item ID mapping (if using continuous IDs)
        self._item_to_idx: Dict[str, int] = {}
        self._idx_to_item: Dict[int, str] = {}

        logger.info("SessionBasedRecommender initialized")

    def set_item_mapping(
        self,
        item_to_idx: Dict[str, int],
        idx_to_item: Dict[int, str]
    ):
        """Set item ID mappings."""
        self._item_to_idx = item_to_idx
        self._idx_to_item = idx_to_item

    def _to_idx(self, item_id: str) -> Optional[int]:
        """Convert item ID to index."""
        return self._item_to_idx.get(item_id)

    def _to_item_id(self, idx: int) -> Optional[str]:
        """Convert index to item ID."""
        return self._idx_to_item.get(idx)

    def add_to_session(
        self,
        user_id: str,
        video_id: str,
        interaction_type: str = "watch"
    ):
        """
        Add an item to the user's current session.

        Args:
            user_id: User identifier
            video_id: Video identifier
            interaction_type: Type of interaction (watch, like, share, etc.)
        """
        if user_id not in self._user_sessions:
            self._user_sessions[user_id] = deque(maxlen=self.max_session_items)

        # Convert to index if mapping exists
        idx = self._to_idx(video_id)
        if idx is not None:
            self._user_sessions[user_id].append(idx)
        else:
            # Use hash as fallback (not ideal but works)
            idx = hash(video_id) % (10**6)
            self._user_sessions[user_id].append(idx)

        logger.debug(f"Added {video_id} to session for user {user_id}. Session length: {len(self._user_sessions[user_id])}")

    def get_session(self, user_id: str) -> List[int]:
        """Get current session items for a user."""
        return list(self._user_sessions.get(user_id, []))

    def clear_session(self, user_id: str):
        """Clear the session for a user."""
        if user_id in self._user_sessions:
            del self._user_sessions[user_id]

    def recommend_for_session(
        self,
        user_id: str,
        top_k: int = 100,
        exclude_seen: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate recommendations based on user's current session.

        Args:
            user_id: User identifier
            top_k: Number of recommendations to return
            exclude_seen: Whether to exclude items from current session

        Returns:
            List of recommended items with scores
        """
        if not self.model:
            logger.warning("No SASRec model available")
            return []

        # Get session items
        session_items = self.get_session(user_id)

        if len(session_items) < self.min_session_items:
            logger.debug(f"Session too short for user {user_id}: {len(session_items)} items")
            return []

        # Items to exclude
        exclude_items = session_items if exclude_seen else []

        # Generate recommendations
        recommendations = self.model.recommend(
            item_seq=session_items,
            top_k=top_k,
            exclude_items=exclude_items
        )

        # Convert back to item IDs and format output
        results = []
        for idx, score in recommendations:
            item_id = self._to_item_id(idx)
            if item_id:
                results.append({
                    "id": item_id,
                    "score": score,
                    "rec_source": "sasrec_session",
                    "session_length": len(session_items)
                })

        logger.info(f"Generated {len(results)} session-based recommendations for user {user_id}")
        return results

    def recommend_with_history(
        self,
        user_id: str,
        history: List[str],
        top_k: int = 100,
        exclude_seen: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate recommendations based on provided history (without modifying session).

        Args:
            user_id: User identifier
            history: List of video IDs in historical order
            top_k: Number of recommendations
            exclude_seen: Whether to exclude history items

        Returns:
            List of recommended items with scores
        """
        if not self.model:
            return []

        # Convert history to indices
        history_indices = []
        for video_id in history:
            idx = self._to_idx(video_id)
            if idx is not None:
                history_indices.append(idx)
            else:
                idx = hash(video_id) % (10**6)
                history_indices.append(idx)

        if len(history_indices) < self.min_session_items:
            return []

        exclude_items = history_indices if exclude_seen else []

        recommendations = self.model.recommend(
            item_seq=history_indices,
            top_k=top_k,
            exclude_items=exclude_items
        )

        results = []
        for idx, score in recommendations:
            item_id = self._to_item_id(idx)
            if item_id:
                results.append({
                    "id": item_id,
                    "score": score,
                    "rec_source": "sasrec_history",
                    "history_length": len(history)
                })

        return results

    def predict_next_item(
        self,
        user_id: str,
        candidate_items: List[str]
    ) -> List[Tuple[str, float]]:
        """
        Predict the probability of next item being from candidate list.

        Args:
            user_id: User identifier
            candidate_items: List of candidate video IDs

        Returns:
            List of (video_id, probability) tuples sorted by probability
        """
        if not self.model:
            return []

        session_items = self.get_session(user_id)

        if len(session_items) < self.min_session_items:
            return []

        # Get predictions for candidates
        candidate_scores = []

        for video_id in candidate_items:
            idx = self._to_idx(video_id)
            if idx is None:
                idx = hash(video_id) % (10**6)

            # Prepare input
            padded_seq = session_items[-self.model.max_len:]
            padded_seq = padded_seq + [0] * (self.model.max_len - len(padded_seq))

            with torch.no_grad():
                import torch
                item_tensor = torch.tensor([padded_seq], dtype=torch.long).to(next(self.model.parameters()).device)
                score = self.model.predict(item_tensor, item_id=idx)
                prob = float(torch.sigmoid(score).cpu().numpy()[0])
                candidate_scores.append((video_id, prob))

        # Sort by probability
        candidate_scores.sort(key=lambda x: x[1], reverse=True)
        return candidate_scores

    def get_session_embedding(
        self,
        user_id: str
    ) -> Optional[np.ndarray]:
        """
        Get the embedding representation of the user's current session.

        Args:
            user_id: User identifier

        Returns:
            Session embedding vector or None
        """
        if not self.model:
            return None

        session_items = self.get_session(user_id)

        if len(session_items) < self.min_session_items:
            return None

        # Prepare input
        padded_seq = session_items[-self.model.max_len:]
        padded_seq = padded_seq + [0] * (self.model.max_len - len(padded_seq))

        with torch.no_grad():
            import torch
            item_tensor = torch.tensor([padded_seq], dtype=torch.long).to(next(self.model.parameters()).device)
            embedding = self.model.get_sequence_embedding(item_tensor)
            return embedding.cpu().numpy()[0]

    def explain_recommendation(
        self,
        user_id: str,
        video_id: str
    ) -> Dict[str, Any]:
        """
        Generate explanation for a recommendation based on session patterns.

        Args:
            user_id: User identifier
            video_id: Recommended video ID

        Returns:
            Explanation dictionary
        """
        session_items = self.get_session(user_id)

        if len(session_items) < self.min_session_items:
            return {
                "reason": "based on your viewing patterns",
                "confidence": "low",
                "session_items": len(session_items)
            }

        # Find similar patterns in session
        target_idx = self._to_idx(video_id)

        explanation = {
            "reason": "based on your recent viewing",
            "confidence": "medium" if len(session_items) >= 10 else "low",
            "session_length": len(session_items),
            "pattern": "sequential"
        }

        # Add context about recent items
        recent_items = session_items[-5:]
        recent_video_ids = []
        for idx in recent_items:
            vid = self._to_item_id(idx)
            if vid:
                recent_video_ids.append(vid)

        explanation["recent_context"] = recent_video_ids

        return explanation

    def get_statistics(self) -> Dict[str, Any]:
        """Get session statistics."""
        active_sessions = len(self._user_sessions)
        avg_session_length = 0

        if active_sessions > 0:
            total_items = sum(len(session) for session in self._user_sessions.values())
            avg_session_length = total_items / active_sessions

        return {
            "active_sessions": active_sessions,
            "avg_session_length": avg_session_length,
            "max_session_items": self.max_session_items
        }


class SequentialRecommender:
    """
    Sequential recommendation service for long-term user history.

    Unlike SessionBasedRecommender which focuses on short sessions,
    this handles full user history for long-term preference modeling.
    """

    def __init__(
        self,
        model: Optional[SASRecModel] = None,
        interaction_store: Optional[InteractionStore] = None,
        history_length: int = 50
    ):
        """
        Initialize sequential recommender.

        Args:
            model: Trained SASRec model
            interaction_store: Interaction data store
            history_length: Number of historical items to use
        """
        self.model = model
        self.interaction_store = interaction_store
        self.history_length = history_length

        # Item ID mapping
        self._item_to_idx: Dict[str, int] = {}
        self._idx_to_item: Dict[int, str] = {}

        logger.info("SequentialRecommender initialized")

    def set_item_mapping(
        self,
        item_to_idx: Dict[str, int],
        idx_to_item: Dict[int, str]
    ):
        """Set item ID mappings."""
        self._item_to_idx = item_to_idx
        self._idx_to_item = idx_to_item

    def _to_idx(self, item_id: str) -> Optional[int]:
        """Convert item ID to index."""
        return self._item_to_idx.get(item_id)

    def _to_item_id(self, idx: int) -> Optional[str]:
        """Convert index to item ID."""
        return self._idx_to_item.get(idx)

    def get_user_history(
        self,
        user_id: str,
        limit: Optional[int] = None
    ) -> List[int]:
        """
        Get user's interaction history.

        Args:
            user_id: User identifier
            limit: Maximum number of items to return

        Returns:
            List of item indices in chronological order
        """
        if not self.interaction_store:
            return []

        limit = limit or self.history_length
        interactions = self.interaction_store.get_user_interactions(
            user_id=user_id,
            limit=limit * 2,  # Get more to filter positive
            min_rating=0.1
        )

        # Convert to indices
        history_indices = []
        for interaction in interactions:
            idx = self._to_idx(interaction.video_id)
            if idx is not None:
                history_indices.append(idx)

        return history_indices[-limit:]

    def recommend(
        self,
        user_id: str,
        top_k: int = 100,
        exclude_seen: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate sequential recommendations based on user history.

        Args:
            user_id: User identifier
            top_k: Number of recommendations
            exclude_seen: Whether to exclude seen items

        Returns:
            List of recommended items with scores
        """
        if not self.model:
            logger.warning("No SASRec model available")
            return []

        history = self.get_user_history(user_id)

        if len(history) < 3:
            logger.debug(f"Insufficient history for user {user_id}: {len(history)} items")
            return []

        exclude_items = history if exclude_seen else []

        recommendations = self.model.recommend(
            item_seq=history,
            top_k=top_k,
            exclude_items=exclude_items
        )

        results = []
        for idx, score in recommendations:
            item_id = self._to_item_id(idx)
            if item_id:
                results.append({
                    "id": item_id,
                    "score": score,
                    "rec_source": "sasrec_sequential",
                    "history_length": len(history)
                })

        logger.info(f"Generated {len(results)} sequential recommendations for user {user_id}")
        return results


def create_session_recommender(**kwargs) -> SessionBasedRecommender:
    """Factory function to create SessionBasedRecommender."""
    return SessionBasedRecommender(**kwargs)


def create_sequential_recommender(**kwargs) -> SequentialRecommender:
    """Factory function to create SequentialRecommender."""
    return SequentialRecommender(**kwargs)
