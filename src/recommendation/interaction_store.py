"""Interaction data store for collaborative filtering.

This module provides functionality for storing and retrieving user interaction data,
which is the foundation for collaborative filtering recommendations.
"""
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import numpy as np

from ..utils.vector_db import VectorDBClient
from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class InteractionType(Enum):
    """Types of user interactions."""
    VIEW = "view"
    LIKE = "like"
    SHARE = "share"
    COMMENT = "comment"
    CLICK = "click"
    SKIP = "skip"
    COMPLETE = "complete"


@dataclass
class UserInteraction:
    """User interaction with a video."""
    user_id: str
    video_id: str
    interaction_type: str
    watch_duration: float = 0.0  # seconds watched
    completion_rate: float = 0.0  # 0-1, fraction of video watched
    liked: bool = False
    shared: bool = False
    clicked: bool = False
    skipped: bool = False
    watched_at: Optional[str] = None
    rating_score: Optional[float] = None

    def __post_init__(self):
        """Set default values after initialization."""
        if self.watched_at is None:
            self.watched_at = datetime.now(timezone.utc).isoformat()

        if self.rating_score is None:
            self.rating_score = self._compute_rating_score()

    def _compute_rating_score(self) -> float:
        """
        Compute a rating score from implicit feedback signals.

        Combines multiple signals into a single score:
        - Completion rate (most important)
        - Like signal
        - Share signal
        - Watch duration relative to video length

        Returns:
            Float between 0 and 1
        """
        score = 0.0

        # Completion rate is the strongest signal
        score += self.completion_rate * 0.5

        # Like signal
        if self.liked:
            score += 0.3

        # Share signal (stronger than like)
        if self.shared:
            score += 0.2

        # Click signal
        if self.clicked:
            score += 0.1

        # Skip penalty
        if self.skipped:
            score -= 0.2

        # Watch duration bonus (normalized assuming 5 min = 1.0)
        duration_score = min(self.watch_duration / 300.0, 1.0) * 0.1
        score += duration_score

        return max(0.0, min(1.0, score))

    def to_payload(self) -> Dict[str, Any]:
        """Convert to Qdrant payload format."""
        return {
            "user_id": str(self.user_id),
            "video_id": str(self.video_id),
            "interaction_type": self.interaction_type,
            "watch_duration": self.watch_duration,
            "completion_rate": self.completion_rate,
            "liked": self.liked,
            "shared": self.shared,
            "clicked": self.clicked,
            "skipped": self.skipped,
            "watched_at": self.watched_at,
            "rating_score": self.rating_score if self.rating_score is not None else 0.0
        }

    @classmethod
    def from_payload(cls, payload: Dict[str, Any]) -> "UserInteraction":
        """Create from Qdrant payload format."""
        return cls(
            user_id=str(payload.get("user_id", "")),
            video_id=str(payload.get("video_id", "")),
            interaction_type=payload.get("interaction_type", "view"),
            watch_duration=payload.get("watch_duration", 0.0),
            completion_rate=payload.get("completion_rate", 0.0),
            liked=payload.get("liked", False),
            shared=payload.get("shared", False),
            clicked=payload.get("clicked", False),
            skipped=payload.get("skipped", False),
            watched_at=payload.get("watched_at"),
            rating_score=payload.get("rating_score")
        )


class InteractionStore:
    """
    Store for managing user interaction data.

    Provides CRUD operations for interactions stored in Qdrant.
    """

    # Collection names
    USER_INTERACTIONS_COLLECTION = "user_interactions"
    ITEM_SIMILARITIES_COLLECTION = "item_similarities"
    USER_SIMILARITIES_COLLECTION = "user_similarities"

    def __init__(self, vector_db: Optional[VectorDBClient] = None):
        """
        Initialize interaction store.

        Args:
            vector_db: Vector database client
        """
        self.vector_db = vector_db or VectorDBClient()

    def ensure_collections(self):
        """Create interaction collections if they don't exist."""
        from qdrant_client.models import VectorParams, Distance

        # User interactions collection (payload-only, no vectors needed)
        if not self.vector_db.client.collection_exists(self.USER_INTERACTIONS_COLLECTION):
            self.vector_db.client.create_collection(
                collection_name=self.USER_INTERACTIONS_COLLECTION,
                vectors_config=VectorParams(
                    size=config.embedding_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created collection: {self.USER_INTERACTIONS_COLLECTION}")

        # Item similarities collection
        if not self.vector_db.client.collection_exists(self.ITEM_SIMILARITIES_COLLECTION):
            self.vector_db.client.create_collection(
                collection_name=self.ITEM_SIMILARITIES_COLLECTION,
                vectors_config=VectorParams(
                    size=config.embedding_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created collection: {self.ITEM_SIMILARITIES_COLLECTION}")

        # User similarities collection
        if not self.vector_db.client.collection_exists(self.USER_SIMILARITIES_COLLECTION):
            self.vector_db.client.create_collection(
                collection_name=self.USER_SIMILARITIES_COLLECTION,
                vectors_config=VectorParams(
                    size=config.embedding_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created collection: {self.USER_SIMILARITIES_COLLECTION}")

    def store_interaction(self, interaction: UserInteraction) -> bool:
        """
        Store a user interaction.

        Args:
            interaction: User interaction to store

        Returns:
            True if successful
        """
        try:
            # Create a unique point ID
            external_id = f"{interaction.user_id}_{interaction.video_id}_{interaction.watched_at}"
            point_id = self.vector_db.to_point_id(external_id)

            # Use a small random vector since we mainly use payload
            import random
            vector = [random.random() for _ in range(config.embedding_dim)]

            from qdrant_client.models import PointStruct
            self.vector_db.client.upsert(
                collection_name=self.USER_INTERACTIONS_COLLECTION,
                points=[
                    PointStruct(
                        id=point_id,
                        vector=vector,
                        payload=interaction.to_payload()
                    )
                ]
            )
            logger.debug(f"Stored interaction: {point_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to store interaction: {e}")
            return False

    def store_interactions_batch(self, interactions: List[UserInteraction]) -> int:
        """
        Store multiple interactions in batch.

        Args:
            interactions: List of interactions to store

        Returns:
            Number of interactions stored successfully
        """
        try:
            import random
            from qdrant_client.models import PointStruct

            points = []
            for interaction in interactions:
                external_id = f"{interaction.user_id}_{interaction.video_id}_{interaction.watched_at}"
                point_id = self.vector_db.to_point_id(external_id)
                vector = [random.random() for _ in range(config.embedding_dim)]
                points.append(PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=interaction.to_payload()
                ))

            self.vector_db.client.upsert(
                collection_name=self.USER_INTERACTIONS_COLLECTION,
                points=points
            )
            logger.info(f"Stored {len(interactions)} interactions in batch")
            return len(interactions)
        except Exception as e:
            logger.error(f"Failed to store batch interactions: {e}")
            return 0

    def get_user_interactions(
        self,
        user_id: str,
        limit: int = 1000,
        min_rating: Optional[float] = None
    ) -> List[UserInteraction]:
        """
        Get all interactions for a user.

        Args:
            user_id: User identifier
            limit: Maximum number of interactions to return
            min_rating: Minimum rating score to include

        Returns:
            List of user interactions
        """
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            conditions = [FieldCondition(key="user_id", match=MatchValue(value=user_id))]

            if min_rating is not None:
                from qdrant_client.models import Range
                conditions.append(
                    FieldCondition(key="rating_score", range=Range(gte=min_rating))
                )

            results, _ = self.vector_db.client.scroll(
                collection_name=self.USER_INTERACTIONS_COLLECTION,
                scroll_filter=Filter(must=conditions),
                limit=limit,
                with_payload=True,
                with_vectors=False
            )

            interactions = []
            for r in results:
                if r.payload:
                    interactions.append(UserInteraction.from_payload(r.payload))
            logger.debug(f"Retrieved {len(interactions)} interactions for user {user_id}")
            return interactions

        except Exception as e:
            logger.error(f"Failed to get user interactions: {e}")
            return []

    def get_item_interactions(
        self,
        video_id: str,
        limit: int = 1000
    ) -> List[UserInteraction]:
        """
        Get all interactions for a video.

        Args:
            video_id: Video identifier
            limit: Maximum number of interactions to return

        Returns:
            List of interactions for the video
        """
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            video_key = str(video_id)

            results, _ = self.vector_db.client.scroll(
                collection_name=self.USER_INTERACTIONS_COLLECTION,
                scroll_filter=Filter(
                    must=[FieldCondition(key="video_id", match=MatchValue(value=video_key))]
                ),
                limit=limit,
                with_payload=True,
                with_vectors=False
            )

            interactions = []
            for r in results:
                if r.payload:
                    interactions.append(UserInteraction.from_payload(r.payload))
            logger.debug(f"Retrieved {len(interactions)} interactions for video {video_key}")
            return interactions

        except Exception as e:
            logger.error(f"Failed to get item interactions: {e}")
            return []

    def get_user_item_interaction(
        self,
        user_id: str,
        video_id: str
    ) -> Optional[UserInteraction]:
        """
        Get a specific user-item interaction.

        Args:
            user_id: User identifier
            video_id: Video identifier

        Returns:
            User interaction if found, None otherwise
        """
        interactions = self.get_user_interactions(user_id, limit=1000)
        target_video_id = str(video_id)

        for interaction in interactions:
            if str(interaction.video_id) == target_video_id:
                return interaction

        return None

    def get_interaction_count(
        self,
        user_id: Optional[str] = None,
        video_id: Optional[str] = None
    ) -> int:
        """
        Get count of interactions matching criteria.

        Args:
            user_id: Optional user filter
            video_id: Optional video filter

        Returns:
            Count of matching interactions
        """
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            conditions = []
            if user_id:
                conditions.append(FieldCondition(key="user_id", match=MatchValue(value=user_id)))
            if video_id:
                conditions.append(FieldCondition(key="video_id", match=MatchValue(value=video_id)))

            info = self.vector_db.client.get_collection(self.USER_INTERACTIONS_COLLECTION)
            if conditions:
                # Count by full scroll pagination.
                count = 0
                offset = None
                while True:
                    results, offset = self.vector_db.client.scroll(
                        collection_name=self.USER_INTERACTIONS_COLLECTION,
                        scroll_filter=Filter(must=conditions),
                        limit=1000,
                        offset=offset,
                        with_payload=False,
                        with_vectors=False
                    )
                    count += len(results)
                    if offset is None:
                        break
                return count
            else:
                return info.points_count if info.points_count else 0

        except Exception as e:
            logger.error(f"Failed to get interaction count: {e}")
            return 0

    def get_top_rated_items(
        self,
        user_id: str,
        limit: int = 50
    ) -> List[Tuple[str, float]]:
        """
        Get user's top rated items.

        Args:
            user_id: User identifier
            limit: Maximum number of items to return

        Returns:
            List of (video_id, rating_score) tuples sorted by rating
        """
        interactions = self.get_user_interactions(user_id, limit=limit, min_rating=0.1)

        # Sort by rating score
        sorted_interactions = sorted(
            interactions,
            key=lambda x: x.rating_score if x.rating_score else 0,
            reverse=True
        )

        result = []
        for i in sorted_interactions[:limit]:
            rating = i.rating_score if i.rating_score is not None else 0.0
            result.append((i.video_id, rating))

        return result

    def get_item_rating_stats(
        self,
        video_id: str
    ) -> Dict[str, float]:
        """
        Get rating statistics for an item.

        Args:
            video_id: Video identifier

        Returns:
            Dictionary with rating statistics
        """
        interactions = self.get_item_interactions(video_id)

        if not interactions:
            return {
                "count": 0.0,
                "avg_rating": 0.0,
                "max_rating": 0.0,
                "min_rating": 0.0,
                "total_completions": 0.0,
                "completion_rate": 0.0
            }

        ratings = [float(i.rating_score) for i in interactions if i.rating_score is not None]
        completions = [i for i in interactions if i.completion_rate > 0.8]

        return {
            "count": float(len(interactions)),
            "avg_rating": float(np.mean(ratings)) if ratings else 0.0,
            "max_rating": float(np.max(ratings)) if ratings else 0.0,
            "min_rating": float(np.min(ratings)) if ratings else 0.0,
            "total_completions": float(len(completions)),
            "completion_rate": float(len(completions)) / float(len(interactions)) if interactions else 0.0
        }

    def delete_user_interactions(self, user_id: str) -> bool:
        """
        Delete all interactions for a user.

        Args:
            user_id: User identifier

        Returns:
            True if successful
        """
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            self.vector_db.client.delete(
                collection_name=self.USER_INTERACTIONS_COLLECTION,
                points_selector=Filter(
                    must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
                )
            )
            logger.info(f"Deleted all interactions for user {user_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete user interactions: {e}")
            return False

    def get_all_user_ids(self, limit: int = 10000) -> List[str]:
        """
        Get all unique user IDs with interactions.

        Args:
            limit: Maximum users to return

        Returns:
            List of unique user IDs
        """
        try:
            results, _ = self.vector_db.client.scroll(
                collection_name=self.USER_INTERACTIONS_COLLECTION,
                limit=limit,
                with_payload=True,
                with_vectors=False
            )

            user_ids = set()
            for r in results:
                if r.payload and "user_id" in r.payload:
                    user_ids.add(r.payload["user_id"])

            return list(user_ids)

        except Exception as e:
            logger.error(f"Failed to get all user IDs: {e}")
            return []

    def get_all_video_ids(self, limit: int = 10000) -> List[str]:
        """
        Get all unique video IDs with interactions.

        Args:
            limit: Maximum videos to return

        Returns:
            List of unique video IDs
        """
        try:
            results, _ = self.vector_db.client.scroll(
                collection_name=self.USER_INTERACTIONS_COLLECTION,
                limit=limit,
                with_payload=True,
                with_vectors=False
            )

            video_ids = set()
            for r in results:
                if r.payload and "video_id" in r.payload:
                    video_ids.add(r.payload["video_id"])

            return list(video_ids)

        except Exception as e:
            logger.error(f"Failed to get all video IDs: {e}")
            return []

    def store_item_similarity(
        self,
        video_id: str,
        similar_items: List[Dict[str, Any]],
        watchers_count: int
    ) -> bool:
        """
        Store precomputed item similarities.

        Args:
            video_id: Video identifier
            similar_items: List of similar items with similarity scores
            watchers_count: Number of users who watched this video

        Returns:
            True if successful
        """
        try:
            import random
            from qdrant_client.models import PointStruct

            vector = [random.random() for _ in range(config.embedding_dim)]

            payload = {
                "video_id": video_id,
                "similar_items": similar_items,
                "watchers_count": watchers_count,
                "last_updated": datetime.now(timezone.utc).isoformat()
            }

            self.vector_db.client.upsert(
                collection_name=self.ITEM_SIMILARITIES_COLLECTION,
                points=[
                    PointStruct(
                        id=self.vector_db.to_point_id(video_id),
                        vector=vector,
                        payload=payload
                    )
                ]
            )
            logger.debug(f"Stored similarities for video {video_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to store item similarity: {e}")
            return False

    def get_item_similarity(
        self,
        video_id: str
    ) -> Optional[Dict[str, Any]]:
        """
        Get precomputed item similarities.

        Args:
            video_id: Video identifier

        Returns:
            Similarity data if found
        """
        try:
            results = self.vector_db.client.retrieve(
                collection_name=self.ITEM_SIMILARITIES_COLLECTION,
                ids=[self.vector_db.to_point_id(video_id)],
                with_payload=True,
                with_vectors=False
            )

            if results and results[0].payload:
                return dict(results[0].payload)

            return None

        except Exception as e:
            logger.error(f"Failed to get item similarity: {e}")
            return None

    def store_user_similarity(
        self,
        user_id: str,
        similar_users: List[Dict[str, Any]],
        liked_items_count: int
    ) -> bool:
        """
        Store precomputed user similarities.

        Args:
            user_id: User identifier
            similar_users: List of similar users with similarity scores
            liked_items_count: Number of positive items for this user

        Returns:
            True if successful
        """
        try:
            import random
            from qdrant_client.models import PointStruct

            vector = [random.random() for _ in range(config.embedding_dim)]

            payload = {
                "user_id": user_id,
                "similar_users": similar_users,
                "liked_items_count": liked_items_count,
                "last_updated": datetime.now(timezone.utc).isoformat()
            }

            self.vector_db.client.upsert(
                collection_name=self.USER_SIMILARITIES_COLLECTION,
                points=[
                    PointStruct(
                        id=self.vector_db.to_point_id(user_id),
                        vector=vector,
                        payload=payload
                    )
                ]
            )
            logger.debug(f"Stored similarities for user {user_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to store user similarity: {e}")
            return False

    def get_user_similarity(
        self,
        user_id: str
    ) -> Optional[Dict[str, Any]]:
        """
        Get precomputed user similarities.

        Args:
            user_id: User identifier

        Returns:
            Similarity data if found
        """
        try:
            results = self.vector_db.client.retrieve(
                collection_name=self.USER_SIMILARITIES_COLLECTION,
                ids=[self.vector_db.to_point_id(user_id)],
                with_payload=True,
                with_vectors=False
            )

            if results and results[0].payload:
                return dict(results[0].payload)

            return None

        except Exception as e:
            logger.error(f"Failed to get user similarity: {e}")
            return None


def create_interaction_store(**kwargs) -> InteractionStore:
    """Factory function to create InteractionStore instance."""
    return InteractionStore(**kwargs)
