"""Collaborative filtering recommendation algorithms.

This module provides item-based and user-based collaborative filtering
implementations for generating recommendations from interaction data.
"""
from typing import List, Dict, Any, Optional, Set
from collections import defaultdict
import heapq

from .interaction_store import InteractionStore, UserInteraction
from .similarity_computer import SimilarityComputer
from ..utils.vector_db import VectorDBClient
from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ItemBasedCF:
    """
    Item-based collaborative filtering recommender.

    Generates recommendations by finding items similar to those the user
    has previously interacted with positively.
    """

    def __init__(
        self,
        interaction_store: Optional[InteractionStore] = None,
        similarity_computer: Optional[SimilarityComputer] = None,
        vector_db: Optional[VectorDBClient] = None,
        min_rating: float = 0.3
    ):
        """
        Initialize item-based CF recommender.

        Args:
            interaction_store: Interaction data store
            similarity_computer: Similarity computation utility
            vector_db: Vector database for content-based fallback
            min_rating: Minimum rating to consider as positive interaction
        """
        self.interaction_store = interaction_store
        self.similarity_computer = similarity_computer
        self.vector_db = vector_db
        self.min_rating = min_rating

    def get_candidates(
        self,
        user_id: str,
        limit: int = 100,
        exclude_seen: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate candidate recommendations using item-based CF.

        Args:
            user_id: User identifier
            limit: Maximum number of candidates to return
            exclude_seen: Whether to exclude items the user has already seen

        Returns:
            List of candidate items with scores
        """
        if not self.interaction_store:
            logger.warning("No interaction store available")
            return []

        # Get user's positive interactions
        user_interactions = self.interaction_store.get_user_interactions(
            user_id=user_id,
            limit=1000,
            min_rating=self.min_rating
        )

        if not user_interactions:
            logger.debug(f"No positive interactions found for user {user_id}")
            return []

        # Get items the user has already seen
        seen_items = set()
        if exclude_seen:
            all_interactions = self.interaction_store.get_user_interactions(
                user_id=user_id,
                limit=1000
            )
            seen_items = set(i.video_id for i in all_interactions)

        # Score candidates based on similar items
        candidate_scores: Dict[str, float] = defaultdict(float)
        candidate_weights: Dict[str, float] = defaultdict(float)

        for interaction in user_interactions:
            source_item = interaction.video_id
            user_rating = interaction.rating_score or 0.5

            # Get similar items
            similar_items = self._get_similar_items(source_item)

            for sim_item in similar_items:
                item_id = sim_item["video_id"]
                similarity = sim_item["similarity"]

                # Skip if already seen
                if exclude_seen and item_id in seen_items:
                    continue

                # Weight by both similarity and user's rating of source item
                weighted_score = similarity * user_rating
                candidate_scores[item_id] += weighted_score
                candidate_weights[item_id] += similarity

        # Normalize scores
        candidates = []
        for item_id, total_score in candidate_scores.items():
            # Average by number of similar items that contributed
            avg_score = total_score / candidate_weights.get(item_id, 1)

            candidates.append({
                "id": item_id,
                "score": avg_score,
                "cf_source": "item_based"
            })

        # Sort by score and return top candidates
        candidates.sort(key=lambda x: x["score"], reverse=True)
        result = candidates[:limit]

        logger.info(f"Generated {len(result)} item-based CF candidates for user {user_id}")
        return result

    def _get_similar_items(
        self,
        video_id: str,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Get similar items for a video.

        Args:
            video_id: Video identifier
            limit: Maximum similar items

        Returns:
            List of similar items with similarity scores
        """
        # Check precomputed similarities
        if self.similarity_computer:
            return self.similarity_computer.get_similar_items(video_id, limit)

        # Fallback: use content-based similarity
        if self.vector_db:
            video = self.vector_db.get_video(video_id)
            if video and hasattr(video, 'vector'):
                import numpy as np
                query_vector = np.array(video.vector)
                results = self.vector_db.search_similar_videos(
                    query_vector=query_vector,
                    limit=limit,
                    score_threshold=0.3
                )
                return [
                    {
                        "video_id": r.id,
                        "similarity": r.score,
                        "co_watch_count": 0
                    }
                    for r in results
                    if r.id != video_id
                ]

        return []

    def explain_recommendation(
        self,
        user_id: str,
        video_id: str
    ) -> List[str]:
        """
        Generate explanation for why a video was recommended.

        Args:
            user_id: User identifier
            video_id: Recommended video identifier

        Returns:
            List of explanation strings
        """
        if not self.interaction_store:
            return ["Recommended based on similar content"]

        # Get user's positive interactions
        user_interactions = self.interaction_store.get_user_interactions(
            user_id=user_id,
            limit=100,
            min_rating=self.min_rating
        )

        explanations = []

        # Find which items contributed to this recommendation
        for interaction in user_interactions[:5]:  # Check top 5 rated
            source_item = interaction.video_id
            similar_items = self._get_similar_items(source_item, limit=20)

            for sim in similar_items:
                if sim["video_id"] == video_id:
                    source_video = self.vector_db.get_video(source_item) if self.vector_db else None
                    if source_video and source_video.payload:
                        title = source_video.payload.get("title", source_item)
                    else:
                        title = source_item

                    explanations.append(f"Similar to '{title}' which you watched")
                    break

            if explanations:
                break

        return explanations if explanations else ["Recommended based on your viewing history"]


class UserBasedCF:
    """
    User-based collaborative filtering recommender.

    Generates recommendations by finding users with similar tastes
    and recommending items they liked.
    """

    def __init__(
        self,
        interaction_store: Optional[InteractionStore] = None,
        min_rating: float = 0.3,
        similarity_computer: Optional[SimilarityComputer] = None,
        max_similar_users: int = 50,
    ):
        """
        Initialize user-based CF recommender.

        Args:
            interaction_store: Interaction data store
            min_rating: Minimum rating to consider as positive interaction
            similarity_computer: Similarity computer for precomputed user neighbors
            max_similar_users: Maximum similar users to consider
        """
        self.interaction_store = interaction_store
        self.min_rating = min_rating
        self.similarity_computer = similarity_computer
        self.max_similar_users = max_similar_users

    def get_candidates(
        self,
        user_id: str,
        limit: int = 100,
        exclude_seen: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate candidate recommendations using user-based CF.

        Args:
            user_id: User identifier
            limit: Maximum number of candidates to return
            exclude_seen: Whether to exclude items the user has already seen

        Returns:
            List of candidate items with scores
        """
        if not self.interaction_store:
            logger.warning("No interaction store available")
            return []

        # Get user's positive interactions
        user_interactions = self.interaction_store.get_user_interactions(
            user_id=user_id,
            limit=1000,
            min_rating=self.min_rating
        )

        if not user_interactions:
            logger.debug(f"No positive interactions found for user {user_id}")
            return []

        # Get seen items
        seen_items = set()
        if exclude_seen:
            seen_items = set(i.video_id for i in user_interactions)

        # Get user's liked items
        user_items = {i.video_id: i.rating_score for i in user_interactions}

        # Find similar users
        similar_users = self._find_similar_users(user_id, user_items)

        if not similar_users:
            logger.debug(f"No similar users found for {user_id}")
            return []

        # Score candidates based on similar users' preferences
        candidate_scores: Dict[str, float] = defaultdict(float)
        candidate_weights: Dict[str, float] = defaultdict(float)

        for similar_user in similar_users:
            sim_user_id = similar_user["user_id"]
            similarity = similar_user["similarity"]

            # Get this user's positive interactions
            sim_interactions = self.interaction_store.get_user_interactions(
                user_id=sim_user_id,
                limit=1000,
                min_rating=self.min_rating
            )

            for interaction in sim_interactions:
                item_id = interaction.video_id

                # Skip if already seen
                if exclude_seen and item_id in seen_items:
                    continue

                rating = interaction.rating_score or 0.5

                # Weight by similarity and rating
                weighted_score = similarity * rating
                candidate_scores[item_id] += weighted_score
                candidate_weights[item_id] += similarity

        # Convert to list
        candidates = []
        for item_id, total_score in candidate_scores.items():
            avg_score = total_score / candidate_weights.get(item_id, 1)

            candidates.append({
                "id": item_id,
                "score": avg_score,
                "cf_source": "user_based"
            })

        # Sort and return
        candidates.sort(key=lambda x: x["score"], reverse=True)
        result = candidates[:limit]

        logger.info(f"Generated {len(result)} user-based CF candidates for user {user_id}")
        return result

    def _find_similar_users(
        self,
        user_id: str,
        user_items: Dict[str, float]
    ) -> List[Dict[str, Any]]:
        """
        Find users similar to the given user.

        Args:
            user_id: User identifier
            user_items: Dictionary of item_id to rating for the user

        Returns:
            List of similar users with similarity scores
        """
        if not self.interaction_store:
            return []

        # Fast path: use precomputed user similarities when available.
        if self.similarity_computer:
            precomputed = self.similarity_computer.get_similar_users(
                user_id=user_id,
                limit=self.max_similar_users
            )
            if precomputed:
                return precomputed

        # Get all users
        all_user_ids = self.interaction_store.get_all_user_ids(limit=10000)

        similar_users = []

        for other_user_id in all_user_ids:
            if other_user_id == user_id:
                continue

            # Get other user's interactions
            other_interactions = self.interaction_store.get_user_interactions(
                user_id=other_user_id,
                limit=1000,
                min_rating=self.min_rating
            )

            if not other_interactions:
                continue

            other_items = {i.video_id: i.rating_score for i in other_interactions}

            # Compute Jaccard similarity
            similarity = self._user_similarity(user_items, other_items)

            if similarity > 0.1:  # Minimum similarity threshold
                common_items = set(user_items.keys()) & set(other_items.keys())
                similar_users.append({
                    "user_id": other_user_id,
                    "similarity": similarity,
                    "common_items": len(common_items)
                })

        # Sort by similarity
        similar_users.sort(key=lambda x: x["similarity"], reverse=True)

        # Return top similar users
        return similar_users[: self.max_similar_users]

    def _user_similarity(
        self,
        items1: Dict[str, float],
        items2: Dict[str, float]
    ) -> float:
        """
        Compute similarity between two users based on their item preferences.

        Args:
            items1: First user's items
            items2: Second user's items

        Returns:
            Similarity score (0-1)
        """
        set1 = set(items1.keys())
        set2 = set(items2.keys())

        intersection = len(set1 & set2)
        union = len(set1 | set2)

        if union == 0:
            return 0.0

        return intersection / union


def create_item_based_cf(**kwargs) -> ItemBasedCF:
    """Factory function to create ItemBasedCF instance."""
    return ItemBasedCF(**kwargs)


def create_user_based_cf(**kwargs) -> UserBasedCF:
    """Factory function to create UserBasedCF instance."""
    return UserBasedCF(**kwargs)
