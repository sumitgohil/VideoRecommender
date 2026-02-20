"""Similarity computation for collaborative filtering.

This module provides utilities for computing item-item and user-user similarities
based on interaction data, using co-occurrence and Jaccard similarity metrics.
"""
from typing import List, Dict, Any, Optional, Tuple, Set
from collections import defaultdict
import numpy as np
from itertools import combinations

from .interaction_store import InteractionStore, UserInteraction
from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class SimilarityComputer:
    """
    Compute similarities between items and users based on interaction data.

    Uses co-occurrence counting and Jaccard similarity for efficient computation.
    """

    def __init__(
        self,
        interaction_store: Optional[InteractionStore] = None,
        min_co_occurrences: int = None,
        similarity_top_k: int = None
    ):
        """
        Initialize similarity computer.

        Args:
            interaction_store: Interaction data store
            min_co_occurrences: Minimum co-occurrences for similarity
            similarity_top_k: Top K similar items to store
        """
        self.interaction_store = interaction_store
        self.min_co_occurrences = min_co_occurrences or config.min_co_occurrences
        self.similarity_top_k = similarity_top_k or config.similarity_top_k

    def build_co_occurrence_matrix(
        self,
        interactions: List[UserInteraction]
    ) -> Dict[Tuple[str, str], int]:
        """
        Build co-occurrence matrix from user interactions.

        Counts how many users interacted with each pair of items.

        Args:
            interactions: List of user interactions

        Returns:
            Dictionary mapping (item1, item2) to co-occurrence count
        """
        # Group items by user
        user_items: Dict[str, Set[str]] = defaultdict(set)

        for interaction in interactions:
            if self._counts_for_similarity(interaction):
                user_items[interaction.user_id].add(interaction.video_id)

        # Count co-occurrences
        co_occurrences: Dict[Tuple[str, str], int] = defaultdict(int)

        for user_id, items in user_items.items():
            # For each pair of items the user interacted with
            for item1, item2 in combinations(sorted(items), 2):
                co_occurrences[(item1, item2)] += 1
                co_occurrences[(item2, item1)] += 1  # Symmetric

        logger.info(f"Built co-occurrence matrix with {len(co_occurrences)} pairs")
        return co_occurrences

    def compute_jaccard_similarity(
        self,
        item1_viewers: Set[str],
        item2_viewers: Set[str],
        co_occurrence_count: int
    ) -> float:
        """
        Compute Jaccard similarity between two items.

        J(A, B) = |A ∩ B| / |A ∪ B|

        Args:
            item1_viewers: Set of users who viewed item1
            item2_viewers: Set of users who viewed item2
            co_occurrence_count: Number of users who viewed both

        Returns:
            Jaccard similarity score (0-1)
        """
        union_size = len(item1_viewers) + len(item2_viewers) - co_occurrence_count

        if union_size == 0:
            return 0.0

        return co_occurrence_count / union_size

    def compute_item_similarities(
        self,
        video_id: Optional[str] = None,
        limit: Optional[int] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Compute item-item similarities for all or specific videos.

        Args:
            video_id: Specific video ID (None for all)
            limit: Maximum number of similar items to return per item

        Returns:
            Dictionary mapping video_id to list of similar items
        """
        limit = limit or self.similarity_top_k

        # Get all interactions
        if video_id:
            # Get interactions for similar items (co-viewed items)
            interactions = self._get_cowatch_interactions(video_id)
        else:
            # Get all interactions for batch computation
            interactions = self._get_all_interactions()

        if not interactions:
            logger.warning("No interactions found for similarity computation")
            return {}

        # Build co-occurrence matrix
        co_occurrences = self.build_co_occurrence_matrix(interactions)

        # Build viewer sets for each item
        item_viewers: Dict[str, Set[str]] = defaultdict(set)
        for interaction in interactions:
            if self._counts_for_similarity(interaction):
                item_viewers[interaction.video_id].add(interaction.user_id)

        # Compute similarities
        similarities: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        for (item1, item2), co_count in co_occurrences.items():
            if co_count < self.min_co_occurrences:
                continue

            viewers1 = item_viewers.get(item1, set())
            viewers2 = item_viewers.get(item2, set())

            similarity = self.compute_jaccard_similarity(
                viewers1, viewers2, co_count
            )

            if similarity > 0:
                similarities[item1].append({
                    "video_id": item2,
                    "similarity": similarity,
                    "co_watch_count": co_count
                })

        # Sort and limit results
        for item in similarities:
            similarities[item].sort(key=lambda x: x["similarity"], reverse=True)
            similarities[item] = similarities[item][:limit]

        # Filter to specific video if requested
        if video_id:
            return {video_id: similarities.get(video_id, [])}

        logger.info(f"Computed similarities for {len(similarities)} items")
        return similarities

    def _get_all_interactions(self) -> List[UserInteraction]:
        """Get all interactions from the store."""
        if not self.interaction_store:
            return []

        all_interactions = []
        user_ids = self.interaction_store.get_all_user_ids(limit=10000)

        for user_id in user_ids:
            user_interactions = self.interaction_store.get_user_interactions(
                user_id=user_id,
                limit=1000,
                min_rating=0.1
            )
            all_interactions.extend(user_interactions)

        return all_interactions

    def _get_cowatch_interactions(self, video_id: str) -> List[UserInteraction]:
        """Get interactions from users who also watched the given video."""
        if not self.interaction_store:
            return []

        # Get users who watched this video
        item_interactions = self.interaction_store.get_item_interactions(video_id)
        user_ids = [i.user_id for i in item_interactions]

        # Get all interactions from these users
        all_interactions = []
        for user_id in user_ids:
            user_interactions = self.interaction_store.get_user_interactions(
                user_id=user_id,
                limit=1000,
                min_rating=0.1
            )
            all_interactions.extend(user_interactions)

        return all_interactions

    def compute_user_similarities(
        self,
        user_id: Optional[str] = None,
        limit: int = 50
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Compute user-user similarities based on shared item preferences.

        Args:
            user_id: Specific user ID (None for all)
            limit: Maximum number of similar users to return

        Returns:
            Dictionary mapping user_id to list of similar users
        """
        # Get all interactions grouped by user
        user_items: Dict[str, Set[str]] = defaultdict(set)

        if self.interaction_store:
            all_user_ids = self.interaction_store.get_all_user_ids(limit=10000)

            for uid in all_user_ids:
                interactions = self.interaction_store.get_user_interactions(
                    user_id=uid,
                    limit=1000,
                    min_rating=0.1
                )
                for interaction in interactions:
                    if self._counts_for_similarity(interaction):
                        user_items[uid].add(interaction.video_id)

        # Compute Jaccard similarities between users
        similarities: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        user_list = list(user_items.keys())
        for i, user1 in enumerate(user_list):
            if user_id and user1 != user_id:
                continue

            items1 = user_items[user1]

            for user2 in user_list[i+1:]:
                items2 = user_items[user2]

                # Compute Jaccard similarity
                intersection = len(items1 & items2)
                union = len(items1 | items2)

                if union > 0:
                    similarity = intersection / union

                    if similarity > 0.1:  # Minimum similarity threshold
                        common_items = list(items1 & items2)
                        similarities[user1].append({
                            "user_id": user2,
                            "similarity": similarity,
                            "common_items": len(common_items)
                        })
                        similarities[user2].append({
                            "user_id": user1,
                            "similarity": similarity,
                            "common_items": len(common_items)
                        })

        # Sort and limit
        for user in similarities:
            similarities[user].sort(key=lambda x: x["similarity"], reverse=True)
            similarities[user] = similarities[user][:limit]

        logger.info(f"Computed similarities for {len(similarities)} users")
        return similarities

    def _counts_for_similarity(self, interaction: UserInteraction) -> bool:
        """
        Decide whether an interaction should contribute to similarity graphs.

        Co-watch signals should include meaningful exposure even when explicit
        implicit-rating scores are low.
        """
        rating = interaction.rating_score or 0.0
        if rating > 0.1:
            return True
        if interaction.completion_rate > 0.2:
            return True
        if interaction.watch_duration >= 30:
            return True
        return False

    def get_similar_items(
        self,
        video_id: str,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Get similar items for a specific video.

        First checks for precomputed similarities, falls back to computation.

        Args:
            video_id: Video identifier
            limit: Maximum number of similar items

        Returns:
            List of similar items with similarity scores
        """
        # Check for precomputed similarities
        if self.interaction_store:
            precomputed = self.interaction_store.get_item_similarity(video_id)
            if precomputed and "similar_items" in precomputed:
                return precomputed["similar_items"][:limit]

        # Compute on-the-fly
        similarities = self.compute_item_similarities(video_id=video_id, limit=limit)
        return similarities.get(video_id, [])

    def get_similar_users(
        self,
        user_id: str,
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Get similar users for a specific user.

        First checks precomputed similarities, falls back to on-the-fly compute.

        Args:
            user_id: User identifier
            limit: Maximum number of similar users

        Returns:
            List of similar users with similarity scores
        """
        if self.interaction_store:
            precomputed = self.interaction_store.get_user_similarity(user_id)
            if precomputed and "similar_users" in precomputed:
                return list(precomputed["similar_users"])[:limit]

        similarities = self.compute_user_similarities(user_id=user_id, limit=limit)
        return similarities.get(user_id, [])

    def store_user_similarities_batch(
        self,
        user_ids: Optional[List[str]] = None,
        limit: int = 50
    ) -> int:
        """
        Compute and store user similarities in batch.

        Args:
            user_ids: Specific user IDs to store (None for all users)
            limit: Top K similar users to store per user

        Returns:
            Number of user similarity rows stored
        """
        if not self.interaction_store:
            logger.error("No interaction store available")
            return 0

        if user_ids is None:
            user_ids = self.interaction_store.get_all_user_ids(limit=10000)

        all_similarities = self.compute_user_similarities(limit=limit)

        stored_count = 0
        for user_id in user_ids:
            similar_users = all_similarities.get(user_id, [])
            if not similar_users:
                continue

            interactions = self.interaction_store.get_user_interactions(
                user_id=user_id,
                limit=1000,
                min_rating=0.1
            )
            liked_items_count = len({
                i.video_id for i in interactions if self._counts_for_similarity(i)
            })

            success = self.interaction_store.store_user_similarity(
                user_id=user_id,
                similar_users=similar_users[:limit],
                liked_items_count=liked_items_count
            )
            if success:
                stored_count += 1

        logger.info(f"Stored similarities for {stored_count} users")
        return stored_count

    def store_similarities_batch(
        self,
        video_ids: Optional[List[str]] = None
    ) -> int:
        """
        Compute and store item similarities in batch.

        Args:
            video_ids: List of video IDs (None for all)

        Returns:
            Number of similarities stored
        """
        if not self.interaction_store:
            logger.error("No interaction store available")
            return 0

        # Get all video IDs if not provided
        if video_ids is None:
            video_ids = self.interaction_store.get_all_video_ids(limit=10000)

        # Compute similarities
        all_similarities = self.compute_item_similarities(limit=self.similarity_top_k)

        # Store each item's similarities
        stored_count = 0
        for video_id in video_ids:
            if video_id in all_similarities:
                similar_items = all_similarities[video_id]

                # Count watchers
                watchers_count = len(self.interaction_store.get_item_interactions(video_id))

                success = self.interaction_store.store_item_similarity(
                    video_id=video_id,
                    similar_items=similar_items,
                    watchers_count=watchers_count
                )

                if success:
                    stored_count += 1

        logger.info(f"Stored similarities for {stored_count} items")
        return stored_count


def create_similarity_computer(**kwargs) -> SimilarityComputer:
    """Factory function to create SimilarityComputer instance."""
    return SimilarityComputer(**kwargs)
