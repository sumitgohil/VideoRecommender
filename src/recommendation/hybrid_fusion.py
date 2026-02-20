"""Hybrid fusion layer for combining content-based and collaborative filtering.

This module implements adaptive fusion that dynamically adjusts weights based on
cold-start scenarios and confidence in each signal source.
"""
from typing import List, Dict, Any, Optional
from collections import defaultdict

from .interaction_store import InteractionStore
from .collaborative import ItemBasedCF, UserBasedCF
from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class HybridFusion:
    """
    Adaptive fusion layer for combining content and collaborative signals.

    Adjusts weights based on:
    - User interaction count (cold-start handling)
    - Item interaction count
    - Confidence in collaborative signals
    """

    def __init__(
        self,
        interaction_store: Optional[InteractionStore] = None,
        item_cf: Optional[ItemBasedCF] = None,
        user_cf: Optional[UserBasedCF] = None,
        cold_start_threshold: int = None,
        cf_weight_base: float = None,
        cf_weight_max: float = None
    ):
        """
        Initialize hybrid fusion layer.

        Args:
            interaction_store: Interaction data store
            item_cf: Item-based CF recommender
            user_cf: User-based CF recommender
            cold_start_threshold: Interactions before using CF
            cf_weight_base: Base CF weight
            cf_weight_max: Maximum CF weight
        """
        self.interaction_store = interaction_store
        self.item_cf = item_cf
        self.user_cf = user_cf

        self.cold_start_threshold = cold_start_threshold or config.cold_start_threshold
        self.cf_weight_base = cf_weight_base or config.cf_weight_base
        self.cf_weight_max = cf_weight_max or config.cf_weight_max

        self.new_item_threshold = config.new_item_threshold
        self.popular_item_threshold = config.popular_item_threshold

    def compute_cf_weight(
        self,
        user_interaction_count: int,
        item_interaction_counts: Dict[str, int]
    ) -> float:
        """
        Compute collaborative filtering weight based on cold-start status.

        Args:
            user_interaction_count: Number of user's interactions
            item_interaction_counts: Interaction counts for candidate items

        Returns:
            CF weight between 0 and cf_weight_max
        """
        # New users: rely on content-based + trending
        if user_interaction_count < self.cold_start_threshold:
            return 0.0

        # Gradual increase from cold_start_threshold to 20 interactions
        if user_interaction_count < 20:
            ratio = (user_interaction_count - self.cold_start_threshold) / (20 - self.cold_start_threshold)
            return self.cf_weight_base * ratio

        # Established users: full hybrid
        # Adjust based on item interaction counts
        avg_item_interactions = sum(item_interaction_counts.values()) / max(len(item_interaction_counts), 1)

        if avg_item_interactions < self.new_item_threshold:
            # Many new items: trust content more
            return self.cf_weight_base * 0.5
        elif avg_item_interactions > self.popular_item_threshold:
            # Popular items: trust CF more
            return min(self.cf_weight_max, self.cf_weight_base * 1.5)

        return self.cf_weight_base

    def fuse_candidates(
        self,
        user_id: str,
        content_candidates: List[Dict[str, Any]],
        cf_candidates: List[Dict[str, Any]],
        user_profile: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Fuse content-based and collaborative candidates.

        Args:
            user_id: User identifier
            content_candidates: Content-based candidates with scores
            cf_candidates: Collaborative candidates with scores
            user_profile: User profile

        Returns:
            Fused and ranked candidate list
        """
        if not content_candidates and not cf_candidates:
            return []

        if not cf_candidates:
            logger.debug(f"No CF candidates for user {user_id}, using content-based only")
            return [
                {
                    **candidate,
                    "content_score": candidate.get("score", 0.5),
                    "cf_score": 0.0,
                    "cf_weight": 0.0,
                    "content_weight": 1.0,
                    "fusion_source": "content"
                }
                for candidate in content_candidates
            ]

        if not content_candidates:
            logger.debug(f"No content candidates for user {user_id}, using CF only")
            return [
                {
                    **candidate,
                    "content_score": 0.0,
                    "cf_score": candidate.get("score", 0.5),
                    "cf_weight": 1.0,
                    "content_weight": 0.0,
                    "fusion_source": "cf"
                }
                for candidate in cf_candidates
            ]

        # Get user interaction count
        user_interaction_count = 0
        if self.interaction_store:
            user_interaction_count = self.interaction_store.get_interaction_count(user_id=user_id)

        # Get item interaction counts
        item_interaction_counts = {}
        if self.interaction_store:
            for candidate in content_candidates + cf_candidates:
                item_id = candidate.get("id")
                if item_id and item_id not in item_interaction_counts:
                    item_interaction_counts[item_id] = self.interaction_store.get_interaction_count(
                        video_id=item_id
                    )

        # Compute CF weight
        cf_weight = self.compute_cf_weight(user_interaction_count, item_interaction_counts)
        content_weight = 1.0 - cf_weight

        logger.debug(
            f"Fusion weights for user {user_id}: "
            f"CF={cf_weight:.3f}, Content={content_weight:.3f} "
            f"(interactions={user_interaction_count})"
        )

        # Merge and rescore candidates
        fused_scores: Dict[str, Dict[str, Any]] = {}

        # Add content candidates
        for candidate in content_candidates:
            item_id = candidate.get("id")
            if not item_id:
                continue

            content_score = candidate.get("score", 0.5)

            # Apply new item boost for cold items
            item_count = item_interaction_counts.get(item_id, 0)
            if item_count < self.new_item_threshold:
                # Boost content score for new items
                content_score = min(1.0, content_score * 1.2)

            fused_scores[item_id] = {
                "id": item_id,
                "content_score": content_score,
                "cf_score": 0.0,
                "score": content_score * content_weight,
                "cf_weight": cf_weight,
                "content_weight": content_weight,
                "fusion_source": "content"
            }
            # Preserve other fields
            for key, value in candidate.items():
                if key not in ["id", "score"]:
                    fused_scores[item_id][key] = value

        # Add CF candidates
        for candidate in cf_candidates:
            item_id = candidate.get("id")
            if not item_id:
                continue

            cf_score = candidate.get("score", 0.5)

            if item_id in fused_scores:
                # Merge with existing content score
                existing = fused_scores[item_id]
                existing["cf_score"] = cf_score
                existing["score"] = (
                    existing["content_score"] * content_weight +
                    cf_score * cf_weight
                )
                existing["fusion_source"] = "hybrid"
            else:
                # CF-only candidate
                fused_scores[item_id] = {
                    "id": item_id,
                    "content_score": 0.0,
                    "cf_score": cf_score,
                    "score": cf_score * cf_weight,
                    "cf_weight": cf_weight,
                    "content_weight": content_weight,
                    "fusion_source": "cf"
                }
                # Preserve other fields
                for key, value in candidate.items():
                    if key not in ["id", "score"]:
                        fused_scores[item_id][key] = value

        # Convert to list and sort
        result = list(fused_scores.values())
        result.sort(key=lambda x: x["score"], reverse=True)

        logger.info(f"Fused {len(result)} candidates for user {user_id}")
        return result

    def get_explanation(
        self,
        candidate: Dict[str, Any],
        user_profile: Dict[str, Any]
    ) -> str:
        """
        Generate explanation for a recommendation.

        Args:
            candidate: Candidate with fusion metadata
            user_profile: User profile

        Returns:
            Explanation string
        """
        fusion_source = candidate.get("fusion_source", "unknown")
        cf_weight = candidate.get("cf_weight", 0.0)

        if fusion_source == "content" or cf_weight < 0.2:
            return self._content_based_explanation(candidate, user_profile)
        elif fusion_source == "cf" or cf_weight > 0.8:
            return self._cf_explanation(candidate)
        else:
            # Hybrid explanation
            content_reason = self._content_based_explanation(candidate, user_profile, short=True)
            cf_reason = self._cf_explanation(candidate, short=True)
            return f"Because {content_reason} and {cf_reason}"

    def _content_based_explanation(
        self,
        candidate: Dict[str, Any],
        user_profile: Dict[str, Any],
        short: bool = False
    ) -> str:
        """Generate content-based explanation."""
        reasons = []

        user_genres = user_profile.get("genre_affinity", {})
        rec_genres = candidate.get("genres", {})

        for genre, score in sorted(user_genres.items(), key=lambda x: -x[1])[:3]:
            if genre in rec_genres and score > 0.5:
                reasons.append(f"you like {genre}")
                break

        user_moods = user_profile.get("mood_affinity", {})
        rec_moods = candidate.get("moods", {})

        for mood, score in sorted(user_moods.items(), key=lambda x: -x[1])[:3]:
            if mood in rec_moods and score > 0.5:
                reasons.append(f"you enjoy {mood} content")
                break

        if not reasons:
            return "we think you might like this" if not short else "matches your interests"

        if short:
            return reasons[0]
        return "Because " + " and ".join(reasons[:2])

    def _cf_explanation(
        self,
        candidate: Dict[str, Any],
        short: bool = False
    ) -> str:
        """Generate collaborative filtering explanation."""
        cf_source = candidate.get("cf_source", "item_based")

        if cf_source == "item_based":
            return "popular among viewers with similar taste" if not short else "similar viewers liked this"
        elif cf_source == "user_based":
            return "users like you enjoyed this" if not short else "similar users liked this"
        elif cf_source == "ncf":
            return "recommended based on your viewing patterns" if not short else "matches your viewing patterns"
        else:
            return "recommended based on community preferences" if not short else "community liked this"

    def handle_new_user(
        self,
        user_id: str,
        content_candidates: List[Dict[str, Any]],
        trending_candidates: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Handle new users with minimal interaction history.

        Args:
            user_id: New user identifier
            content_candidates: Content-based candidates
            trending_candidates: Trending content candidates

        Returns:
            Candidate list for new user
        """
        logger.info(f"Handling new user {user_id}")

        # Combine content and trending
        combined = []

        # Add trending items with boost
        for candidate in trending_candidates[:20]:
            candidate = candidate.copy()
            candidate["score"] = candidate.get("score", 0.5) * 1.3
            candidate["cf_source"] = "trending"
            combined.append(candidate)

        # Add content-based items
        for candidate in content_candidates[:50]:
            candidate = candidate.copy()
            candidate["cf_source"] = "content_exploration"
            combined.append(candidate)

        # Shuffle for exploration
        import random
        random.shuffle(combined)

        return combined[:100]

    def handle_new_item(
        self,
        video_id: str,
        content_candidates: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Handle new items with minimal interaction history.

        For new items, we use content-based similarity to find related items
        and borrow their collaborative signals.

        Args:
            video_id: New video identifier
            content_candidates: Content-based similar items

        Returns:
            Boosted candidates for new item context
        """
        logger.info(f"Handling new item {video_id}")

        # Boost content-based candidates that might lead to the new item
        boosted = []
        for candidate in content_candidates:
            candidate = candidate.copy()
            candidate["score"] = candidate.get("score", 0.5) * 1.1
            boosted.append(candidate)

        return boosted


def create_hybrid_fusion(**kwargs) -> HybridFusion:
    """Factory function to create HybridFusion instance."""
    return HybridFusion(**kwargs)
