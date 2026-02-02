"""Ranking service for scoring and ordering candidates."""
from typing import List, Dict, Any, Optional
import numpy as np

from ..models.ranking_model import RankingService
from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class RecommendationRankingService:
    """
    Service for ranking candidate videos and generating final recommendations.
    """

    def __init__(
        self,
        ranking_model: Optional[Any] = None,
        diversity_factor: float = 0.15
    ):
        """
        Initialize ranking service.

        Args:
            ranking_model: Optional trained ranking model
            diversity_factor: Factor for diversity injection (0-1)
        """
        self.ranking_service = RankingService(model=ranking_model)
        self.diversity_factor = diversity_factor

    def rank_candidates(
        self,
        user_id: str,
        candidates: List[Dict[str, Any]],
        user_profile: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Rank candidates for a user.

        Args:
            user_id: User identifier
            candidates: List of candidate videos
            user_profile: User profile with preferences

        Returns:
            Ranked list of candidates
        """
        if not candidates:
            return []

        logger.info(f"Ranking {len(candidates)} candidates for user {user_id}")

        # Use ranking service if model available
        ranked = self.ranking_service.rank_candidates(
            user_id,
            candidates,
            user_profile
        )

        return ranked

    def get_final_recommendations(
        self,
        user_id: str,
        candidates: List[Dict[str, Any]],
        user_profile: Dict[str, Any],
        num_recommendations: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get final recommendations with diversity applied.

        Args:
            user_id: User identifier
            candidates: List of ranked candidates
            user_profile: User profile
            num_recommendations: Number of final recommendations

        Returns:
            Final list of recommendations
        """
        if not candidates:
            return []

        # Apply diversity filter
        from .diversity import DiversityFilter
        diversity_filter = DiversityFilter(factor=self.diversity_factor)

        recommendations = diversity_filter.apply(
            candidates,
            user_profile,
            num_recommendations
        )

        # Add explanations
        for rec in recommendations:
            if "explanation" not in rec:
                rec["explanation"] = self._generate_explanation(rec, user_profile)

        logger.info(f"Generated {len(recommendations)} recommendations for user {user_id}")

        return recommendations

    def _generate_explanation(
        self,
        recommendation: Dict[str, Any],
        user_profile: Dict[str, Any]
    ) -> str:
        """Generate explanation for recommendation."""
        reasons = []

        # Genre matching
        user_genres = user_profile.get("genre_affinity", {})
        rec_genres = recommendation.get("genres", {})

        for genre, score in sorted(user_genres.items(), key=lambda x: -x[1])[:3]:
            if genre in rec_genres and score > 0.5:
                reasons.append(f"you like {genre}")
                break

        # Mood matching
        user_moods = user_profile.get("mood_affinity", {})
        rec_moods = recommendation.get("moods", {})

        for mood, score in sorted(user_moods.items(), key=lambda x: -x[1])[:3]:
            if mood in rec_moods and score > 0.5:
                reasons.append(f"you enjoy {mood} content")
                break

        # Similarity
        if recommendation.get("score", 0) > 0.8:
            reasons.append("highly relevant to you")

        if not reasons:
            return "we think you might like this"

        if len(reasons) == 1:
            return "Because " + reasons[0]
        return "Because " + " and ".join(reasons[:2])

    def score_candidate(
        self,
        candidate: Dict[str, Any],
        user_profile: Dict[str, Any]
    ) -> float:
        """
        Score a single candidate for a user.

        Args:
            candidate: Candidate video dictionary
            user_profile: User profile

        Returns:
            Score between 0 and 1
        """
        score = candidate.get("score", 0.5)

        # Genre matching bonus
        user_genres = user_profile.get("genre_affinity", {})
        rec_genres = candidate.get("genres", {})

        genre_bonus = 0.0
        for genre, user_score in user_genres.items():
            if genre in rec_genres:
                genre_bonus += user_score * rec_genres[genre] * 0.3

        # Mood matching bonus
        user_moods = user_profile.get("mood_affinity", {})
        rec_moods = candidate.get("moods", {})

        mood_bonus = 0.0
        for mood, user_score in user_moods.items():
            if mood in rec_moods:
                mood_bonus += user_score * rec_moods[mood] * 0.2

        final_score = score + genre_bonus + mood_bonus
        return min(1.0, final_score)


def create_ranking_service(**kwargs) -> RecommendationRankingService:
    """Factory function to create RankingService instance."""
    return RecommendationRankingService(**kwargs)
