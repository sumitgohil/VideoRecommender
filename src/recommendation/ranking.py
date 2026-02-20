"""Ranking service for scoring and ordering candidates."""
from typing import List, Dict, Any, Optional
import re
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
        num_recommendations: int = 5,
        diversity_factor: Optional[float] = None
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

        # Guard against duplicate items entering diversity/ranking stage.
        # Keep the first occurrence from the already-ranked list.
        seen_keys = set()
        unique_candidates: List[Dict[str, Any]] = []
        for candidate in candidates:
            identity = (
                candidate.get("title")
                or candidate.get("video_name")
                or candidate.get("filename")
                or candidate.get("video_path")
                or candidate.get("video_id")
                or candidate.get("id")
            )
            item_key = str(identity or "").strip().lower()
            item_key = item_key.rsplit("/", 1)[-1]
            item_key = re.sub(r"\.[a-z0-9]{2,5}$", "", item_key)
            item_key = re.sub(r"[_\-\s]+", " ", item_key).strip()
            if not item_key or item_key in seen_keys:
                continue
            has_label = bool(
                candidate.get("title")
                or candidate.get("video_name")
                or candidate.get("filename")
                or candidate.get("video_path")
            )
            if not has_label:
                continue
            seen_keys.add(item_key)
            unique_candidates.append(candidate)

        # Apply diversity filter
        from .diversity import DiversityFilter
        diversity_filter = DiversityFilter(
            factor=self.diversity_factor if diversity_factor is None else diversity_factor
        )

        recommendations = diversity_filter.apply(
            unique_candidates,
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

        # Check for CF-based explanation first
        cf_source = recommendation.get("cf_source", "")
        fusion_source = recommendation.get("fusion_source", "")

        if fusion_source == "cf" or cf_source:
            if cf_source == "item_based":
                reasons.append("similar to videos you've watched")
            elif cf_source == "user_based":
                reasons.append("users like you enjoyed this")
            elif cf_source == "ncf":
                reasons.append("matches your viewing patterns")
            elif cf_source == "trending":
                reasons.append("currently popular")
        else:
            # Content-based explanation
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
        if recommendation.get("score", 0) > 0.8 and not reasons:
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

        Enhanced scoring that considers:
        - Base similarity score
        - Genre/mood matching
        - Engagement prediction from enhanced analysis
        - Content quality metrics
        - Production value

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
                genre_bonus += user_score * rec_genres[genre] * 0.25

        # Mood matching bonus
        user_moods = user_profile.get("mood_affinity", {})
        rec_moods = candidate.get("moods", {})

        mood_bonus = 0.0
        for mood, user_score in user_moods.items():
            if mood in rec_moods:
                mood_bonus += user_score * rec_moods[mood] * 0.15

        # Enhanced analysis features (if available)
        enhanced_features = candidate.get("recommendation_features", {})

        # Engagement score boost
        engagement_score = enhanced_features.get("engagement_score", 0.5)
        if engagement_score > 0.7:
            score += (engagement_score - 0.5) * 0.15

        # Content quality boost
        content_quality = enhanced_features.get("content_quality", 0.5)
        if content_quality > 0.6:
            score += (content_quality - 0.5) * 0.1

        # Production value boost
        production_value = enhanced_features.get("production_value", 0.5)
        if production_value > 0.7:
            score += (production_value - 0.5) * 0.08

        # Narrative quality boost
        narrative_score = enhanced_features.get("narrative_score", 0.5)
        if narrative_score > 0.7:
            score += (narrative_score - 0.5) * 0.07

        # CF source bonus (collaborative filtering signals)
        cf_source = candidate.get("cf_source", "")
        fusion_source = candidate.get("fusion_source", "")
        if (fusion_source == "cf" or cf_source) and cf_source != "trending":
            score += 0.05

        final_score = score + genre_bonus + mood_bonus
        return min(1.0, final_score)

    def score_candidate_enhanced(
        self,
        candidate: Dict[str, Any],
        user_profile: Dict[str, Any],
        weights: Optional[Dict[str, float]] = None
    ) -> float:
        """
        Enhanced scoring with configurable weights for different features.

        Args:
            candidate: Candidate video dictionary with full analysis
            user_profile: User profile
            weights: Optional custom weights for scoring features

        Returns:
            Score between 0 and 1
        """
        # Default weights
        default_weights = {
            "base_score": 0.25,
            "genre_match": 0.20,
            "mood_match": 0.15,
            "engagement": 0.15,
            "quality": 0.10,
            "production_value": 0.08,
            "narrative": 0.07
        }

        weights = weights or default_weights

        # Normalize weights
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}

        score = 0.0

        # Base similarity score
        score += candidate.get("score", 0.5) * weights["base_score"]

        # Genre matching
        user_genres = user_profile.get("genre_affinity", {})
        rec_genres = candidate.get("genres", {})
        genre_score = 0.0
        for genre, user_score in user_genres.items():
            if genre in rec_genres:
                genre_score += user_score * rec_genres[genre]
        score += min(1.0, genre_score) * weights["genre_match"]

        # Mood matching
        user_moods = user_profile.get("mood_affinity", {})
        rec_moods = candidate.get("moods", {})
        mood_score = 0.0
        for mood, user_score in user_moods.items():
            if mood in rec_moods:
                mood_score += user_score * rec_moods[mood]
        score += min(1.0, mood_score) * weights["mood_match"]

        # Enhanced features
        enhanced = candidate.get("recommendation_features", {})
        score += enhanced.get("engagement_score", 0.5) * weights["engagement"]
        score += enhanced.get("content_quality", 0.5) * weights["quality"]
        score += enhanced.get("production_value", 0.5) * weights["production_value"]
        score += enhanced.get("narrative_score", 0.5) * weights["narrative"]

        return min(1.0, score)


def create_ranking_service(**kwargs) -> RecommendationRankingService:
    """Factory function to create RankingService instance."""
    return RecommendationRankingService(**kwargs)
