"""Diversity filters for recommendation variety."""
from typing import List, Dict, Any, Set

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DiversityFilter:
    """
    Apply diversity strategies to recommendations.
    """

    def __init__(
        self,
        factor: float = 0.15,
        max_same_genre: int = 2,
        max_same_creator: int = 1,
        max_same_mood: int = 3
    ):
        """
        Initialize diversity filter.

        Args:
            factor: Exploration factor (0-1, higher = more diversity)
            max_same_genre: Maximum videos from same genre
            max_same_creator: Maximum videos from same creator
            max_same_mood: Maximum videos with same mood
        """
        self.factor = factor
        self.max_same_genre = max_same_genre
        self.max_same_creator = max_same_creator
        self.max_same_mood = max_same_mood

    def apply(
        self,
        candidates: List[Dict[str, Any]],
        user_profile: Dict[str, Any],
        num_recommendations: int
    ) -> List[Dict[str, Any]]:
        """
        Apply diversity filtering to candidates.

        Args:
            candidates: Ranked list of candidates
            user_profile: User profile
            num_recommendations: Number of final recommendations

        Returns:
            Filtered list of recommendations
        """
        if not candidates:
            return []

        # Deterministic exploration: avoids random shifts between identical requests.
        if self.factor > 0:
            candidates = self._inject_exploration(candidates, user_profile)

        # Apply diversity constraints
        filtered = []
        selected_ids: Set[str] = set()
        genre_counts: Dict[str, int] = {}
        creator_ids: Set[str] = set()
        mood_counts: Dict[str, int] = {}

        for candidate in candidates:
            candidate_id = str(candidate.get("video_id") or candidate.get("id") or "")
            if candidate_id and candidate_id in selected_ids:
                continue

            # Check if we should add this candidate
            if self._passes_diversity_filter(
                candidate,
                genre_counts,
                creator_ids,
                mood_counts
            ):
                filtered.append(candidate)
                if candidate_id:
                    selected_ids.add(candidate_id)

                # Update counts
                self._update_counts(candidate, genre_counts, creator_ids, mood_counts)

                if len(filtered) >= num_recommendations:
                    break

        # If we don't have enough, fill from remaining
        if len(filtered) < num_recommendations:
            remaining = []
            for c in candidates:
                c_id = str(c.get("video_id") or c.get("id") or "")
                if c_id and c_id in selected_ids:
                    continue
                remaining.append(c)
                if c_id:
                    selected_ids.add(c_id)
                if len(filtered) + len(remaining) >= num_recommendations:
                    break
            filtered.extend(remaining[:num_recommendations - len(filtered)])

        return filtered[:num_recommendations]

    def _passes_diversity_filter(
        self,
        candidate: Dict[str, Any],
        genre_counts: Dict[str, int],
        creator_ids: Set[str],
        mood_counts: Dict[str, int]
    ) -> bool:
        """Check if candidate passes diversity constraints."""
        # Check genre constraint
        genres = candidate.get("genres", {})
        if genres:
            top_genre = max(genres.items(), key=lambda x: x[1])[0]
            if genre_counts.get(top_genre, 0) >= self.max_same_genre:
                return False

        # Check creator constraint
        creator_id = candidate.get("creator_id")
        if creator_id and creator_id in creator_ids:
            return False

        # Check mood constraint
        moods = candidate.get("moods", {})
        if moods:
            top_mood = max(moods.items(), key=lambda x: x[1])[0]
            if mood_counts.get(top_mood, 0) >= self.max_same_mood:
                return False

        return True

    def _update_counts(
        self,
        candidate: Dict[str, Any],
        genre_counts: Dict[str, int],
        creator_ids: Set[str],
        mood_counts: Dict[str, int]
    ):
        """Update diversity counts after adding a candidate."""
        # Update genre count
        genres = candidate.get("genres", {})
        if genres:
            top_genre = max(genres.items(), key=lambda x: x[1])[0]
            genre_counts[top_genre] = genre_counts.get(top_genre, 0) + 1

        # Update creator set
        creator_id = candidate.get("creator_id")
        if creator_id:
            creator_ids.add(creator_id)

        # Update mood count
        moods = candidate.get("moods", {})
        if moods:
            top_mood = max(moods.items(), key=lambda x: x[1])[0]
            mood_counts[top_mood] = mood_counts.get(top_mood, 0) + 1

    def _inject_exploration(
        self,
        candidates: List[Dict[str, Any]],
        user_profile: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Inject exploration candidates (novel content).

        Args:
            candidates: Original ranked candidates
            user_profile: User profile

        Returns:
            Candidates with exploration injected
        """
        # Identify user's typical preferences
        user_genres = set(
            g for g, s in user_profile.get("genre_affinity", {}).items()
            if s > 0.5
        )
        user_moods = set(
            m for m, s in user_profile.get("mood_affinity", {}).items()
            if s > 0.5
        )

        # Find candidates that differ from user preferences (exploration)
        exploration_candidates = []
        for candidate in candidates:
            rec_genres = set(candidate.get("genres", {}).keys())
            rec_moods = set(candidate.get("moods", {}).keys())

            # Low overlap with preferences = good for exploration
            genre_overlap = len(user_genres & rec_genres) / max(len(user_genres), 1)
            mood_overlap = len(user_moods & rec_moods) / max(len(user_moods), 1)

            if genre_overlap < 0.3 or mood_overlap < 0.3:
                # Gentle exploration boost scaled by factor to preserve relevance.
                candidate = candidate.copy()
                candidate["exploration_boost"] = True
                candidate["original_score"] = candidate.get("score", 0.5)
                boost = 1.0 + (0.25 * self.factor)
                candidate["score"] = min(1.0, candidate["score"] * boost)
                exploration_candidates.append(candidate)

        # Merge exploration candidates back into main list
        if exploration_candidates:
            # Re-sort with boosted exploration candidates
            all_candidates = [c for c in candidates if not c.get("exploration_boost")]
            all_candidates.extend(exploration_candidates)
            all_candidates.sort(key=lambda x: x.get("score", 0), reverse=True)
            return all_candidates

        return candidates

    def rerank_for_diversity(
        self,
        candidates: List[Dict[str, Any]],
        user_profile: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Rerank candidates to maximize diversity while maintaining relevance.

        Args:
            candidates: Ranked list of candidates
            user_profile: User profile

        Returns:
            Reranked candidates
        """
        if not candidates:
            return []

        # Use MMR (Maximal Marginal Relevance) style reranking
        # Balance relevance and diversity
        lambda_param = 0.7  # Weight for relevance vs diversity

        selected = []
        remaining = candidates.copy()

        # Select first (most relevant)
        if remaining:
            selected.append(remaining.pop(0))

        while remaining and len(selected) < len(candidates):
            best_idx = 0
            best_score = -1

            for i, candidate in enumerate(remaining):
                # Relevance score
                relevance = candidate.get("score", 0.5)

                # Diversity: minimum similarity to already selected
                diversity = 1.0
                for sel in selected:
                    sim = self._compute_similarity(candidate, sel)
                    diversity = min(diversity, 1 - sim)

                # Combined score
                mmr_score = lambda_param * relevance + (1 - lambda_param) * diversity

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            selected.append(remaining.pop(best_idx))

        return selected

    def _compute_similarity(
        self,
        item1: Dict[str, Any],
        item2: Dict[str, Any]
    ) -> float:
        """Compute similarity between two items for diversity calculation."""
        # Genre overlap
        genres1 = set(item1.get("genres", {}).keys())
        genres2 = set(item2.get("genres", {}).keys())

        if not genres1 or not genres2:
            return 0.0

        intersection = len(genres1 & genres2)
        union = len(genres1 | genres2)

        return intersection / union if union > 0 else 0.0


def create_diversity_filter(**kwargs) -> DiversityFilter:
    """Factory function to create DiversityFilter instance."""
    return DiversityFilter(**kwargs)
