"""Candidate generation using vector search."""
from typing import List, Dict, Any, Optional
import numpy as np

from ..utils.vector_db import VectorDBClient
from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class CandidateGenerator:
    """
    Generate candidate videos using vector similarity search.
    """

    def __init__(
        self,
        vector_db: Optional[VectorDBClient] = None,
        num_candidates: int = 100
    ):
        """
        Initialize candidate generator.

        Args:
            vector_db: Vector database client
            num_candidates: Number of candidates to retrieve
        """
        self.vector_db = vector_db or VectorDBClient()
        self.num_candidates = num_candidates

    def get_candidates(
        self,
        user_id: str,
        limit: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Get candidate videos for a user.

        Args:
            user_id: User identifier
            limit: Maximum number of candidates (default from config)
            filters: Optional filters for candidate selection

        Returns:
            List of candidate video dictionaries
        """
        limit = limit or self.num_candidates

        # Get user embedding from vector DB
        user_record = self.vector_db.get_user(user_id)

        if user_record is None:
            logger.warning(f"User {user_id} not found, returning random candidates")
            return self._get_random_candidates(limit)

        # Extract user embedding
        user_embedding = np.array(user_record.vector) if hasattr(user_record, 'vector') else None

        if user_embedding is None:
            logger.warning(f"No embedding found for user {user_id}")
            return self._get_random_candidates(limit)

        # Vector search for similar videos
        search_results = self.vector_db.search_similar_videos(
            query_vector=user_embedding,
            limit=limit,
            score_threshold=0.1
        )

        # Convert results to candidate dictionaries
        candidates = []
        for result in search_results:
            candidate = {
                "id": result.id,
                "score": result.score,
                "embedding": np.array(result.vector) if hasattr(result, 'vector') else None,
                **(result.payload or {})
            }
            candidates.append(candidate)

        logger.info(f"Generated {len(candidates)} candidates for user {user_id}")
        return candidates

    def get_candidates_by_preferences(
        self,
        genre_affinity: Dict[str, float],
        mood_affinity: Dict[str, float],
        limit: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Get candidates based on genre and mood preferences.

        Args:
            genre_affinity: User genre preferences
            mood_affinity: User mood preferences
            limit: Maximum number of candidates

        Returns:
            List of candidate video dictionaries
        """
        # Create preference vector from affinities
        preference_vector = self._create_preference_vector(
            genre_affinity,
            mood_affinity
        )

        # Search with preference vector
        search_results = self.vector_db.search_similar_videos(
            query_vector=preference_vector,
            limit=limit,
            score_threshold=0.0
        )

        candidates = []
        for result in search_results:
            candidate = {
                "id": result.id,
                "score": result.score,
                **(result.payload or {})
            }
            candidates.append(candidate)

        return candidates

    def get_trending_candidates(
        self,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Get trending videos for exploration.

        Args:
            limit: Maximum number of trending videos

        Returns:
            List of trending video dictionaries
        """
        # Get all videos and sort by popularity
        all_videos = self.vector_db.list_all_videos()

        # Sort by popularity metric if available
        trending = sorted(
            all_videos,
            key=lambda v: v.payload.get("popularity_score", 0) if v.payload else 0,
            reverse=True
        )[:limit]

        candidates = []
        for video in trending:
            candidate = {
                "id": video.id,
                "score": video.payload.get("popularity_score", 0.5) if video.payload else 0.5,
                **(video.payload or {})
            }
            candidates.append(candidate)

        return candidates

    def get_new_candidates(
        self,
        limit: int = 20,
        days: int = 7
    ) -> List[Dict[str, Any]]:
        """
        Get recently added videos.

        Args:
            limit: Maximum number of new videos
            days: Number of days to look back

        Returns:
            List of new video dictionaries
        """
        # Get all videos and filter by recency
        all_videos = self.vector_db.list_all_videos()

        # Filter and sort by upload date
        from datetime import datetime, timedelta
        cutoff = datetime.now() - timedelta(days=days)

        new_videos = []
        for video in all_videos:
            if video.payload:
                upload_date = video.payload.get("upload_date")
                if upload_date:
                    try:
                        upload_dt = datetime.fromisoformat(upload_date)
                        if upload_dt >= cutoff:
                            new_videos.append(video)
                    except:
                        pass

        # Sort by date (newest first)
        new_videos.sort(
            key=lambda v: v.payload.get("upload_date", "") if v.payload else "",
            reverse=True
        )

        candidates = []
        for video in new_videos[:limit]:
            candidate = {
                "id": video.id,
                "score": 0.5,  # Neutral score for new content
                **(video.payload or {})
            }
            candidates.append(candidate)

        return candidates

    def _create_preference_vector(
        self,
        genre_affinity: Dict[str, float],
        mood_affinity: Dict[str, float]
    ) -> np.ndarray:
        """
        Create a preference vector for similarity search.

        Args:
            genre_affinity: Genre preferences
            mood_affinity: Mood preferences

        Returns:
            Preference vector (embedding_dim,)
        """
        # Create a simple preference vector
        # In production, this would be learned from user behavior
        embedding_dim = config.embedding_dim

        # Hash genre and mood names to positions in vector
        preference_vector = np.zeros(embedding_dim)

        for genre, score in genre_affinity.items():
            idx = hash(genre) % embedding_dim
            preference_vector[idx] += score * 0.5

        for mood, score in mood_affinity.items():
            idx = hash(mood) % embedding_dim
            preference_vector[idx] += score * 0.3

        # Normalize
        norm = np.linalg.norm(preference_vector)
        if norm > 0:
            preference_vector = preference_vector / norm

        return preference_vector

    def _get_random_candidates(self, limit: int) -> List[Dict[str, Any]]:
        """Get random candidates when no user embedding available."""
        all_videos = self.vector_db.list_all_videos()

        if not all_videos:
            return []

        # Shuffle and take first N
        import random
        random.shuffle(all_videos)

        candidates = []
        for video in all_videos[:limit]:
            candidate = {
                "id": video.id,
                "score": 0.5,
                **(video.payload or {})
            }
            candidates.append(candidate)

        return candidates

    def explain_candidate(
        self,
        candidate: Dict[str, Any],
        user_profile: Dict[str, Any]
    ) -> str:
        """
        Generate explanation for why a video was recommended.

        Args:
            candidate: Candidate video dictionary
            user_profile: User profile with preferences

        Returns:
            Explanation string
        """
        reasons = []

        # Check genre matching
        user_genres = user_profile.get("genre_affinity", {})
        video_genres = candidate.get("genres", {})

        for genre, user_score in user_genres.items():
            if genre in video_genres and user_score > 0.5:
                reasons.append(f"matches your interest in {genre}")

        # Check mood matching
        user_moods = user_profile.get("mood_affinity", {})
        video_moods = candidate.get("moods", {})

        for mood, user_score in user_moods.items():
            if mood in video_moods and user_score > 0.5:
                reasons.append(f"{mood} content you enjoy")

        # Check trending
        if candidate.get("is_trending"):
            reasons.append("currently trending")

        # Check new
        if candidate.get("is_new"):
            reasons.append("new content")

        if not reasons:
            return "we think you might like this"

        return "Because " + " and ".join(reasons[:2])


def create_candidate_generator(**kwargs) -> CandidateGenerator:
    """Factory function to create CandidateGenerator instance."""
    return CandidateGenerator(**kwargs)
