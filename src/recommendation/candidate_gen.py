"""Candidate generation using vector search and collaborative filtering."""
from typing import List, Dict, Any, Optional, Set
import re
import numpy as np

from ..utils.vector_db import VectorDBClient
from ..utils.config import config
from ..utils.logger import get_logger
from ..utils.hashing import stable_index

logger = get_logger(__name__)


class CandidateGenerator:
    """
    Generate candidate videos using vector similarity search and collaborative filtering.
    """

    def __init__(
        self,
        vector_db: Optional[VectorDBClient] = None,
        num_candidates: int = 100,
        item_cf: Optional[Any] = None,
        user_cf: Optional[Any] = None,
        interaction_store: Optional[Any] = None
    ):
        """
        Initialize candidate generator.

        Args:
            vector_db: Vector database client
            num_candidates: Number of candidates to retrieve
            item_cf: Item-based collaborative filtering recommender
            user_cf: User-based collaborative filtering recommender
            interaction_store: Interaction data store
        """
        self.vector_db = vector_db or VectorDBClient()
        self.num_candidates = num_candidates
        self.item_cf = item_cf
        self.user_cf = user_cf
        self.interaction_store = interaction_store

    @staticmethod
    def _has_useful_metadata(payload: Dict[str, Any]) -> bool:
        """Return True when a payload has enough metadata to recommend meaningfully."""
        if not payload:
            return False
        if payload.get("safe") is False:
            return False
        has_taxonomy = bool(payload.get("genres") or payload.get("topics") or payload.get("keywords"))
        has_identity = bool(
            payload.get("title")
            or payload.get("video_name")
            or payload.get("filename")
        )
        return has_taxonomy and has_identity

    @staticmethod
    def _content_identity(payload: Dict[str, Any]) -> str:
        """Build a stable content key for deduplication across re-uploads."""
        if not payload:
            return ""
        for key in ("title", "filename", "video_name", "video_path"):
            value = payload.get(key)
            if value:
                normalized = str(value).strip().lower()
                normalized = normalized.rsplit("/", 1)[-1]
                normalized = re.sub(r"\.[a-z0-9]{2,5}$", "", normalized)
                normalized = re.sub(r"[_\-\s]+", " ", normalized).strip()
                return normalized
        return ""

    def _record_to_candidate(self, record: Any) -> Optional[Dict[str, Any]]:
        """Convert DB record into candidate dict, skipping low-quality payloads."""
        payload = record.payload or {}
        if not self._has_useful_metadata(payload):
            return None

        if not payload.get("title"):
            fallback_title = payload.get("video_name") or payload.get("filename")
            if fallback_title:
                payload = {**payload, "title": str(fallback_title)}

        external_id = str(payload.get("video_id", str(record.id)))
        candidate = {
            "id": external_id,
            "score": float(getattr(record, "score", 0.0) or 0.0),
            "embedding": np.array(record.vector) if hasattr(record, "vector") and record.vector is not None else None,
            **payload
        }
        return candidate

    def _merge_unique_candidates(
        self,
        base: List[Dict[str, Any]],
        extra: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Merge candidates by id, keeping higher score for duplicates."""
        merged: Dict[str, Dict[str, Any]] = {}
        for candidate in base + extra:
            content_key = self._content_identity(candidate)
            candidate_id = content_key or str(candidate.get("id") or candidate.get("video_id") or "")
            if not candidate_id:
                continue
            existing = merged.get(candidate_id)
            if existing is None or float(candidate.get("score", 0.0)) > float(existing.get("score", 0.0)):
                merged[candidate_id] = candidate
        return list(merged.values())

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

        # Vector search for similar videos (strict pass first)
        search_results = self.vector_db.search_similar_videos(
            query_vector=user_embedding,
            limit=limit,
            score_threshold=0.1
        )

        candidates = []
        for result in search_results:
            candidate = self._record_to_candidate(result)
            if candidate is not None:
                candidates.append(candidate)

        # If strict search produces too few usable candidates, broaden recall.
        min_usable = min(limit, max(10, limit // 4))
        if len(candidates) < min_usable:
            expanded_results = self.vector_db.search_similar_videos(
                query_vector=user_embedding,
                limit=max(limit * 3, 150),
                score_threshold=0.0
            )
            expanded_candidates = []
            for result in expanded_results:
                candidate = self._record_to_candidate(result)
                if candidate is not None:
                    expanded_candidates.append(candidate)
            candidates = self._merge_unique_candidates(candidates, expanded_candidates)
            candidates = sorted(candidates, key=lambda x: float(x.get("score", 0.0)), reverse=True)

        if len(candidates) < limit:
            supplemental = self.get_trending_candidates(limit=limit)
            candidates = self._merge_unique_candidates(candidates, supplemental)
            candidates = sorted(candidates, key=lambda x: float(x.get("score", 0.0)), reverse=True)

        logger.info(f"Generated {len(candidates)} candidates for user {user_id}")
        return candidates[:limit]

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
        if not all_videos:
            return []

        # Build a robust popularity score from interaction signals when available.
        popularity: Dict[str, float] = {}
        if self.interaction_store:
            for video in all_videos:
                payload = video.payload or {}
                external_video_id = str(payload.get("video_id", str(video.id)))
                stats = self.interaction_store.get_item_rating_stats(external_video_id)
                popularity[external_video_id] = (
                    0.65 * float(stats.get("avg_rating", 0.0)) +
                    0.25 * min(float(stats.get("count", 0.0)) / 20.0, 1.0) +
                    0.10 * float(stats.get("completion_rate", 0.0))
                )

        # Sort by computed popularity or payload fallback.
        trending = sorted(
            [v for v in all_videos if self._has_useful_metadata(v.payload or {})],
            key=lambda v: popularity.get(
                (v.payload or {}).get("video_id", str(v.id)),
                (v.payload or {}).get("popularity_score", 0.0)
            ),
            reverse=True
        )[:limit]

        candidates = []
        for video in trending:
            payload = video.payload or {}
            external_video_id = str(payload.get("video_id", str(video.id)))
            candidate = {
                "id": external_video_id,
                "score": popularity.get(external_video_id, payload.get("popularity_score", 0.5)),
                "is_trending": True,
                **payload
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
            if video.payload and self._has_useful_metadata(video.payload):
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
            idx = stable_index(genre, embedding_dim)
            preference_vector[idx] += score * 0.5

        for mood, score in mood_affinity.items():
            idx = stable_index(mood, embedding_dim)
            preference_vector[idx] += score * 0.3

        # Normalize
        norm = np.linalg.norm(preference_vector)
        if norm > 0:
            preference_vector = preference_vector / norm

        return preference_vector

    def _get_random_candidates(self, limit: int) -> List[Dict[str, Any]]:
        """Get random candidates when no user embedding available."""
        # Prefer deterministic trending fallback over random shuffle for quality/stability.
        trending = self.get_trending_candidates(limit=limit)
        if trending:
            return trending

        all_videos = self.vector_db.list_all_videos()
        candidates = []
        for video in all_videos:
            payload = video.payload or {}
            if not self._has_useful_metadata(payload):
                continue
            candidate = {
                "id": payload.get("video_id", str(video.id)),
                "score": 0.5,
                **payload
            }
            candidates.append(candidate)
            if len(candidates) >= limit:
                break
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

    def get_collaborative_candidates(
        self,
        user_id: str,
        limit: int = 100,
        exclude_seen: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Get candidates using collaborative filtering.

        Args:
            user_id: User identifier
            limit: Maximum number of candidates to return
            exclude_seen: Whether to exclude items the user has already seen

        Returns:
            List of collaborative candidates with scores
        """
        if not self.item_cf:
            logger.debug("Item-based CF not available")
            return []

        # Get item-based CF candidates
        item_cf_candidates = self.item_cf.get_candidates(
            user_id=user_id,
            limit=limit,
            exclude_seen=exclude_seen
        )

        # Also get user-based candidates if available
        user_cf_candidates = []
        if self.user_cf:
            user_cf_candidates = self.user_cf.get_candidates(
                user_id=user_id,
                limit=limit // 2,
                exclude_seen=exclude_seen
            )

        # Merge and deduplicate
        seen_ids = set()
        merged = []

        for candidate in item_cf_candidates:
            item_id = candidate.get("id")
            if item_id and item_id not in seen_ids:
                seen_ids.add(item_id)
                merged.append(candidate.copy())

        for candidate in user_cf_candidates:
            item_id = candidate.get("id")
            if item_id and item_id not in seen_ids:
                seen_ids.add(item_id)
                merged.append(candidate.copy())

        # Enrich collaborative candidates with video metadata and confidence signals.
        enriched: List[Dict[str, Any]] = []
        for candidate in merged:
            item_id = candidate.get("id")
            if not item_id:
                continue

            record = self.vector_db.get_video(item_id) if self.vector_db else None
            payload = record.payload if (record and record.payload) else {}
            if not self._has_useful_metadata(payload):
                continue
            external_video_id = str(payload.get("video_id", item_id))

            interaction_conf = 0.0
            rating_conf = 0.0
            if self.interaction_store:
                stats = self.interaction_store.get_item_rating_stats(external_video_id)
                interaction_conf = min(float(stats.get("count", 0.0)) / 20.0, 1.0)
                rating_conf = float(stats.get("avg_rating", 0.0))

            base_score = float(candidate.get("score", 0.0))
            # Slightly favor items with stronger community confidence.
            fused_score = min(1.0, (0.80 * base_score) + (0.15 * rating_conf) + (0.05 * interaction_conf))

            enriched.append({
                **candidate,
                **payload,
                "id": external_video_id,
                "score": fused_score,
                "cf_base_score": base_score,
                "cf_confidence": interaction_conf,
            })

        logger.info(f"Generated {len(enriched)} collaborative candidates for user {user_id}")
        return enriched[:limit]

    def get_seen_items(self, user_id: str) -> Set[str]:
        """
        Get set of items the user has already interacted with.

        Args:
            user_id: User identifier

        Returns:
            Set of video IDs the user has seen
        """
        if not self.interaction_store:
            return set()

        interactions = self.interaction_store.get_user_interactions(
            user_id=user_id,
            limit=1000
        )

        return {i.video_id for i in interactions}

    def get_hybrid_candidates(
        self,
        user_id: str,
        limit: int = 100,
        use_cf: bool = True,
        use_content: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Get candidates using hybrid approach (content + collaborative).

        Args:
            user_id: User identifier
            limit: Maximum number of candidates
            use_cf: Whether to include collaborative candidates
            use_content: Whether to include content-based candidates

        Returns:
            List of hybrid candidates (merging of both sources)
        """
        candidates = []
        seen_ids = set()

        # Get seen items to exclude
        seen_items = self.get_seen_items(user_id)

        # Add content-based candidates
        if use_content:
            content_candidates = self.get_candidates(
                user_id=user_id,
                limit=limit
            )

            for candidate in content_candidates:
                item_id = candidate.get("id")
                if item_id and item_id not in seen_ids:
                    candidate["source"] = "content"
                    candidates.append(candidate)
                    seen_ids.add(item_id)

        # Add collaborative candidates
        if use_cf:
            cf_candidates = self.get_collaborative_candidates(
                user_id=user_id,
                limit=limit,
                exclude_seen=False  # We'll deduplicate manually
            )

            for candidate in cf_candidates:
                item_id = candidate.get("id")
                if item_id and item_id not in seen_ids:
                    candidate["source"] = "collaborative"
                    candidates.append(candidate)
                    seen_ids.add(item_id)
                elif item_id in seen_ids:
                    # Merge scores if candidate exists from content
                    for existing in candidates:
                        if existing.get("id") == item_id:
                            # Average the scores
                            existing["score"] = (
                                existing.get("score", 0.5) +
                                candidate.get("score", 0.5)
                            ) / 2
                            existing["source"] = "hybrid"
                            break

        logger.info(f"Generated {len(candidates)} hybrid candidates for user {user_id}")
        return candidates[:limit]

    def get_user_cold_start_status(self, user_id: str) -> Dict[str, Any]:
        """
        Check if user is in cold-start state.

        Args:
            user_id: User identifier

        Returns:
            Dictionary with cold-start status info
        """
        if not self.interaction_store:
            return {"is_cold_start": True, "interaction_count": 0}

        interaction_count = self.interaction_store.get_interaction_count(user_id=user_id)

        return {
            "is_cold_start": interaction_count < config.cold_start_threshold,
            "interaction_count": interaction_count,
            "threshold": config.cold_start_threshold
        }


def create_candidate_generator(**kwargs) -> CandidateGenerator:
    """Factory function to create CandidateGenerator instance."""
    return CandidateGenerator(**kwargs)
