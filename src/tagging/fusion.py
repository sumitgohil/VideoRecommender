"""Multi-modal tag fusion combining visual, audio, and text classifications."""
from typing import Dict, List, Any, Optional
import numpy as np

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class TagFusion:
    """
    Fuse tags from multiple modalities (visual, audio, text) into final tags.
    """

    def __init__(
        self,
        visual_weight: float = 0.4,
        audio_weight: float = 0.2,
        text_weight: float = 0.4,
        confidence_threshold: float = 0.3
    ):
        """
        Initialize tag fusion module.

        Args:
            visual_weight: Weight for visual classifications
            audio_weight: Weight for audio classifications
            text_weight: Weight for text classifications
            confidence_threshold: Minimum score for tags to be included
        """
        self.visual_weight = visual_weight
        self.audio_weight = audio_weight
        self.text_weight = text_weight
        self.confidence_threshold = confidence_threshold

        # Normalize weights
        total = visual_weight + audio_weight + text_weight
        self.visual_weight /= total
        self.audio_weight /= total
        self.text_weight /= total

        logger.info(f"TagFusion weights - visual: {self.visual_weight:.2f}, "
                   f"audio: {self.audio_weight:.2f}, text: {self.text_weight:.2f}")

    def fuse_tags(
        self,
        visual_tags: Dict[str, Dict[str, float]],
        audio_tags: Dict[str, Dict[str, float]],
        text_tags: Dict[str, Dict[str, float]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Fuse tags from all modalities.

        Args:
            visual_tags: Results from VisualTagger
            audio_tags: Results from AudioTagger
            text_tags: Results from TextTagger

        Returns:
            Fused tags dictionary
        """
        result = {
            "genres": {},
            "moods": {},
            "topics": {}
        }

        # Fuse genres
        result["genres"] = self._fuse_category(
            visual_tags.get("genres", {}),
            audio_tags.get("genres", {}),
            text_tags.get("genres", {})
        )

        # Fuse moods
        result["moods"] = self._fuse_category(
            visual_tags.get("moods", {}),
            audio_tags.get("audio_moods", {}),
            text_tags.get("moods", {})
        )

        # Topics (mainly from text, with some visual input)
        topics = text_tags.get("topics", [])

        # Add visual genres as topics if high confidence
        for genre, score in visual_tags.get("genres", {}).items():
            if score > 0.7 and genre not in topics:
                topics.append(genre)

        result["topics"] = topics[:10]

        logger.debug(f"Fused {len(result['genres'])} genres, "
                    f"{len(result['moods'])} moods, {len(result['topics'])} topics")

        return result

    def _fuse_category(
        self,
        visual: Dict[str, float],
        audio: Dict[str, float],
        text: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Fuse a single category from all modalities.

        Args:
            visual: Visual scores
            audio: Audio scores
            text: Text scores

        Returns:
            Fused scores dictionary
        """
        fused = {}

        all_tags = set(visual.keys()) | set(audio.keys()) | set(text.keys())

        for tag in all_tags:
            score = 0.0
            score += visual.get(tag, 0.0) * self.visual_weight
            score += audio.get(tag, 0.0) * self.audio_weight
            score += text.get(tag, 0.0) * self.text_weight

            if score >= self.confidence_threshold:
                fused[tag] = round(score, 3)

        return fused

    def fuse_with_embeddings(
        self,
        visual_tags: Dict[str, Dict[str, float]],
        audio_tags: Dict[str, Dict[str, float]],
        text_tags: Dict[str, Dict[str, float]],
        visual_embedding: np.ndarray,
        audio_embedding: Optional[np.ndarray] = None,
        text_embedding: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Fuse tags and combine embeddings.

        Args:
            visual_tags: Visual classification tags
            audio_tags: Audio classification tags
            text_tags: Text classification tags
            visual_embedding: Visual embedding vector
            audio_embedding: Optional audio embedding
            text_embedding: Optional text embedding

        Returns:
            Dictionary with fused tags and combined embedding
        """
        # Fuse tags
        fused_tags = self.fuse_tags(visual_tags, audio_tags, text_tags)

        # Combine embeddings
        combined_embedding = self._combine_embeddings(
            visual_embedding,
            audio_embedding,
            text_embedding
        )

        return {
            "tags": fused_tags,
            "embedding": combined_embedding
        }

    def _combine_embeddings(
        self,
        visual: np.ndarray,
        audio: Optional[np.ndarray] = None,
        text: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Combine embeddings from multiple modalities.

        Args:
            visual: Visual embedding
            audio: Optional audio embedding
            text: Optional text embedding

        Returns:
            Combined embedding vector
        """
        embeddings = [visual]

        if audio is not None and audio.shape[0] > 0:
            embeddings.append(audio)

        if text is not None and text.shape[0] > 0:
            embeddings.append(text)

        # Normalize all embeddings
        normalized = []
        for emb in embeddings:
            norm = np.linalg.norm(emb)
            if norm > 0:
                normalized.append(emb / norm)
            else:
                normalized.append(emb)

        # Concatenate or average based on dimensions
        if len(normalized) == 1:
            return normalized[0]

        # Average if same dimension
        if all(e.shape == normalized[0].shape for e in normalized):
            result = np.mean(normalized, axis=0)
            return result / np.linalg.norm(result)

        # Concatate if different dimensions
        result = np.concatenate(normalized)

        # Project to target dimension if needed
        target_dim = config.embedding_dim
        if result.shape[0] > target_dim:
            # Truncate
            result = result[:target_dim]
        elif result.shape[0] < target_dim:
            # Pad with zeros
            padded = np.zeros(target_dim)
            padded[:result.shape[0]] = result
            result = padded

        return result / np.linalg.norm(result)

    def rank_tags(
        self,
        tags: Dict[str, Dict[str, float]],
        top_k: int = 5
    ) -> Dict[str, List[tuple]]:
        """
        Get top-k tags for each category.

        Args:
            tags: Fused tags dictionary
            top_k: Number of top tags to return

        Returns:
            Dictionary with top tags as (tag, score) tuples
        """
        ranked = {}

        for category, tag_dict in tags.items():
            if isinstance(tag_dict, dict):
                sorted_tags = sorted(
                    tag_dict.items(),
                    key=lambda x: x[1],
                    reverse=True
                )
                ranked[category] = sorted_tags[:top_k]
            elif isinstance(tag_dict, list):
                ranked[category] = tag_dict[:top_k]

        return ranked

    def create_tag_summary(
        self,
        tags: Dict[str, Dict[str, float]],
        max_per_category: int = 3
    ) -> str:
        """
        Create a human-readable tag summary.

        Args:
            tags: Fused tags
            max_per_category: Max tags per category to include

        Returns:
            Summary string
        """
        summary_parts = []

        # Top genres
        genres = sorted(
            tags.get("genres", {}).items(),
            key=lambda x: x[1],
            reverse=True
        )[:max_per_category]

        if genres:
            genres_str = ", ".join([g for g, _ in genres])
            summary_parts.append(f"Genres: {genres_str}")

        # Top moods
        moods = sorted(
            tags.get("moods", {}).items(),
            key=lambda x: x[1],
            reverse=True
        )[:max_per_category]

        if moods:
            moods_str = ", ".join([m for m, _ in moods])
            summary_parts.append(f"Moods: {moods_str}")

        # Topics
        topics = tags.get("topics", [])[:max_per_category]
        if topics:
            topics_str = ", ".join(topics)
            summary_parts.append(f"Topics: {topics_str}")

        return " | ".join(summary_parts)

    def adjust_weights(
        self,
        visual: Optional[float] = None,
        audio: Optional[float] = None,
        text: Optional[float] = None
    ):
        """
        Adjust fusion weights dynamically.

        Args:
            visual: New visual weight
            audio: New audio weight
            text: New text weight
        """
        if visual is not None:
            self.visual_weight = visual
        if audio is not None:
            self.audio_weight = audio
        if text is not None:
            self.text_weight = text

        # Renormalize
        total = self.visual_weight + self.audio_weight + self.text_weight
        self.visual_weight /= total
        self.audio_weight /= total
        self.text_weight /= total

        logger.info(f"Adjusted weights - visual: {self.visual_weight:.2f}, "
                   f"audio: {self.audio_weight:.2f}, text: {self.text_weight:.2f}")


def create_tag_fusion(**kwargs) -> TagFusion:
    """Factory function to create TagFusion instance."""
    return TagFusion(**kwargs)
