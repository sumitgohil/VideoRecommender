"""Vector database client for Qdrant."""
from typing import List, Dict, Any, Optional, Tuple
import uuid
from qdrant_client import QdrantClient, models
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter
import numpy as np

from .config import config
from .logger import get_logger

logger = get_logger(__name__)


class VectorDBClient:
    """Client for interacting with Qdrant vector database."""

    # Collection names
    VIDEOS_COLLECTION = "videos"
    USERS_COLLECTION = "users"
    USER_INTERACTIONS_COLLECTION = "user_interactions"
    ITEM_SIMILARITIES_COLLECTION = "item_similarities"
    USER_SIMILARITIES_COLLECTION = "user_similarities"

    def __init__(
        self,
        url: Optional[str] = None,
        port: Optional[int] = None,
        in_memory: bool = False
    ):
        """
        Initialize Qdrant client.

        Args:
            url: Qdrant server URL (default from config)
            port: Qdrant port (default from config)
            in_memory: Use in-memory mode for testing
        """
        self.url = url or config.qdrant_url
        self.port = port or config.qdrant_port

        if in_memory:
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(
                url=self.url,
                port=self.port
            )

        logger.info(f"Connected to Qdrant at {self.url}:{self.port}")

    def ensure_collections(self):
        """Create collections if they don't exist."""
        # Videos collection
        if not self.client.collection_exists(self.VIDEOS_COLLECTION):
            self.client.create_collection(
                collection_name=self.VIDEOS_COLLECTION,
                vectors_config=VectorParams(
                    size=config.embedding_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created collection: {self.VIDEOS_COLLECTION}")

        # Users collection
        if not self.client.collection_exists(self.USERS_COLLECTION):
            self.client.create_collection(
                collection_name=self.USERS_COLLECTION,
                vectors_config=VectorParams(
                    size=config.embedding_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created collection: {self.USERS_COLLECTION}")

        # User interactions collection
        if not self.client.collection_exists(self.USER_INTERACTIONS_COLLECTION):
            self.client.create_collection(
                collection_name=self.USER_INTERACTIONS_COLLECTION,
                vectors_config=VectorParams(
                    size=config.embedding_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created collection: {self.USER_INTERACTIONS_COLLECTION}")

        # Item similarities collection
        if not self.client.collection_exists(self.ITEM_SIMILARITIES_COLLECTION):
            self.client.create_collection(
                collection_name=self.ITEM_SIMILARITIES_COLLECTION,
                vectors_config=VectorParams(
                    size=config.embedding_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created collection: {self.ITEM_SIMILARITIES_COLLECTION}")

        # User similarities collection
        if not self.client.collection_exists(self.USER_SIMILARITIES_COLLECTION):
            self.client.create_collection(
                collection_name=self.USER_SIMILARITIES_COLLECTION,
                vectors_config=VectorParams(
                    size=config.embedding_dim,
                    distance=Distance.COSINE
                )
            )
            logger.info(f"Created collection: {self.USER_SIMILARITIES_COLLECTION}")

    @staticmethod
    def _normalize_embedding_dim(embedding: np.ndarray) -> np.ndarray:
        """Resize embedding to configured dimension (truncate or zero-pad)."""
        arr = np.asarray(embedding, dtype=float).reshape(-1)
        target_dim = config.embedding_dim
        if arr.shape[0] == target_dim:
            return arr
        if arr.shape[0] > target_dim:
            return arr[:target_dim]
        padded = np.zeros(target_dim, dtype=float)
        padded[:arr.shape[0]] = arr
        return padded

    @staticmethod
    def to_point_id(external_id: str) -> str:
        """Convert any string ID to a Qdrant-compatible point ID."""
        try:
            # Preserve already valid UUID IDs as-is.
            return str(uuid.UUID(str(external_id)))
        except (ValueError, TypeError, AttributeError):
            # Deterministic UUID for arbitrary string IDs.
            return str(uuid.uuid5(uuid.NAMESPACE_URL, str(external_id)))

    def upsert_video(
        self,
        video_id: str,
        embedding: np.ndarray,
        payload: Dict[str, Any]
    ) -> bool:
        """
        Insert or update a video embedding.

        Args:
            video_id: Unique video identifier
            embedding: Video embedding vector
            payload: Video metadata (genres, moods, etc.)

        Returns:
            True if successful
        """
        try:
            payload = dict(payload or {})
            normalized_video_id = str(video_id)
            payload.setdefault("video_id", normalized_video_id)
            embedding = self._normalize_embedding_dim(embedding)
            self.client.upsert(
                collection_name=self.VIDEOS_COLLECTION,
                points=[
                    PointStruct(
                        id=self.to_point_id(normalized_video_id),
                        vector=embedding.tolist(),
                        payload=payload
                    )
                ]
            )
            logger.debug(f"Upserted video: {normalized_video_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to upsert video {video_id}: {e}")
            return False

    def upsert_user(
        self,
        user_id: str,
        embedding: np.ndarray,
        payload: Dict[str, Any]
    ) -> bool:
        """
        Insert or update a user embedding.

        Args:
            user_id: Unique user identifier
            embedding: User embedding vector
            payload: User metadata

        Returns:
            True if successful
        """
        try:
            payload = dict(payload or {})
            payload.setdefault("user_id", user_id)
            embedding = self._normalize_embedding_dim(embedding)
            self.client.upsert(
                collection_name=self.USERS_COLLECTION,
                points=[
                    PointStruct(
                        id=self.to_point_id(user_id),
                        vector=embedding.tolist(),
                        payload=payload
                    )
                ]
            )
            logger.debug(f"Upserted user: {user_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to upsert user {user_id}: {e}")
            return False

    def search_similar_videos(
        self,
        query_vector: np.ndarray,
        limit: int = 100,
        score_threshold: Optional[float] = None
    ) -> List[models.Record]:
        """
        Search for similar videos by vector.

        Args:
            query_vector: Query embedding (user or video)
            limit: Maximum number of results
            score_threshold: Minimum similarity score

        Returns:
            List of search results with payloads
        """
        try:
            results = self.client.search(
                collection_name=self.VIDEOS_COLLECTION,
                query_vector=query_vector.tolist(),
                limit=limit,
                score_threshold=score_threshold,
                with_payload=True
            )
            return results
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

    def search_similar_users(
        self,
        query_vector: np.ndarray,
        limit: int = 10,
        score_threshold: Optional[float] = None
    ) -> List[models.Record]:
        """Search for similar users by vector."""
        try:
            results = self.client.search(
                collection_name=self.USERS_COLLECTION,
                query_vector=query_vector.tolist(),
                limit=limit,
                score_threshold=score_threshold,
                with_payload=True
            )
            return results
        except Exception as e:
            logger.error(f"User search failed: {e}")
            return []

    def get_video(self, video_id: str) -> Optional[models.Record]:
        """Get a specific video by ID."""
        try:
            results = self.client.retrieve(
                collection_name=self.VIDEOS_COLLECTION,
                ids=[self.to_point_id(video_id)],
                with_payload=True,
                with_vectors=True
            )
            return results[0] if results else None
        except Exception as e:
            logger.error(f"Failed to get video {video_id}: {e}")
            return None

    def get_user(self, user_id: str) -> Optional[models.Record]:
        """Get a specific user by ID."""
        try:
            results = self.client.retrieve(
                collection_name=self.USERS_COLLECTION,
                ids=[self.to_point_id(user_id)],
                with_payload=True,
                with_vectors=True
            )
            return results[0] if results else None
        except Exception as e:
            logger.error(f"Failed to get user {user_id}: {e}")
            return None

    def scroll_videos(
        self,
        limit: int = 100,
        offset: Optional[int] = None,
        with_payload: bool = True,
        with_vectors: bool = False
    ) -> Tuple[List[models.Record], Optional[int]]:
        """
        Scroll through all videos.

        Returns:
            Tuple of (results, next_offset)
        """
        try:
            results, next_offset = self.client.scroll(
                collection_name=self.VIDEOS_COLLECTION,
                limit=limit,
                offset=offset,
                with_payload=with_payload,
                with_vectors=with_vectors
            )
            return results, next_offset
        except Exception as e:
            logger.error(f"Scroll failed: {e}")
            return [], None

    def delete_video(self, video_id: str) -> bool:
        """Delete a video from the collection."""
        try:
            self.client.delete(
                collection_name=self.VIDEOS_COLLECTION,
                points_selector=[self.to_point_id(video_id)]
            )
            logger.info(f"Deleted video: {video_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete video {video_id}: {e}")
            return False

    def get_collection_info(self, collection: str) -> Optional[Dict[str, Any]]:
        """Get information about a collection."""
        try:
            info = self.client.get_collection(collection)
            return {
                "name": collection,
                "points_count": info.points_count,
                "vectors_count": info.vectors_count,
                "indexed_vectors_count": info.indexed_vectors_count,
            }
        except Exception as e:
            logger.error(f"Failed to get collection info: {e}")
            return None

    def list_all_videos(self) -> List[Dict[str, Any]]:
        """List all videos in the collection."""
        all_videos = []
        offset = None

        while True:
            results, offset = self.scroll_videos(limit=100, offset=offset)
            all_videos.extend(results)
            if offset is None:
                break

        return all_videos

    def clear_collection(self, collection: str) -> bool:
        """Delete all points from a collection."""
        try:
            self.client.delete(collection, selector=models.FilterSelector(filter=Filter()))
            logger.info(f"Cleared collection: {collection}")
            return True
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            return False
