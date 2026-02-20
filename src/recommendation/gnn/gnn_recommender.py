"""GNN-based recommendation service using LightGCN.

This module provides a service for using LightGCN models to generate
graph-based collaborative filtering recommendations.
"""
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from .lightgcn_model import LightGCNModel
from .graph_builder import InteractionGraph, GraphBuilder
from ..interaction_store import InteractionStore
from ...utils.logger import get_logger

logger = get_logger(__name__)


class GNNRecommender:
    """
    GNN-based recommendation service using LightGCN.

    Features:
    - Graph-based collaborative filtering
    - High-order user-item relationship modeling
    - Cold-start item handling via graph structure
    - Item and user embedding extraction
    """

    def __init__(
        self,
        model: Optional[LightGCNModel] = None,
        interaction_graph: Optional[InteractionGraph] = None,
        interaction_store: Optional[InteractionStore] = None
    ):
        """
        Initialize GNN recommender.

        Args:
            model: Trained LightGCN model
            interaction_graph: User-item interaction graph
            interaction_store: Interaction data store
        """
        self.model = model
        self.interaction_graph = interaction_graph
        self.interaction_store = interaction_store

        # Mappings
        self._user_id_to_idx: Dict[str, int] = {}
        self._idx_to_user_id: Dict[int, str] = {}
        self._item_id_to_idx: Dict[str, int] = {}
        self._idx_to_item_id: Dict[int, str] = {}

        if interaction_graph:
            self._user_id_to_idx = interaction_graph.user_id_to_idx.copy()
            self._idx_to_user_id = interaction_graph.idx_to_user_id.copy()
            self._item_id_to_idx = interaction_graph.item_id_to_idx.copy()
            self._idx_to_item_id = interaction_graph.idx_to_item_id.copy()

        logger.info("GNNRecommender initialized")

    def set_mappings(
        self,
        user_id_to_idx: Dict[str, int],
        item_id_to_idx: Dict[str, int]
    ):
        """Set user and item ID mappings."""
        self._user_id_to_idx = user_id_to_idx
        self._item_id_to_idx = item_id_to_idx
        self._idx_to_user_id = {v: k for k, v in user_id_to_idx.items()}
        self._idx_to_item_id = {v: k for k, v in item_id_to_idx.items()}

    def _to_user_idx(self, user_id: str) -> Optional[int]:
        """Convert user ID to index."""
        return self._user_id_to_idx.get(user_id)

    def _to_item_idx(self, item_id: str) -> Optional[int]:
        """Convert item ID to index."""
        return self._item_id_to_idx.get(item_id)

    def _to_user_id(self, idx: int) -> Optional[str]:
        """Convert index to user ID."""
        return self._idx_to_user_id.get(idx)

    def _to_item_id(self, idx: int) -> Optional[str]:
        """Convert index to item ID."""
        return self._idx_to_item_id.get(idx)

    def recommend(
        self,
        user_id: str,
        top_k: int = 100,
        exclude_seen: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Generate GNN-based recommendations for a user.

        Args:
            user_id: User identifier
            top_k: Number of recommendations
            exclude_seen: Whether to exclude seen items

        Returns:
            List of recommended items with scores
        """
        if not self.model:
            logger.warning("No LightGCN model available")
            return []

        user_idx = self._to_user_idx(user_id)
        if user_idx is None:
            logger.debug(f"Unknown user {user_id}")
            return []

        # Get seen items
        exclude_items = None
        if exclude_seen and self.interaction_graph:
            seen_items = self.interaction_graph.get_user_items(user_idx)
            exclude_items = list(seen_items)

        # Get recommendations
        recommendations = self.model.recommend(
            user_id=user_idx,
            top_k=top_k,
            exclude_items=exclude_items
        )

        # Convert back to item IDs
        results = []
        for item_idx, score in recommendations:
            item_id = self._to_item_id(item_idx)
            if item_id:
                results.append({
                    "id": item_id,
                    "score": score,
                    "rec_source": "lightgcn"
                })

        logger.info(f"Generated {len(results)} GNN recommendations for user {user_id}")
        return results

    def predict_score(
        self,
        user_id: str,
        item_id: str
    ) -> float:
        """
        Predict the interaction score for a user-item pair.

        Args:
            user_id: User identifier
            item_id: Item identifier

        Returns:
            Predicted score
        """
        if not self.model:
            return 0.0

        user_idx = self._to_user_idx(user_id)
        item_idx = self._to_item_idx(item_id)

        if user_idx is None or item_idx is None:
            return 0.0

        return self.model.predict(user_idx, item_idx)

    def get_user_embedding(self, user_id: str) -> Optional[np.ndarray]:
        """
        Get the learned embedding for a user.

        Args:
            user_id: User identifier

        Returns:
            User embedding vector or None
        """
        if not self.model:
            return None

        user_idx = self._to_user_idx(user_id)
        if user_idx is None:
            return None

        return self.model.get_user_embedding(user_idx)

    def get_item_embedding(self, item_id: str) -> Optional[np.ndarray]:
        """
        Get the learned embedding for an item.

        Args:
            item_id: Item identifier

        Returns:
            Item embedding vector or None
        """
        if not self.model:
            return None

        item_idx = self._to_item_idx(item_id)
        if item_idx is None:
            return None

        return self.model.get_item_embedding(item_idx)

    def find_similar_items(
        self,
        item_id: str,
        top_k: int = 20
    ) -> List[Tuple[str, float]]:
        """
        Find similar items using learned embeddings.

        Args:
            item_id: Item identifier
            top_k: Number of similar items to return

        Returns:
            List of (item_id, similarity) tuples
        """
        if not self.model:
            return []

        target_idx = self._to_item_idx(item_id)
        if target_idx is None:
            return []

        # Get target embedding
        target_emb = self.model.get_item_embedding(target_idx)
        if target_emb is None:
            return []

        # Get all item embeddings
        similarities = []
        for idx in range(self.model.num_items):
            if idx == target_idx:
                continue

            item_emb = self.model.get_item_embedding(idx)
            if item_emb is None:
                continue

            # Cosine similarity
            similarity = np.dot(target_emb, item_emb) / (
                np.linalg.norm(target_emb) * np.linalg.norm(item_emb) + 1e-8
            )

            similarities.append((idx, similarity))

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)

        # Convert to item IDs
        results = []
        for idx, sim in similarities[:top_k]:
            iid = self._to_item_id(idx)
            if iid:
                results.append((iid, float(sim)))

        return results

    def find_similar_users(
        self,
        user_id: str,
        top_k: int = 20
    ) -> List[Tuple[str, float]]:
        """
        Find similar users using learned embeddings.

        Args:
            user_id: User identifier
            top_k: Number of similar users to return

        Returns:
            List of (user_id, similarity) tuples
        """
        if not self.model:
            return []

        target_idx = self._to_user_idx(user_id)
        if target_idx is None:
            return []

        # Get target embedding
        target_emb = self.model.get_user_embedding(target_idx)
        if target_emb is None:
            return []

        # Get all user embeddings
        similarities = []
        for idx in range(self.model.num_users):
            if idx == target_idx:
                continue

            user_emb = self.model.get_user_embedding(idx)
            if user_emb is None:
                continue

            # Cosine similarity
            similarity = np.dot(target_emb, user_emb) / (
                np.linalg.norm(target_emb) * np.linalg.norm(user_emb) + 1e-8
            )

            similarities.append((idx, similarity))

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)

        # Convert to user IDs
        results = []
        for idx, sim in similarities[:top_k]:
            uid = self._to_user_id(idx)
            if uid:
                results.append((uid, float(sim)))

        return results

    def explain_recommendation(
        self,
        user_id: str,
        item_id: str
    ) -> Dict[str, Any]:
        """
        Generate explanation for a recommendation using graph structure.

        Args:
            user_id: User identifier
            item_id: Recommended item identifier

        Returns:
            Explanation dictionary
        """
        if not self.interaction_graph:
            return {
                "reason": "recommended based on collaborative filtering",
                "method": "gnn"
            }

        user_idx = self._to_user_idx(user_id)
        item_idx = self._to_item_idx(item_id)

        if user_idx is None or item_idx is None:
            return {
                "reason": "recommended for you",
                "method": "gnn"
            }

        explanation = {
            "reason": "based on graph collaborative filtering",
            "method": "lightgcn",
            "factors": []
        }

        # Find common neighbors (users who interacted with similar items)
        user_items = self.interaction_graph.get_user_items(user_idx)
        item_users = self.interaction_graph.get_item_users(item_idx)

        # Find similar users who also liked this item
        similar_user_ids = []
        for other_user_idx in item_users:
            if other_user_idx == user_idx:
                continue

            # Check overlap in items
            other_items = self.interaction_graph.get_user_items(other_user_idx)
            overlap = len(user_items & other_items)

            if overlap > 0:
                other_user_id = self._to_user_id(other_user_idx)
                if other_user_id:
                    similar_user_ids.append((other_user_id, overlap))

        similar_user_ids.sort(key=lambda x: x[1], reverse=True)

        # Find similar items
        similar_items = []
        for other_item_idx in user_items:
            if other_item_idx == item_idx:
                continue

            # Check overlap in users
            other_item_users = self.interaction_graph.get_item_users(other_item_idx)
            overlap = len(item_users & other_item_users)

            if overlap > 0:
                other_item_id = self._to_item_id(other_item_idx)
                if other_item_id:
                    similar_items.append((other_item_id, overlap))

        similar_items.sort(key=lambda x: x[1], reverse=True)

        if similar_user_ids:
            explanation["factors"].append(
                f"users with similar taste also watched this ({len(similar_user_ids)} similar users)"
            )

        if similar_items:
            explanation["factors"].append(
                f"similar to videos you've watched ({len(similar_items)} similar items)"
            )

        explanation["similar_users"] = similar_user_ids[:3]
        explanation["similar_items"] = similar_items[:3]

        return explanation

    def get_graph_statistics(self) -> Dict[str, Any]:
        """Get interaction graph statistics."""
        if not self.interaction_graph:
            return {}

        return self.interaction_graph.get_statistics()

    def handle_new_item(
        self,
        item_id: str,
        similar_items: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Generate recommendations for a new item using similar items.

        For new items with no interaction history, we find users who liked
        similar items and recommend this item to them.

        Args:
            item_id: New item ID
            similar_items: List of similar item IDs

        Returns:
            List of (user_id, score) tuples for targeting
        """
        if not self.model or not self.interaction_graph:
            return []

        # Find users who interacted with similar items
        target_users: Dict[int, float] = {}

        for sim_item_id in similar_items:
            sim_item_idx = self._to_item_idx(sim_item_id)
            if sim_item_idx is None:
                continue

            # Get users who liked this similar item
            users = self.interaction_graph.get_item_users(sim_item_idx)

            for user_idx in users:
                if user_idx not in target_users:
                    target_users[user_idx] = 0.0
                target_users[user_idx] += 1.0

        # Normalize scores
        if target_users:
            max_score = max(target_users.values())
            target_users = {k: v / max_score for k, v in target_users.items()}

        # Convert to user IDs and sort
        results = [
            {"id": self._to_user_id(user_idx), "score": score}
            for user_idx, score in sorted(target_users.items(), key=lambda x: -x[1])
            if self._to_user_id(user_idx)
        ]

        logger.info(f"Found {len(results)} target users for new item {item_id}")

        return results


class GraphCollaborativeFiltering:
    """
    Hybrid recommender combining GNN with traditional CF.

    Uses GNN embeddings to enhance collaborative filtering.
    """

    def __init__(
        self,
        gnn_recommender: Optional[GNNRecommender] = None,
        gnn_weight: float = 0.5
    ):
        """
        Initialize hybrid GNN-CF recommender.

        Args:
            gnn_recommender: GNN recommender instance
            gnn_weight: Weight for GNN scores (0-1)
        """
        self.gnn_recommender = gnn_recommender
        self.gnn_weight = gnn_weight

    def recommend_hybrid(
        self,
        user_id: str,
        cf_recommendations: List[Dict[str, Any]],
        top_k: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Combine GNN and CF recommendations.

        Args:
            user_id: User identifier
            cf_recommendations: CF-based recommendations with scores
            top_k: Number of final recommendations

        Returns:
            Fused recommendation list
        """
        if not self.gnn_recommender:
            return cf_recommendations

        # Get GNN recommendations
        gnn_recs = self.gnn_recommender.recommend(user_id, top_k=top_k * 2)
        gnn_scores = {rec["id"]: rec["score"] for rec in gnn_recs}

        # Combine scores
        fused_scores: Dict[str, Dict[str, Any]] = {}

        # Add CF recommendations
        for rec in cf_recommendations:
            item_id = rec["id"]
            cf_score = rec.get("score", 0.5)
            gnn_score = gnn_scores.get(item_id, 0.5)

            fused_scores[item_id] = {
                "id": item_id,
                "score": (
                    (1 - self.gnn_weight) * cf_score +
                    self.gnn_weight * gnn_score
                ),
                "cf_score": cf_score,
                "gnn_score": gnn_score,
                "rec_source": "hybrid_gnn_cf"
            }

        # Add GNN-only recommendations
        for rec in gnn_recs:
            item_id = rec["id"]
            if item_id not in fused_scores:
                fused_scores[item_id] = {
                    "id": item_id,
                    "score": rec["score"] * self.gnn_weight,
                    "cf_score": 0.0,
                    "gnn_score": rec["score"],
                    "rec_source": "hybrid_gnn_cf"
                }

        # Sort and return top-k
        results = list(fused_scores.values())
        results.sort(key=lambda x: x["score"], reverse=True)

        return results[:top_k]


def create_gnn_recommender(**kwargs) -> GNNRecommender:
    """Factory function to create GNNRecommender."""
    return GNNRecommender(**kwargs)


def create_graph_cf(**kwargs) -> GraphCollaborativeFiltering:
    """Factory function to create GraphCollaborativeFiltering."""
    return GraphCollaborativeFiltering(**kwargs)
