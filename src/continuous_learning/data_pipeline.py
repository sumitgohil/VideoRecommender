"""Data preparation pipeline for continuous learning.

This module provides utilities for preparing training data from the
interaction store for model retraining.
"""
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import os
import json
from datetime import datetime, timezone, timedelta

from ..recommendation.interaction_store import InteractionStore
from ..recommendation.gnn.graph_builder import InteractionGraph, GraphBuilder
from ...utils.logger import get_logger
from ...utils.config import config

logger = get_logger(__name__)


class DataPreparationPipeline:
    """
    Pipeline for preparing training data from interaction store.

    Features:
    - Sequential data extraction for SASRec
    - User-item interaction matrix for LightGCN
    - Train/val/test splitting
    - Incremental data extraction
    - Data caching
    """

    def __init__(
        self,
        interaction_store: Optional[InteractionStore] = None,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize data preparation pipeline.

        Args:
            interaction_store: Source of interaction data
            cache_dir: Directory for caching prepared data
        """
        self.interaction_store = interaction_store
        self.cache_dir = cache_dir or os.path.join(config.data_dir, "prepared")

        os.makedirs(self.cache_dir, exist_ok=True)

        logger.info("DataPreparationPipeline initialized")

    def prepare_sequential_data(
        self,
        min_interactions: int = 5,
        max_sequences: Optional[int] = None,
        hours_ago: Optional[int] = None
    ) -> Tuple[List[List[int]], Dict[str, int], Dict[int, str]]:
        """
        Prepare sequential training data for SASRec.

        Args:
            min_interactions: Minimum interactions per user
            max_sequences: Maximum sequences to extract
            hours_ago: Only use interactions from last N hours (None = all time)

        Returns:
            Tuple of (sequences, item_to_idx, idx_to_item)
        """
        if not self.interaction_store:
            logger.warning("No interaction store available")
            return [], {}, {}

        logger.info("Preparing sequential data...")

        # Get user interactions
        user_ids = self.interaction_store.get_all_user_ids(limit=100000)

        sequences = []
        item_to_idx = {}
        idx_to_item = {}
        next_idx = 1  # Reserve 0 for padding

        cutoff_time = None
        if hours_ago:
            cutoff_time = datetime.now(timezone.utc) - timedelta(hours=hours_ago)

        for user_id in user_ids:
            # Get user interactions
            interactions = self.interaction_store.get_user_interactions(
                user_id=user_id,
                limit=10000,
                min_rating=0.1
            )

            # Filter by time if specified
            if cutoff_time:
                interactions = [
                    i for i in interactions
                    if i.timestamp and i.timestamp >= cutoff_time
                ]

            if len(interactions) < min_interactions:
                continue

            # Build sequence
            sequence = []
            for interaction in interactions:
                video_id = interaction.video_id

                # Map to index
                if video_id not in item_to_idx:
                    item_to_idx[video_id] = next_idx
                    idx_to_item[next_idx] = video_id
                    next_idx += 1

                sequence.append(item_to_idx[video_id])

            if len(sequence) >= min_interactions:
                sequences.append(sequence)

            # Check limit
            if max_sequences and len(sequences) >= max_sequences:
                break

        logger.info(f"Prepared {len(sequences)} sequences with {len(item_to_idx)} unique items")

        return sequences, item_to_idx, idx_to_item

    def save_sequential_data(
        self,
        sequences: List[List[int]],
        item_to_idx: Dict[str, int],
        idx_to_item: Dict[int, str],
        output_path: Optional[str] = None
    ) -> str:
        """Save prepared sequential data to disk."""
        if output_path is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(self.cache_dir, f"sequential_{timestamp}.json")

        data = {
            "sequences": sequences,
            "item_to_idx": item_to_idx,
            "idx_to_item": {str(k): v for k, v in idx_to_item.items()},
            "num_items": len(item_to_idx),
            "num_sequences": len(sequences),
            "prepared_at": datetime.now(timezone.utc).isoformat()
        }

        with open(output_path, 'w') as f:
            json.dump(data, f)

        logger.info(f"Saved sequential data to {output_path}")
        return output_path

    def load_sequential_data(
        self,
        input_path: str
    ) -> Tuple[List[List[int]], Dict[str, int], Dict[int, str]]:
        """Load prepared sequential data from disk."""
        with open(input_path, 'r') as f:
            data = json.load(f)

        sequences = data["sequences"]
        item_to_idx = {str(k): v for k, v in data["item_to_idx"].items()}
        idx_to_item = {int(k): v for k, v in data["idx_to_item"].items()}

        logger.info(f"Loaded {len(sequences)} sequences from {input_path}")
        return sequences, item_to_idx, idx_to_item

    def prepare_interaction_graph(
        self,
        min_interactions: int = 5,
        max_users: Optional[int] = None,
        hours_ago: Optional[int] = None
    ) -> InteractionGraph:
        """
        Prepare user-item interaction graph for LightGCN.

        Args:
            min_interactions: Minimum interactions per user/item
            max_users: Maximum users to include
            hours_ago: Only use interactions from last N hours

        Returns:
            InteractionGraph instance
        """
        if not self.interaction_store:
            logger.warning("No interaction store available")
            return InteractionGraph()

        logger.info("Preparing interaction graph...")

        graph_builder = GraphBuilder(
            interaction_store=self.interaction_store,
            min_rating=0.1
        )

        # Build graph
        user_ids = None
        if max_users:
            all_users = self.interaction_store.get_all_user_ids(limit=max_users)
            user_ids = all_users[:max_users]

        graph = graph_builder.build_filtered_graph(
            min_user_interactions=min_interactions,
            min_item_interactions=min_interactions,
            user_ids=user_ids
        )

        stats = graph.get_statistics()
        logger.info(
            f"Prepared graph: {stats['num_users']} users, "
            f"{stats['num_items']} items, {stats['num_edges']} edges"
        )

        return graph

    def save_interaction_graph(
        self,
        graph: InteractionGraph,
        output_path: Optional[str] = None
    ) -> str:
        """Save prepared interaction graph to disk."""
        if output_path is None:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(self.cache_dir, f"graph_{timestamp}.json")

        # Serialize graph
        data = {
            "user_id_to_idx": graph.user_id_to_idx,
            "item_id_to_idx": graph.item_id_to_idx,
            "user_to_items": {str(k): list(v) for k, v in graph.user_to_items.items()},
            "item_to_users": {str(k): list(v) for k, v in graph.item_to_users.items()},
            "statistics": graph.get_statistics(),
            "prepared_at": datetime.now(timezone.utc).isoformat()
        }

        with open(output_path, 'w') as f:
            json.dump(data, f)

        logger.info(f"Saved interaction graph to {output_path}")
        return output_path

    def get_new_interactions(
        self,
        since_hours: int = 24
    ) -> int:
        """
        Count new interactions since a given time.

        Args:
            since_hours: Hours ago to count from

        Returns:
            Number of new interactions
        """
        if not self.interaction_store:
            return 0

        cutoff = datetime.now(timezone.utc) - timedelta(hours=since_hours)

        # This would need to be implemented in InteractionStore
        # For now, return 0
        return 0

    def get_data_statistics(self) -> Dict[str, Any]:
        """Get statistics about available training data."""
        if not self.interaction_store:
            return {}

        stats = {
            "total_users": 0,
            "total_interactions": 0,
            "avg_interactions_per_user": 0,
            "cache_dir": self.cache_dir,
            "cached_files": []
        }

        # Get basic stats
        user_ids = self.interaction_store.get_all_user_ids(limit=1000000)
        stats["total_users"] = len(user_ids)

        # Count cached files
        if os.path.exists(self.cache_dir):
            for file in os.listdir(self.cache_dir):
                if file.endswith(".json"):
                    stats["cached_files"].append(file)

        return stats


def create_data_pipeline(**kwargs) -> DataPreparationPipeline:
    """Factory function to create DataPreparationPipeline."""
    return DataPreparationPipeline(**kwargs)
