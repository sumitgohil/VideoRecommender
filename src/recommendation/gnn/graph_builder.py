"""Graph builder for constructing user-item interaction graphs.

This module provides utilities for building bipartite graphs from interaction data
for use with Graph Neural Network recommenders like LightGCN.
"""
from typing import List, Dict, Optional, Tuple, Set
from collections import defaultdict
import numpy as np
import torch

from ..interaction_store import InteractionStore
from ...utils.logger import get_logger

logger = get_logger(__name__)


class InteractionGraph:
    """
    User-item interaction graph for GNN-based recommendation.

    Constructs a bipartite graph where:
    - User nodes have indices [0, num_users)
    - Item nodes have indices [num_users, num_users + num_items)
    - Edges represent user-item interactions
    """

    def __init__(
        self,
        num_users: Optional[int] = None,
        num_items: Optional[int] = None,
        user_mapping: Optional[Dict[str, int]] = None,
        item_mapping: Optional[Dict[str, int]] = None
    ):
        """
        Initialize interaction graph.

        Args:
            num_users: Number of unique users
            num_items: Number of unique items
            user_mapping: Mapping from user_id string to index
            item_mapping: Mapping from item_id string to index
        """
        self.num_users = num_users or 0
        self.num_items = num_items or 0

        # Mappings from string IDs to integer indices
        self.user_id_to_idx: Dict[str, int] = user_mapping or {}
        self.idx_to_user_id: Dict[int, str] = {}
        if user_mapping:
            self.idx_to_user_id = {v: k for k, v in user_mapping.items()}

        self.item_id_to_idx: Dict[str, int] = item_mapping or {}
        self.idx_to_item_id: Dict[int, str] = {}
        if item_mapping:
            self.idx_to_item_id = {v: k for k, v in item_mapping.items()}

        # Edge lists
        self.user_to_items: Dict[int, Set[int]] = defaultdict(set)
        self.item_to_users: Dict[int, Set[int]] = defaultdict(set)

        # Edge index for PyG format: (2, num_edges)
        self._edge_index: Optional[torch.Tensor] = None

        logger.info(f"InteractionGraph initialized with {self.num_users} users, {self.num_items} items")

    def add_user(self, user_id: str) -> int:
        """
        Add a user to the graph.

        Args:
            user_id: User identifier string

        Returns:
            Integer index for the user
        """
        if user_id in self.user_id_to_idx:
            return self.user_id_to_idx[user_id]

        idx = self.num_users
        self.user_id_to_idx[user_id] = idx
        self.idx_to_user_id[idx] = user_id
        self.num_users += 1
        self._invalidate_cache()

        return idx

    def add_item(self, item_id: str) -> int:
        """
        Add an item to the graph.

        Args:
            item_id: Item identifier string

        Returns:
            Integer index for the item
        """
        if item_id in self.item_id_to_idx:
            return self.item_id_to_idx[item_id]

        idx = self.num_items
        self.item_id_to_idx[item_id] = idx
        self.idx_to_item_id[idx] = item_id
        self.num_items += 1
        self._invalidate_cache()

        return idx

    def add_interaction(
        self,
        user_id: str,
        item_id: str,
        weight: float = 1.0
    ):
        """
        Add a user-item interaction to the graph.

        Args:
            user_id: User identifier
            item_id: Item identifier
            weight: Interaction weight (e.g., rating, watch time)
        """
        user_idx = self.add_user(user_id)
        item_idx = self.add_item(item_id)

        self.user_to_items[user_idx].add(item_idx)
        self.item_to_users[item_idx].add(user_idx)

        self._invalidate_cache()

    def get_user_idx(self, user_id: str) -> Optional[int]:
        """Get integer index for a user ID."""
        return self.user_id_to_idx.get(user_id)

    def get_item_idx(self, item_id: str) -> Optional[int]:
        """Get integer index for an item ID."""
        return self.item_id_to_idx.get(item_id)

    def get_user_id(self, user_idx: int) -> Optional[str]:
        """Get user ID string from integer index."""
        return self.idx_to_user_id.get(user_idx)

    def get_item_id(self, item_idx: int) -> Optional[str]:
        """Get item ID string from integer index."""
        return self.idx_to_item_id.get(item_idx)

    def get_user_items(self, user_idx: int) -> Set[int]:
        """Get items interacted by a user."""
        return self.user_to_items.get(user_idx, set())

    def get_item_users(self, item_idx: int) -> Set[int]:
        """Get users who interacted with an item."""
        return self.item_to_users.get(item_idx, set())

    def _invalidate_cache(self):
        """Invalidate cached edge index."""
        self._edge_index = None

    def build_edge_index(self) -> torch.Tensor:
        """
        Build edge index tensor for PyTorch Geometric format.

        Returns:
            Edge index tensor of shape (2, num_edges * 2)
            Each edge is stored twice (user->item and item->user) for bipartite graph
        """
        if self._edge_index is not None:
            return self._edge_index

        edges = []
        for user_idx, items in self.user_to_items.items():
            for item_idx in items:
                # User to item edge
                edges.append([user_idx, self.num_users + item_idx])
                # Item to user edge (reverse)
                edges.append([self.num_users + item_idx, user_idx])

        if edges:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long)

        self._edge_index = edge_index
        return edge_index

    def get_edge_index_with_mapping(
        self
    ) -> Tuple[torch.Tensor, Dict[str, int], Dict[str, int]]:
        """
        Get edge index with item ID offset applied.

        Returns:
            Tuple of (edge_index, user_mapping, item_mapping)
        """
        edge_index = self.build_edge_index()

        # Create mapping dictionaries
        user_mapping = self.user_id_to_idx.copy()
        item_mapping = self.item_id_to_idx.copy()

        return edge_index, user_mapping, item_mapping

    def get_statistics(self) -> Dict[str, any]:
        """Get graph statistics."""
        num_edges = sum(len(items) for items in self.user_to_items.values())
        avg_degree = num_edges / self.num_users if self.num_users > 0 else 0
        avg_item_degree = num_edges / self.num_items if self.num_items > 0 else 0

        # Sparsity
        possible_edges = self.num_users * self.num_items
        sparsity = 1.0 - (num_edges / possible_edges) if possible_edges > 0 else 1.0

        return {
            "num_users": self.num_users,
            "num_items": self.num_items,
            "num_edges": num_edges,
            "avg_user_degree": avg_degree,
            "avg_item_degree": avg_item_degree,
            "sparsity": sparsity,
            "density": 1.0 - sparsity
        }

    def filter_by_min_interactions(
        self,
        min_user_interactions: int = 5,
        min_item_interactions: int = 5
    ) -> "InteractionGraph":
        """
        Filter graph to only include users and items with minimum interactions.

        Args:
            min_user_interactions: Minimum number of interactions per user
            min_item_interactions: Minimum number of interactions per item

        Returns:
            Filtered InteractionGraph
        """
        # Find users and items that meet threshold
        valid_users = {
            user_idx for user_idx, items in self.user_to_items.items()
            if len(items) >= min_user_interactions
        }
        valid_items = {
            item_idx for item_idx, users in self.item_to_users.items()
            if len(users) >= min_item_interactions
        }

        # Create new graph with filtered data
        new_graph = InteractionGraph()

        # Add valid users
        for user_idx in sorted(valid_users):
            user_id = self.get_user_id(user_idx)
            if user_id:
                new_graph.add_user(user_id)

        # Add valid items
        for item_idx in sorted(valid_items):
            item_id = self.get_item_id(item_idx)
            if item_id:
                new_graph.add_item(item_id)

        # Add interactions
        for user_idx in valid_users:
            for item_idx in self.user_to_items[user_idx]:
                if item_idx in valid_items:
                    user_id = self.get_user_id(user_idx)
                    item_id = self.get_item_id(item_idx)
                    if user_id and item_id:
                        new_graph.add_interaction(user_id, item_id)

        logger.info(
            f"Filtered graph: {self.num_users}->{new_graph.num_users} users, "
            f"{self.num_items}->{new_graph.num_items} items"
        )

        return new_graph

    def sample_subgraph(
        self,
        num_users: int,
        num_items: int,
        random_state: Optional[int] = None
    ) -> "InteractionGraph":
        """
        Sample a subgraph with specified number of users and items.

        Args:
            num_users: Number of users to sample
            num_items: Number of items to sample
            random_state: Random seed

        Returns:
            Sampled InteractionGraph
        """
        if random_state is not None:
            np.random.seed(random_state)

        # Sample users
        user_indices = list(self.user_to_items.keys())
        sampled_users = set(np.random.choice(
            user_indices,
            min(num_users, len(user_indices)),
            replace=False
        ))

        # Find items connected to sampled users
        connected_items = set()
        for user_idx in sampled_users:
            connected_items.update(self.user_to_items[user_idx])

        # Sample additional items if needed
        item_indices = list(self.item_to_items.keys())
        available_items = set(item_indices) - connected_items

        if len(connected_items) < num_items and available_items:
            additional_items = np.random.choice(
                list(available_items),
                min(num_items - len(connected_items), len(available_items)),
                replace=False
            )
            connected_items.update(additional_items)

        sampled_items = set(list(connected_items)[:num_items])

        # Create new graph
        new_graph = InteractionGraph()

        for user_idx in sampled_users:
            user_id = self.get_user_id(user_idx)
            if user_id:
                new_graph.add_user(user_id)

        for item_idx in sampled_items:
            item_id = self.get_item_id(item_idx)
            if item_id:
                new_graph.add_item(item_id)

        for user_idx in sampled_users:
            for item_idx in self.user_to_items[user_idx]:
                if item_idx in sampled_items:
                    user_id = self.get_user_id(user_idx)
                    item_id = self.get_item_id(item_idx)
                    if user_id and item_id:
                        new_graph.add_interaction(user_id, item_id)

        return new_graph


class GraphBuilder:
    """
    Builder for creating interaction graphs from interaction stores.

    Provides methods to build graphs with various preprocessing steps.
    """

    def __init__(
        self,
        interaction_store: Optional[InteractionStore] = None,
        min_rating: float = 0.3,
        max_interactions_per_user: Optional[int] = None
    ):
        """
        Initialize graph builder.

        Args:
            interaction_store: Interaction data store
            min_rating: Minimum rating to consider as positive interaction
            max_interactions_per_user: Max interactions to include per user
        """
        self.interaction_store = interaction_store
        self.min_rating = min_rating
        self.max_interactions_per_user = max_interactions_per_user

    def build_graph(
        self,
        user_ids: Optional[List[str]] = None,
        item_ids: Optional[List[str]] = None
    ) -> InteractionGraph:
        """
        Build interaction graph from interaction store.

        Args:
            user_ids: Optional list of user IDs to include
            item_ids: Optional list of item IDs to include

        Returns:
            InteractionGraph instance
        """
        graph = InteractionGraph()

        if not self.interaction_store:
            logger.warning("No interaction store available, returning empty graph")
            return graph

        # Get all users if not specified
        if user_ids is None:
            user_ids = self.interaction_store.get_all_user_ids(limit=100000)

        logger.info(f"Building graph from {len(user_ids)} users")

        # Add all items first if specified
        if item_ids:
            for item_id in item_ids:
                graph.add_item(item_id)

        # Add interactions
        for user_id in user_ids:
            interactions = self.interaction_store.get_user_interactions(
                user_id=user_id,
                limit=self.max_interactions_per_user,
                min_rating=self.min_rating
            )

            for interaction in interactions:
                graph.add_interaction(
                    user_id=user_id,
                    item_id=interaction.video_id,
                    weight=interaction.rating_score or 1.0
                )

        stats = graph.get_statistics()
        logger.info(
            f"Built graph: {stats['num_users']} users, {stats['num_items']} items, "
            f"{stats['num_edges']} edges, sparsity={stats['sparsity']:.4f}"
        )

        return graph

    def build_filtered_graph(
        self,
        min_user_interactions: int = 5,
        min_item_interactions: int = 5,
        user_ids: Optional[List[str]] = None
    ) -> InteractionGraph:
        """
        Build graph with filtering by minimum interactions.

        Args:
            min_user_interactions: Minimum interactions per user
            min_item_interactions: Minimum interactions per item
            user_ids: Optional list of user IDs

        Returns:
            Filtered InteractionGraph
        """
        # First build initial graph
        graph = self.build_graph(user_ids=user_ids)

        # Filter by minimum interactions
        graph = graph.filter_by_min_interactions(
            min_user_interactions=min_user_interactions,
            min_item_interactions=min_item_interactions
        )

        return graph

    def build_train_val_test_split(
        self,
        graph: InteractionGraph,
        val_ratio: float = 0.1,
        test_ratio: float = 0.1,
        random_state: int = 42
    ) -> Tuple[InteractionGraph, InteractionGraph, InteractionGraph]:
        """
        Split graph into train, validation, and test sets.

        For recommendation, we split edges (interactions) while keeping
        all users and items in all graphs.

        Args:
            graph: Input interaction graph
            val_ratio: Ratio of validation edges
            test_ratio: Ratio of test edges
            random_state: Random seed

        Returns:
            Tuple of (train_graph, val_graph, test_graph)
        """
        np.random.seed(random_state)

        # Create empty graphs with same users and items
        def create_empty_graph(source: InteractionGraph) -> InteractionGraph:
            new_graph = InteractionGraph(
                user_mapping=source.user_id_to_idx.copy(),
                item_mapping=source.item_id_to_idx.copy()
            )
            return new_graph

        train_graph = create_empty_graph(graph)
        val_graph = create_empty_graph(graph)
        test_graph = create_empty_graph(graph)

        # Split edges for each user
        for user_idx, items in graph.user_to_items.items():
            items_list = list(items)

            if len(items_list) < 3:
                # Not enough interactions to split, put all in train
                for item_idx in items_list:
                    user_id = graph.get_user_id(user_idx)
                    item_id = graph.get_item_id(item_idx)
                    if user_id and item_id:
                        train_graph.add_interaction(user_id, item_id)
                continue

            # Shuffle and split
            np.random.shuffle(items_list)
            n_test = max(1, int(len(items_list) * test_ratio))
            n_val = max(1, int(len(items_list) * val_ratio))

            test_items = items_list[:n_test]
            val_items = items_list[n_test:n_test + n_val]
            train_items = items_list[n_test + n_val:]

            user_id = graph.get_user_id(user_idx)

            for item_idx in train_items:
                item_id = graph.get_item_id(item_idx)
                if user_id and item_id:
                    train_graph.add_interaction(user_id, item_id)

            for item_idx in val_items:
                item_id = graph.get_item_id(item_idx)
                if user_id and item_id:
                    val_graph.add_interaction(user_id, item_id)

            for item_idx in test_items:
                item_id = graph.get_item_id(item_idx)
                if user_id and item_id:
                    test_graph.add_interaction(user_id, item_id)

        logger.info(
            f"Split graph - Train: {train_graph.get_statistics()['num_edges']} edges, "
            f"Val: {val_graph.get_statistics()['num_edges']} edges, "
            f"Test: {test_graph.get_statistics()['num_edges']} edges"
        )

        return train_graph, val_graph, test_graph


def create_graph_builder(**kwargs) -> GraphBuilder:
    """Factory function to create GraphBuilder."""
    return GraphBuilder(**kwargs)


def create_interaction_graph(**kwargs) -> InteractionGraph:
    """Factory function to create InteractionGraph."""
    return InteractionGraph(**kwargs)
