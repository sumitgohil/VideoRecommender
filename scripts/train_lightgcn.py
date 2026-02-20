"""Training script for LightGCN graph neural network recommendation model.

Usage:
    python scripts/train_lightgcn.py --data_dir data/ --output_dir models/lightgcn/
"""
import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple
import json
import pickle

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.recommendation.gnn import (
    LightGCNModel,
    BPRDataset,
    LightGCNTrainer,
    InteractionGraph,
    GraphBuilder,
    create_lightgcn_model,
    create_lightgcn_trainer,
    create_graph_builder
)
from src.recommendation.interaction_store import InteractionStore
from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_interactions(data_dir: str) -> Tuple[List[Tuple[str, str]], Dict[str, int], Dict[str, int]]:
    """
    Load user-item interactions from file.

    Expected format: Each line is "user_id,item_id[,rating]"

    Args:
        data_dir: Directory containing interaction data

    Returns:
        Tuple of (interactions, user_mapping, item_mapping)
    """
    interactions_file = os.path.join(data_dir, "interactions.txt")

    if not os.path.exists(interactions_file):
        # Create dummy data for testing
        logger.warning(f"Interactions file not found, creating dummy data")
        import random
        num_users = 1000
        num_items = 5000
        num_interactions = 50000

        interactions = []
        for _ in range(num_interactions):
            user_id = f"user_{random.randint(0, num_users - 1)}"
            item_id = f"item_{random.randint(0, num_items - 1)}"
            interactions.append((user_id, item_id))

        # Create mappings
        user_mapping = {f"user_{i}": i for i in range(num_users)}
        item_mapping = {f"item_{i}": i for i in range(num_items)}

        return interactions, user_mapping, item_mapping

    interactions = []
    user_mapping = {}
    item_mapping = {}
    next_user_idx = 0
    next_item_idx = 0

    with open(interactions_file, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) < 2:
                continue

            user_id = parts[0].strip()
            item_id = parts[1].strip()

            # Create mappings
            if user_id not in user_mapping:
                user_mapping[user_id] = next_user_idx
                next_user_idx += 1

            if item_id not in item_mapping:
                item_mapping[item_id] = next_item_idx
                next_item_idx += 1

            interactions.append((user_id, item_id))

    logger.info(f"Loaded {len(interactions)} interactions from {interactions_file}")
    logger.info(f"Unique users: {len(user_mapping)}, Unique items: {len(item_mapping)}")

    return interactions, user_mapping, item_mapping


def create_user_item_dict(
    interactions: List[Tuple[str, str]],
    user_mapping: Dict[str, int],
    item_mapping: Dict[str, int]
) -> Dict[int, List[int]]:
    """
    Create user->items dictionary from interactions.

    Args:
        interactions: List of (user_id, item_id) tuples
        user_mapping: User ID to index mapping
        item_mapping: Item ID to index mapping

    Returns:
        Dictionary mapping user_idx to list of item_idx
    """
    user_items = {}

    for user_id, item_id in interactions:
        user_idx = user_mapping[user_id]
        item_idx = item_mapping[item_id]

        if user_idx not in user_items:
            user_items[user_idx] = []
        user_items[user_idx].append(item_idx)

    # Remove duplicates
    for user_idx in user_items:
        user_items[user_idx] = list(set(user_items[user_idx]))

    return user_items


def main():
    parser = argparse.ArgumentParser(description="Train LightGCN model")
    parser.add_argument("--data_dir", type=str, default="data/interactions",
                       help="Directory containing training data")
    parser.add_argument("--output_dir", type=str, default="models/lightgcn",
                       help="Directory to save trained model")
    parser.add_argument("--num_users", type=int, default=None,
                       help="Number of unique users (auto-detected if None)")
    parser.add_argument("--num_items", type=int, default=None,
                       help="Number of unique items (auto-detected if None)")
    parser.add_argument("--embedding_dim", type=int, default=64,
                       help="Embedding dimension")
    parser.add_argument("--n_layers", type=int, default=3,
                       help="Number of GNN layers")
    parser.add_argument("--batch_size", type=int, default=2048,
                       help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=0.001,
                       help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.0001,
                       help="Weight decay (L2 regularization)")
    parser.add_argument("--num_epochs", type=int, default=200,
                       help="Number of training epochs")
    parser.add_argument("--early_stopping", type=int, default=20,
                       help="Early stopping patience")
    parser.add_argument("--num_neg_samples", type=int, default=1,
                       help="Number of negative samples per positive")
    parser.add_argument("--min_interactions", type=int, default=5,
                       help="Minimum interactions for users/items to be included")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to train on")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    logger.info(f"Loading data from {args.data_dir}")
    interactions, user_mapping, item_mapping = load_interactions(args.data_dir)

    # Determine num_users and num_items
    num_users = args.num_users or len(user_mapping)
    num_items = args.num_items or len(item_mapping)

    logger.info(f"Training with {num_users} users and {num_items} items")

    # Create user-item dictionary
    user_items = create_user_item_dict(interactions, user_mapping, item_mapping)

    # Filter by minimum interactions
    filtered_user_items = {
        user_idx: items
        for user_idx, items in user_items.items()
        if len(items) >= args.min_interactions
    }

    logger.info(f"Filtered to {len(filtered_user_items)} users with min {args.min_interactions} interactions")

    # Create model
    logger.info("Creating LightGCN model...")
    model = create_lightgcn_model(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=args.embedding_dim,
        n_layers=args.n_layers
    )

    # Build interaction graph
    graph = InteractionGraph(
        user_mapping=user_mapping,
        item_mapping=item_mapping
    )

    # Add interactions to graph
    for user_id, item_id in interactions:
        graph.add_interaction(user_id, item_id)

    # Set graph in model
    edge_index, _, _ = graph.get_edge_index_with_mapping()
    model.set_graph(edge_index, num_users, num_items)

    logger.info(f"Graph set with {edge_index.shape[1]} edges")

    # Create dataset and dataloader
    logger.info("Creating datasets...")
    train_dataset = BPRDataset(
        filtered_user_items,
        num_items=num_items,
        num_neg_samples=args.num_neg_samples
    )

    import torch
    from torch.utils.data import DataLoader

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )

    # Create trainer
    device = args.device or config.device
    trainer = create_lightgcn_trainer(
        model=model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        device=device
    )

    # Train model
    logger.info("Starting training...")
    checkpoint_path = os.path.join(args.output_dir, "best_model.pt")
    history = trainer.train(
        train_dataloader=train_loader,
        val_dataloader=None,  # No validation set for this example
        num_epochs=args.num_epochs,
        early_stopping_patience=args.early_stopping,
        checkpoint_path=checkpoint_path
    )

    # Save mappings
    mappings = {
        "user_mapping": user_mapping,
        "item_mapping": item_mapping,
        "num_users": num_users,
        "num_items": num_items
    }

    mappings_path = os.path.join(args.output_dir, "mappings.pkl")
    with open(mappings_path, 'wb') as f:
        pickle.dump(mappings, f)

    logger.info(f"Saved mappings to {mappings_path}")

    # Save training history
    history_path = os.path.join(args.output_dir, "history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    logger.info(f"Saved training history to {history_path}")
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
