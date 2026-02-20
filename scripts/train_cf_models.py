#!/usr/bin/env python3
"""Training script for collaborative filtering models.

This script trains Neural Collaborative Filtering (NCF) models and
computes item-item similarity matrices for item-based collaborative filtering.
"""
import argparse
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
from torch.utils.data import random_split
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.recommendation.interaction_store import InteractionStore, create_interaction_store
from src.recommendation.ncf_model import (
    NCFModel,
    NCFTrainer,
    NCFRecommender,
    InteractionDataset,
    create_ncf_model,
    create_ncf_trainer
)
from src.recommendation.similarity_computer import SimilarityComputer, create_similarity_computer
from src.utils.vector_db import VectorDBClient
from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def prepare_training_data(interaction_store: InteractionStore) -> Dict:
    """
    Prepare training data from interaction store.

    Args:
        interaction_store: Interaction data store

    Returns:
        Dictionary with training data and mappings
    """
    logger.info("Preparing training data...")

    # Get all user and video IDs
    user_ids = interaction_store.get_all_user_ids(limit=100000)
    video_ids = interaction_store.get_all_video_ids(limit=100000)

    logger.info(f"Found {len(user_ids)} users and {len(video_ids)} videos")

    # Create ID mappings
    user_id_map = {uid: idx for idx, uid in enumerate(user_ids)}
    item_id_map = {vid: idx for idx, vid in enumerate(video_ids)}
    reverse_item_map = {idx: vid for vid, idx in item_id_map.items()}

    # Collect all interactions
    all_user_ids = []
    all_item_ids = []
    all_ratings = []

    for user_id in user_ids:
        interactions = interaction_store.get_user_interactions(
            user_id=user_id,
            limit=1000,
            min_rating=0.1
        )
        for interaction in interactions:
            if interaction.rating_score and interaction.rating_score > 0:
                all_user_ids.append(user_id)
                all_item_ids.append(interaction.video_id)
                all_ratings.append(interaction.rating_score)

    logger.info(f"Collected {len(all_ratings)} positive interactions")

    if len(all_ratings) < 100:
        logger.warning("Insufficient interaction data for training")
        return None

    return {
        "user_ids": all_user_ids,
        "item_ids": all_item_ids,
        "ratings": all_ratings,
        "user_id_map": user_id_map,
        "item_id_map": item_id_map,
        "reverse_item_map": reverse_item_map,
        "num_users": len(user_ids),
        "num_items": len(video_ids)
    }


def train_ncf_model(
    training_data: Dict,
    num_epochs: int = 20,
    batch_size: int = 256,
    test_split: float = 0.2,
    learning_rate: float = 0.001,
    device: str = None
) -> NCFRecommender:
    """
    Train Neural Collaborative Filtering model.

    Args:
        training_data: Prepared training data
        num_epochs: Number of training epochs
        batch_size: Batch size for training
        test_split: Fraction of data for validation
        learning_rate: Learning rate
        device: Device to train on

    Returns:
        Trained NCF recommender
    """
    logger.info("Training NCF model...")

    device = device or config.device

    # Create dataset
    dataset = InteractionDataset(
        user_ids=training_data["user_ids"],
        item_ids=training_data["item_ids"],
        ratings=training_data["ratings"],
        user_id_map=training_data["user_id_map"],
        item_id_map=training_data["item_id_map"]
    )

    # Split into train and validation
    val_size = int(len(dataset) * test_split)
    train_size = len(dataset) - val_size

    if val_size > 0:
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    else:
        train_dataset = dataset
        val_dataset = None

    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = None
    if val_dataset:
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

    # Create model
    model = create_ncf_model(
        num_users=training_data["num_users"],
        num_items=training_data["num_items"],
        embedding_dim=64,
        hidden_layers=[128, 64, 32],
        dropout=0.2
    )

    logger.info(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

    # Create trainer
    trainer = create_ncf_trainer(
        model=model,
        learning_rate=learning_rate,
        device=device
    )

    # Train
    history = trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        num_epochs=num_epochs,
        early_stopping_patience=5
    )

    logger.info("Training completed")

    # Create recommender
    recommender = NCFRecommender(
        model=model,
        user_id_map=training_data["user_id_map"],
        item_id_map=training_data["item_id_map"],
        reverse_item_map=training_data["reverse_item_map"],
        device=device
    )

    return recommender


def compute_similarities(
    interaction_store: InteractionStore,
    limit: int = 50
) -> int:
    """
    Compute and store item similarities.

    Args:
        interaction_store: Interaction data store
        limit: Top K similar items to store

    Returns:
        Number of similarities stored
    """
    logger.info("Computing item similarities...")

    similarity_computer = create_similarity_computer(
        interaction_store=interaction_store
    )

    stored = similarity_computer.store_similarities_batch()

    logger.info(f"Computed and stored similarities for {stored} items")
    return stored


def compute_user_similarities(
    interaction_store: InteractionStore,
    limit: int = 50
) -> int:
    """
    Compute and store user-user similarities.

    Args:
        interaction_store: Interaction data store
        limit: Top K similar users to store

    Returns:
        Number of user rows stored
    """
    logger.info("Computing user similarities...")

    similarity_computer = create_similarity_computer(
        interaction_store=interaction_store
    )

    stored = similarity_computer.store_user_similarities_batch(limit=limit)
    logger.info(f"Computed and stored similarities for {stored} users")
    return stored


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train CF models")
    parser.add_argument(
        "--mode",
        choices=["ncf", "similarities", "user-similarities", "all"],
        default="all",
        help="What to train"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs for NCF"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for training"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/models/ncf_model.pt",
        help="Output path for NCF model"
    )
    parser.add_argument(
        "--similarity-top-k",
        type=int,
        default=50,
        help="Top K similar items to store"
    )
    parser.add_argument(
        "--include-user-similarities",
        action="store_true",
        help="Also compute/store user-user similarities when mode includes similarities"
    )

    args = parser.parse_args()

    # Initialize components
    logger.info("Initializing components...")
    vector_db = VectorDBClient()
    interaction_store = create_interaction_store(vector_db=vector_db)

    # Prepare data
    training_data = prepare_training_data(interaction_store)

    if not training_data:
        logger.error("Failed to prepare training data")
        return 1

    # Train NCF model
    if args.mode in ["ncf", "all"]:
        logger.info(f"Training NCF model for {args.epochs} epochs...")

        recommender = train_ncf_model(
            training_data=training_data,
            num_epochs=args.epochs,
            batch_size=args.batch_size
        )

        # Save model
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        recommender.save(str(output_path))
        logger.info(f"NCF model saved to {output_path}")

    # Compute similarities
    if args.mode in ["similarities", "all"]:
        logger.info("Computing item similarities...")

        from src.utils.config import config
        config.similarity_top_k = args.similarity_top_k

        stored = compute_similarities(interaction_store)
        logger.info(f"Stored similarities for {stored} items")

        if args.include_user_similarities:
            user_stored = compute_user_similarities(
                interaction_store=interaction_store,
                limit=args.similarity_top_k
            )
            logger.info(f"Stored similarities for {user_stored} users")

    if args.mode == "user-similarities":
        user_stored = compute_user_similarities(
            interaction_store=interaction_store,
            limit=args.similarity_top_k
        )
        logger.info(f"Stored similarities for {user_stored} users")

    logger.info("Training completed successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
