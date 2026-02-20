"""Training script for SASRec sequential recommendation model.

Usage:
    python scripts/train_sasrec.py --data_dir data/ --output_dir models/sasrec/
"""
import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List
import json
import pickle

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.recommendation.sequential import (
    SASRecModel,
    SequentialDataset,
    SASRecTrainer,
    create_sasrec_model,
    create_sasrec_trainer
)
from src.recommendation.interaction_store import InteractionStore
from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_interactions(data_dir: str) -> List[List[int]]:
    """
    Load interaction sequences from file.

    Expected format: Each line is a comma-separated list of item IDs
    representing a user's interaction sequence.

    Args:
        data_dir: Directory containing interaction data

    Returns:
        List of item sequences
    """
    sequences_file = os.path.join(data_dir, "sequences.txt")

    if not os.path.exists(sequences_file):
        # Create dummy data for testing
        logger.warning(f"Sequences file not found, creating dummy data")
        import random
        sequences = []
        for _ in range(1000):
            seq_length = random.randint(5, 50)
            sequence = [random.randint(1, 1000) for _ in range(seq_length)]
            sequences.append(sequence)
        return sequences

    sequences = []
    with open(sequences_file, 'r') as f:
        for line in f:
            items = [int(x.strip()) for x in line.split(',') if x.strip()]
            if items:
                sequences.append(items)

    logger.info(f"Loaded {len(sequences)} sequences from {sequences_file}")
    return sequences


def create_item_mapping(sequences: List[List[int]]) -> Dict[int, int]:
    """
    Create mapping from original item IDs to contiguous indices.

    Args:
        sequences: List of item sequences

    Returns:
        Mapping from original ID to index
    """
    unique_items = set()
    for seq in sequences:
        unique_items.update(seq)

    # Create mapping (reserve 0 for padding)
    item_to_idx = {item: idx + 1 for idx, item in enumerate(sorted(unique_items))}
    idx_to_item = {idx + 1: item for item, idx in item_to_idx.items()}

    logger.info(f"Created mapping for {len(item_to_idx)} unique items")

    return item_to_idx, idx_to_item


def remap_sequences(
    sequences: List[List[int]],
    item_to_idx: Dict[int, int]
) -> List[List[int]]:
    """Remap item IDs using the mapping."""
    remapped = []
    for seq in sequences:
        remapped.append([item_to_idx.get(item, 0) for item in seq])
    return remapped


def main():
    parser = argparse.ArgumentParser(description="Train SASRec model")
    parser.add_argument("--data_dir", type=str, default="data/sequences",
                       help="Directory containing training data")
    parser.add_argument("--output_dir", type=str, default="models/sasrec",
                       help="Directory to save trained model")
    parser.add_argument("--num_items", type=int, default=None,
                       help="Number of unique items (auto-detected if None)")
    parser.add_argument("--d_model", type=int, default=128,
                       help="Model dimension")
    parser.add_argument("--n_heads", type=int, default=4,
                       help="Number of attention heads")
    parser.add_argument("--n_layers", type=int, default=2,
                       help="Number of transformer layers")
    parser.add_argument("--d_ff", type=int, default=512,
                       help="Feed-forward hidden dimension")
    parser.add_argument("--max_len", type=int, default=200,
                       help="Maximum sequence length")
    parser.add_argument("--batch_size", type=int, default=256,
                       help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=0.001,
                       help="Learning rate")
    parser.add_argument("--num_epochs", type=int, default=50,
                       help="Number of training epochs")
    parser.add_argument("--early_stopping", type=int, default=10,
                       help="Early stopping patience")
    parser.add_argument("--train_split", type=float, default=0.8,
                       help="Training data split ratio")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to train on")

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    logger.info(f"Loading data from {args.data_dir}")
    sequences = load_interactions(args.data_dir)

    # Create item mapping
    item_to_idx, idx_to_item = create_item_mapping(sequences)

    # Remap sequences
    sequences = remap_sequences(sequences, item_to_idx)

    # Split data
    split_idx = int(len(sequences) * args.train_split)
    train_sequences = sequences[:split_idx]
    val_sequences = sequences[split_idx:]

    logger.info(f"Train: {len(train_sequences)} sequences, Val: {len(val_sequences)} sequences")

    # Determine num_items
    num_items = args.num_items or max(item_to_idx.values()) + 1

    # Create model
    logger.info("Creating SASRec model...")
    model = create_sasrec_model(
        num_items=num_items,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        max_len=args.max_len,
        dropout=0.2
    )

    # Create datasets
    logger.info("Creating datasets...")
    train_dataset = SequentialDataset(
        train_sequences,
        max_len=args.max_len,
        padding_idx=0
    )
    val_dataset = SequentialDataset(
        val_sequences,
        max_len=args.max_len,
        padding_idx=0
    )

    # Create dataloaders
    import torch
    from torch.utils.data import DataLoader

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    # Create trainer
    device = args.device or config.device
    trainer = create_sasrec_trainer(
        model=model,
        learning_rate=args.learning_rate,
        device=device
    )

    # Train model
    logger.info("Starting training...")
    checkpoint_path = os.path.join(args.output_dir, "best_model.pt")
    history = trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        num_epochs=args.num_epochs,
        early_stopping_patience=args.early_stopping,
        checkpoint_path=checkpoint_path
    )

    # Save mappings
    mappings = {
        "item_to_idx": item_to_idx,
        "idx_to_item": idx_to_item,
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
