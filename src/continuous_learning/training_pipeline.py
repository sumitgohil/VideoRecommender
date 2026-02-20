"""Training pipeline for continuous model retraining.

This module orchestrates the complete training pipeline for each model type.
"""
from typing import Dict, Optional, Any
import os
import asyncio
from datetime import datetime, timezone

from .model_registry import ModelRegistry, ModelType
from .data_pipeline import DataPreparationPipeline
from ...utils.logger import get_logger
from ...utils.config import config

logger = get_logger(__name__)


class TrainingPipeline:
    """
    Orchestrates the complete training pipeline for model retraining.

    Features:
    - Data preparation
    - Model training
    - Validation
    - Model registration
    - Automatic promotion
    """

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        data_pipeline: Optional[DataPreparationPipeline] = None
    ):
        """
        Initialize training pipeline.

        Args:
            registry: Model registry for tracking models
            data_pipeline: Data preparation pipeline
        """
        self.registry = registry or ModelRegistry()
        self.data_pipeline = data_pipeline or DataPreparationPipeline()

        # Training configurations
        self._training_configs = {
            ModelType.SASREC: {
                "epochs": 20,
                "batch_size": 256,
                "learning_rate": 0.001,
                "early_stopping": 10
            },
            ModelType.LIGHTGCN: {
                "epochs": 100,
                "batch_size": 2048,
                "learning_rate": 0.001,
                "weight_decay": 0.0001
            }
        }

        logger.info("TrainingPipeline initialized")

    async def train_sasrec(
        self,
        output_dir: Optional[str] = None,
        config_override: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Train SASRec model.

        Args:
            output_dir: Directory to save trained model
            config_override: Override default training config

        Returns:
            Model ID if successful
        """
        logger.info("Starting SASRec training pipeline...")

        try:
            from ..recommendation.sequential import (
                SASRecModel,
                SequentialDataset,
                SASRecTrainer,
                create_sasrec_model
            )
            import torch
            from torch.utils.data import DataLoader

            # Prepare data
            sequences, item_to_idx, idx_to_item = self.data_pipeline.prepare_sequential_data(
                min_interactions=5,
                hours_ago=168  # Last week of data
            )

            if not sequences:
                logger.warning("No sequential data available")
                return None

            # Get config
            train_config = self._training_configs[ModelType.SASREC].copy()
            if config_override:
                train_config.update(config_override)

            # Split data
            split_idx = int(len(sequences) * 0.8)
            train_sequences = sequences[:split_idx]
            val_sequences = sequences[split_idx:]

            # Create datasets
            num_items = len(item_to_idx) + 1
            max_len = 200

            train_dataset = SequentialDataset(train_sequences, max_len=max_len)
            val_dataset = SequentialDataset(val_sequences, max_len=max_len)

            train_loader = DataLoader(train_dataset, batch_size=train_config["batch_size"], shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=train_config["batch_size"])

            # Create model
            model = create_sasrec_model(
                num_items=num_items,
                d_model=128,
                n_heads=4,
                n_layers=2,
                max_len=max_len
            )

            # Create trainer
            device = config.device
            trainer = SASRecTrainer(model, learning_rate=train_config["learning_rate"], device=device)

            # Train
            output_dir = output_dir or os.path.join(config.models_dir, "sasrec")
            os.makedirs(output_dir, exist_ok=True)

            checkpoint_path = os.path.join(output_dir, "latest.pt")

            history = trainer.train(
                train_dataloader=train_loader,
                val_dataloader=val_loader,
                num_epochs=train_config["epochs"],
                early_stopping_patience=train_config["early_stopping"],
                checkpoint_path=checkpoint_path
            )

            # Get final metrics
            val_metrics = trainer.evaluate(val_loader)
            metrics = {
                "val_loss": val_metrics.get("loss", 0),
                "recall@10": val_metrics.get("recall@10", 0),
                "ndcg@10": val_metrics.get("ndcg@10", 0)
            }

            # Register model
            version = self.registry.get_latest_model(ModelType.SASREC)
            next_version = (version.version + 1) if version else 1

            model_id = self.registry.register_model(
                model_type=ModelType.SASREC,
                version=next_version,
                metrics=metrics,
                config=train_config,
                model_path=checkpoint_path,
                notes=f"Trained with {len(sequences)} sequences"
            )

            logger.info(f"SASRec training completed: {model_id}")
            return model_id

        except Exception as e:
            logger.error(f"SASRec training failed: {e}")
            return None

    async def train_lightgcn(
        self,
        output_dir: Optional[str] = None,
        config_override: Optional[Dict[str, Any]] = None
    ) -> Optional[str]:
        """
        Train LightGCN model.

        Args:
            output_dir: Directory to save trained model
            config_override: Override default training config

        Returns:
            Model ID if successful
        """
        logger.info("Starting LightGCN training pipeline...")

        try:
            from ..recommendation.gnn import (
                LightGCNModel,
                BPRDataset,
                LightGCNTrainer,
                create_lightgcn_model
            )
            import torch
            from torch.utils.data import DataLoader

            # Prepare data
            graph = self.data_pipeline.prepare_interaction_graph(
                min_interactions=5,
                hours_ago=168  # Last week of data
            )

            if graph.num_users == 0 or graph.num_items == 0:
                logger.warning("No interaction data available")
                return None

            # Get config
            train_config = self._training_configs[ModelType.LIGHTGCN].copy()
            if config_override:
                train_config.update(config_override)

            # Build user-items dictionary
            user_items = {}
            for user_idx, items in graph.user_to_items.items():
                user_items[user_idx] = list(items)

            # Create dataset
            dataset = BPRDataset(
                user_items,
                num_items=graph.num_items,
                num_neg_samples=1
            )

            loader = DataLoader(dataset, batch_size=train_config["batch_size"], shuffle=True)

            # Create model
            model = create_lightgcn_model(
                num_users=graph.num_users,
                num_items=graph.num_items,
                embedding_dim=64,
                n_layers=3
            )

            # Set graph
            edge_index, _, _ = graph.get_edge_index_with_mapping()
            model.set_graph(edge_index, graph.num_users, graph.num_items)

            # Create trainer
            device = config.device
            trainer = LightGCNTrainer(
                model,
                learning_rate=train_config["learning_rate"],
                weight_decay=train_config["weight_decay"],
                device=device
            )

            # Train
            output_dir = output_dir or os.path.join(config.models_dir, "lightgcn")
            os.makedirs(output_dir, exist_ok=True)

            checkpoint_path = os.path.join(output_dir, "latest.pt")

            history = trainer.train(
                train_dataloader=loader,
                val_dataloader=None,
                num_epochs=train_config["epochs"],
                early_stopping_patience=20,
                checkpoint_path=checkpoint_path
            )

            # Get final metrics
            metrics = {
                "train_loss": history["train_loss"][-1] if history["train_loss"] else 0
            }

            # Register model
            version = self.registry.get_latest_model(ModelType.LIGHTGCN)
            next_version = (version.version + 1) if version else 1

            model_id = self.registry.register_model(
                model_type=ModelType.LIGHTGCN,
                version=next_version,
                metrics=metrics,
                config=train_config,
                model_path=checkpoint_path,
                notes=f"Trained with {graph.num_users} users, {graph.num_items} items, {graph.get_statistics()['num_edges']} edges"
            )

            logger.info(f"LightGCN training completed: {model_id}")
            return model_id

        except Exception as e:
            logger.error(f"LightGCN training failed: {e}")
            return None

    async def train_model(
        self,
        model_type: ModelType,
        **kwargs
    ) -> Optional[str]:
        """
        Train a model by type.

        Args:
            model_type: Type of model to train
            **kwargs: Additional arguments for training

        Returns:
            Model ID if successful
        """
        if model_type == ModelType.SASREC:
            return await self.train_sasrec(**kwargs)
        elif model_type == ModelType.LIGHTGCN:
            return await self.train_lightgcn(**kwargs)
        else:
            logger.warning(f"Training not implemented for {model_type.value}")
            return None


def create_training_pipeline(**kwargs) -> TrainingPipeline:
    """Factory function to create TrainingPipeline."""
    return TrainingPipeline(**kwargs)
