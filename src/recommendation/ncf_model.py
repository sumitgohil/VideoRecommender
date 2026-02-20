"""Neural Collaborative Filtering model.

This module implements a Neural Collaborative Filtering (NCF) model combining
Generalized Matrix Factorization (GMF) and Multi-Layer Perceptron (MLP) paths
for learning user-item interactions.
"""
from typing import Dict, List, Optional, Any, Tuple, Set
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class InteractionDataset(Dataset):
    """Dataset for user-item interactions."""

    def __init__(
        self,
        user_ids: List[str],
        item_ids: List[str],
        ratings: List[float],
        user_id_map: Dict[str, int],
        item_id_map: Dict[str, int]
    ):
        """
        Initialize interaction dataset.

        Args:
            user_ids: List of user IDs
            item_ids: List of item IDs
            ratings: List of rating scores
            user_id_map: Mapping from user_id to index
            item_id_map: Mapping from item_id to index
        """
        self.user_indices = torch.tensor([user_id_map[uid] for uid in user_ids], dtype=torch.long)
        self.item_indices = torch.tensor([item_id_map[iid] for iid in item_ids], dtype=torch.long)
        self.ratings = torch.tensor(ratings, dtype=torch.float32)

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        return (
            self.user_indices[idx],
            self.item_indices[idx],
            self.ratings[idx]
        )


class NCFModel(nn.Module):
    """
    Neural Collaborative Filtering model.

    Combines GMF (element-wise multiplication of embeddings) and
    MLP (concatenated embeddings through deep network) paths.
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        hidden_layers: List[int] = None,
        dropout: float = 0.2
    ):
        """
        Initialize NCF model.

        Args:
            num_users: Number of unique users
            num_items: Number of unique items
            embedding_dim: Embedding dimension
            hidden_layers: Hidden layer sizes for MLP path
            dropout: Dropout rate
        """
        super().__init__()

        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim

        # GMF embeddings
        self.user_gmf_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_gmf_embedding = nn.Embedding(num_items, embedding_dim)

        # MLP embeddings (can use different dimension)
        mlp_embedding_dim = embedding_dim
        self.user_mlp_embedding = nn.Embedding(num_users, mlp_embedding_dim)
        self.item_mlp_embedding = nn.Embedding(num_items, mlp_embedding_dim)

        # MLP layers
        if hidden_layers is None:
            hidden_layers = [128, 64, 32]

        mlp_input_dim = mlp_embedding_dim * 2
        mlp_layers = []

        current_dim = mlp_input_dim
        for hidden_dim in hidden_layers:
            mlp_layers.extend([
                nn.Linear(current_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            current_dim = hidden_dim

        self.mlp = nn.Sequential(*mlp_layers)

        # Fusion layer: combines GMF and MLP outputs
        fusion_input_dim = embedding_dim + current_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_layers[-1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_layers[-1], 1),
            nn.Sigmoid()
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights."""
        for embedding in [self.user_gmf_embedding, self.item_gmf_embedding,
                         self.user_mlp_embedding, self.item_mlp_embedding]:
            nn.init.normal_(embedding.weight, mean=0, std=0.01)

    def forward(
        self,
        user_indices: torch.Tensor,
        item_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through NCF model.

        Args:
            user_indices: User index tensor
            item_indices: Item index tensor

        Returns:
            Predicted rating scores
        """
        # GMF path
        user_gmf = self.user_gmf_embedding(user_indices)
        item_gmf = self.item_gmf_embedding(item_indices)
        gmf_output = user_gmf * item_gmf  # Element-wise multiplication

        # MLP path
        user_mlp = self.user_mlp_embedding(user_indices)
        item_mlp = self.item_mlp_embedding(item_indices)
        mlp_input = torch.cat([user_mlp, item_mlp], dim=-1)
        mlp_output = self.mlp(mlp_input)

        # Fusion
        fusion_input = torch.cat([gmf_output, mlp_output], dim=-1)
        output = self.fusion(fusion_input).squeeze(-1)

        return output

    def predict(
        self,
        user_id: int,
        item_id: int
    ) -> float:
        """
        Predict rating for a user-item pair.

        Args:
            user_id: User index
            item_id: Item index

        Returns:
            Predicted rating
        """
        self.eval()
        with torch.no_grad():
            user_tensor = torch.tensor([user_id], dtype=torch.long)
            item_tensor = torch.tensor([item_id], dtype=torch.long)

            if user_tensor >= self.num_users or item_tensor >= self.num_items:
                return 0.0

            prediction = self.forward(user_tensor, item_tensor)
            return float(prediction.item())

    def get_user_embedding(self, user_id: int) -> np.ndarray:
        """Get learned user embedding."""
        self.eval()
        with torch.no_grad():
            user_idx = torch.tensor([user_id], dtype=torch.long)
            if user_idx >= self.num_users:
                return np.zeros(self.embedding_dim)

            gmf_emb = self.user_gmf_embedding(user_idx).cpu().numpy()[0]
            return gmf_emb

    def get_item_embedding(self, item_id: int) -> np.ndarray:
        """Get learned item embedding."""
        self.eval()
        with torch.no_grad():
            item_idx = torch.tensor([item_id], dtype=torch.long)
            if item_idx >= self.num_items:
                return np.zeros(self.embedding_dim)

            gmf_emb = self.item_gmf_embedding(item_idx).cpu().numpy()[0]
            return gmf_emb


class NCFTrainer:
    """Trainer for Neural Collaborative Filtering model."""

    def __init__(
        self,
        model: NCFModel,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        device: Optional[str] = None
    ):
        """
        Initialize NCF trainer.

        Args:
            model: NCF model to train
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
            device: Device to train on
        """
        self.model = model
        self.device = device or config.device
        self.model.to(self.device)

        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.criterion = nn.BCELoss()

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int
    ) -> float:
        """
        Train for one epoch.

        Args:
            dataloader: Training data loader
            epoch: Current epoch number

        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for user_indices, item_indices, ratings in dataloader:
            user_indices = user_indices.to(self.device)
            item_indices = item_indices.to(self.device)
            ratings = ratings.to(self.device)

            # Forward pass
            predictions = self.model(user_indices, item_indices)
            loss = self.criterion(predictions, ratings)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        logger.info(f"Epoch {epoch}: Loss = {avg_loss:.4f}")
        return avg_loss

    def evaluate(
        self,
        dataloader: DataLoader
    ) -> Dict[str, float]:
        """
        Evaluate model on validation data.

        Args:
            dataloader: Validation data loader

        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for user_indices, item_indices, ratings in dataloader:
                user_indices = user_indices.to(self.device)
                item_indices = item_indices.to(self.device)
                ratings = ratings.to(self.device)

                predictions = self.model(user_indices, item_indices)
                loss = self.criterion(predictions, ratings)

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        # Calculate RMSE
        rmse = np.sqrt(avg_loss)

        return {
            "loss": avg_loss,
            "rmse": rmse
        }

    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 20,
        early_stopping_patience: int = 5
    ) -> Dict[str, List[float]]:
        """
        Train the model for multiple epochs.

        Args:
            train_dataloader: Training data loader
            val_dataloader: Optional validation data loader
            num_epochs: Number of epochs to train
            early_stopping_patience: Patience for early stopping

        Returns:
            Dictionary with training history
        """
        history = {
            "train_loss": [],
            "val_loss": []
        }

        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss = self.train_epoch(train_dataloader, epoch)
            history["train_loss"].append(train_loss)

            # Validate
            if val_dataloader:
                val_metrics = self.evaluate(val_dataloader)
                val_loss = val_metrics["loss"]
                history["val_loss"].append(val_loss)

                logger.info(f"Validation Loss = {val_loss:.4f}, RMSE = {val_metrics['rmse']:.4f}")

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        logger.info(f"Early stopping at epoch {epoch}")
                        break
            else:
                patience_counter = 0

        return history


class NCFRecommender:
    """Recommender using trained NCF model."""

    def __init__(
        self,
        model: NCFModel,
        user_id_map: Dict[str, int],
        item_id_map: Dict[str, int],
        reverse_item_map: Dict[int, str],
        device: Optional[str] = None
    ):
        """
        Initialize NCF recommender.

        Args:
            model: Trained NCF model
            user_id_map: Mapping from user_id to index
            item_id_map: Mapping from item_id to index
            reverse_item_map: Mapping from index to item_id
            device: Device for inference
        """
        self.model = model
        self.user_id_map = user_id_map
        self.item_id_map = item_id_map
        self.reverse_item_map = reverse_item_map
        self.device = device or config.device
        self.model.to(self.device)
        self.model.eval()

    def recommend(
        self,
        user_id: str,
        top_k: int = 100,
        exclude_items: Optional[Set[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Generate recommendations for a user.

        Args:
            user_id: User identifier
            top_k: Number of recommendations to return
            exclude_items: Items to exclude from recommendations

        Returns:
            List of recommended items with scores
        """
        if user_id not in self.user_id_map:
            logger.warning(f"User {user_id} not in training data")
            return []

        user_idx = self.user_id_map[user_id]
        exclude_set = exclude_items or set()

        # Score all items
        scores = []
        for item_id, item_idx in self.item_id_map.items():
            if item_id in exclude_set:
                continue

            score = self.model.predict(user_idx, item_idx)
            scores.append({
                "id": item_id,
                "score": score,
                "cf_source": "ncf"
            })

        # Sort by score and return top k
        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]

    def save(self, path: str):
        """Save model and mappings."""
        save_data = {
            "model_state": self.model.state_dict(),
            "num_users": self.model.num_users,
            "num_items": self.model.num_items,
            "embedding_dim": self.model.embedding_dim,
            "user_id_map": self.user_id_map,
            "item_id_map": self.item_id_map,
            "reverse_item_map": self.reverse_item_map
        }
        torch.save(save_data, path)
        logger.info(f"Saved NCF model to {path}")

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "NCFRecommender":
        """Load saved model and create recommender."""
        device = device or config.device
        save_data = torch.load(path, map_location=device)

        # Recreate model
        model = NCFModel(
            num_users=save_data["num_users"],
            num_items=save_data["num_items"],
            embedding_dim=save_data["embedding_dim"]
        )
        model.load_state_dict(save_data["model_state"])
        model.to(device)

        return cls(
            model=model,
            user_id_map=save_data["user_id_map"],
            item_id_map=save_data["item_id_map"],
            reverse_item_map=save_data["reverse_item_map"],
            device=device
        )


def create_ncf_model(
    num_users: int,
    num_items: int,
    **kwargs
) -> NCFModel:
    """Factory function to create NCF model."""
    return NCFModel(num_users, num_items, **kwargs)


def create_ncf_trainer(
    model: NCFModel,
    **kwargs
) -> NCFTrainer:
    """Factory function to create NCF trainer."""
    return NCFTrainer(model, **kwargs)
