"""LightGCN: Lightweight Graph Convolutional Network for recommendation.

Based on the paper "LightGCN: Simplifying and Powering Graph Convolution Network
for Recommendation" by He et al. (SIGIR 2020).

Key features:
- Simplifies GCN by removing feature transformation and nonlinear activation
- Uses only neighborhood aggregation for final embeddings
- More efficient and better performance than traditional GCNs
- Layer combination weights for final embedding
"""
from typing import List, Dict, Optional, Tuple
import numpy as np
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.sparse import FloatTensor as SparseTensor

from ...utils.config import config
from ...utils.logger import get_logger

logger = get_logger(__name__)


class LightGCNModel(nn.Module):
    """
    Lightweight Graph Convolutional Network for recommendation.

    Architecture:
    1. User and item embeddings
    2. LightGCN layers (neighbor aggregation only)
    3. Layer combination with learnable weights
    4. Final prediction via dot product
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        n_layers: int = 3,
        alpha: Optional[float] = None
    ):
        """
        Initialize LightGCN model.

        Args:
            num_users: Number of unique users
            num_items: Number of unique items
            embedding_dim: Embedding dimension
            n_layers: Number of LightGCN layers
            alpha: Layer combination weight (None for learnable)
        """
        super().__init__()

        self.num_users = num_users
        self.num_items = num_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers

        # User and item embeddings
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)

        # Layer combination weights
        if alpha is None:
            # Learnable layer weights
            self.alpha = nn.Parameter(torch.ones(n_layers + 1) / (n_layers + 1))
        else:
            # Fixed alpha (e.g., 1/(K+1) for uniform)
            self.register_buffer('alpha', torch.ones(n_layers + 1) * alpha)

        # Initialize weights
        self._init_weights()

        # Cached adjacency matrix
        self._edge_index: Optional[torch.Tensor] = None
        self._edge_weight: Optional[torch.Tensor] = None

    def _init_weights(self):
        """Initialize model weights."""
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def _convert_to_laplacian_norm(
        self,
        edge_index: torch.Tensor,
        num_users: int,
        num_items: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert edge index to symmetric normalized Laplacian.

        For LightGCN, we use:
        L_norm = D^-0.5 * A * D^-0.5

        where A is the adjacency matrix and D is the degree matrix.

        Args:
            edge_index: Edge indices of shape (2, num_edges)
            num_users: Number of users
            num_items: Number of items

        Returns:
            Normalized edge index and edge weights
        """
        num_nodes = num_users + num_items
        device = edge_index.device

        # Create adjacency matrix
        row, col = edge_index[0], edge_index[1]

        # Compute degree
        degree = torch.zeros(num_nodes, device=device)
        degree.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float))

        # D^-0.5
        deg_inv_sqrt = torch.pow(degree, -0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0

        # Edge weights: D^-0.5 * A * D^-0.5
        edge_weight = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        return edge_index, edge_weight

    def set_graph(
        self,
        edge_index: torch.Tensor,
        num_users: int,
        num_items: int
    ):
        """
        Set the graph structure (adjacency matrix).

        Args:
            edge_index: Edge indices of shape (2, num_edges)
                       edge_index[0] = user/item indices
                       edge_index[1] = item/user indices
            num_users: Number of users
            num_items: Number of items
        """
        self._edge_index, self._edge_weight = self._convert_to_laplacian_norm(
            edge_index, num_users, num_items
        )
        logger.info(f"Set graph with {edge_index.shape[1]} edges")

    def _propagate_layers(
        self,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
        user_emb: torch.Tensor,
        item_emb: torch.Tensor
    ) -> List[torch.Tensor]:
        """
        Perform LightGCN propagation through multiple layers.

        Args:
            edge_index: Edge indices
            edge_weight: Normalized edge weights
            user_emb: User embeddings
            item_emb: Item embeddings

        Returns:
            List of embeddings from each layer
        """
        all_emb = []
        all_emb.append(torch.cat([user_emb, item_emb], dim=0))

        # Concatenate user and item embeddings
        emb = torch.cat([user_emb, item_emb], dim=0)

        for _ in range(self.n_layers):
            # Aggregate neighborhood
            # emb = D^-0.5 * A * D^-0.5 * emb
            row, col = edge_index
            out = torch.zeros_like(emb)

            # Scatter add for each source node
            out.index_add_(
                0,
                col,
                emb[row] * edge_weight.unsqueeze(1)
            )

            emb = out
            all_emb.append(emb.clone())

        return all_emb

    def forward(
        self,
        user_indices: torch.Tensor,
        item_indices: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass through LightGCN.

        Args:
            user_indices: User indices of shape (batch_size,)
            item_indices: Item indices of shape (batch_size,)
            edge_index: Edge indices (uses cached if None)
            edge_weight: Edge weights (uses cached if None)

        Returns:
            Predicted scores of shape (batch_size,)
        """
        # Use cached graph if not provided
        if edge_index is None:
            edge_index = self._edge_index
        if edge_weight is None:
            edge_weight = self._edge_weight

        if edge_index is None or edge_weight is None:
            raise RuntimeError("Graph not set. Call set_graph() first.")

        # Get initial embeddings
        user_emb = self.user_embedding.weight
        item_emb = self.item_embedding.weight

        # Propagate through layers
        all_emb = self._propagate_layers(edge_index, edge_weight, user_emb, item_emb)

        # Combine layers with learned weights
        # Normalize alpha to sum to 1
        alpha_normalized = F.softmax(self.alpha, dim=0)

        final_emb = torch.zeros_like(all_emb[0])
        for i, emb in enumerate(all_emb):
            final_emb = final_emb + alpha_normalized[i] * emb

        # Split back into user and item embeddings
        final_user_emb = final_emb[:self.num_users]
        final_item_emb = final_emb[self.num_users:]

        # Get embeddings for specific users and items
        user_emb_lookup = final_user_emb[user_indices]
        item_emb_lookup = final_item_emb[item_indices]

        # Dot product for prediction
        scores = (user_emb_lookup * item_emb_lookup).sum(dim=-1)

        return scores

    def predict(
        self,
        user_id: int,
        item_id: int
    ) -> float:
        """
        Predict score for a user-item pair.

        Args:
            user_id: User index
            item_id: Item index

        Returns:
            Predicted score
        """
        self.eval()
        with torch.no_grad():
            user_tensor = torch.tensor([user_id], dtype=torch.long).to(self.user_embedding.weight.device)
            item_tensor = torch.tensor([item_id], dtype=torch.long).to(self.item_embedding.weight.device)

            if user_id >= self.num_users or item_id >= self.num_items:
                return 0.0

            score = self.forward(user_tensor, item_tensor)
            return float(score.item())

    def get_user_embedding(self, user_id: int) -> np.ndarray:
        """Get the final embedding for a user."""
        self.eval()
        with torch.no_grad():
            if self._edge_index is None:
                raise RuntimeError("Graph not set")

            all_emb = self._propagate_layers(
                self._edge_index,
                self._edge_weight,
                self.user_embedding.weight,
                self.item_embedding.weight
            )

            alpha_normalized = F.softmax(self.alpha, dim=0)
            final_emb = torch.zeros_like(all_emb[0])
            for i, emb in enumerate(all_emb):
                final_emb = final_emb + alpha_normalized[i] * emb

            user_emb = final_emb[:self.num_users]
            return user_emb[user_id].cpu().numpy()

    def get_item_embedding(self, item_id: int) -> np.ndarray:
        """Get the final embedding for an item."""
        self.eval()
        with torch.no_grad():
            if self._edge_index is None:
                raise RuntimeError("Graph not set")

            all_emb = self._propagate_layers(
                self._edge_index,
                self._edge_weight,
                self.user_embedding.weight,
                self.item_embedding.weight
            )

            alpha_normalized = F.softmax(self.alpha, dim=0)
            final_emb = torch.zeros_like(all_emb[0])
            for i, emb in enumerate(all_emb):
                final_emb = final_emb + alpha_normalized[i] * emb

            item_emb = final_emb[self.num_users:]
            return item_emb[item_id].cpu().numpy()

    def recommend(
        self,
        user_id: int,
        top_k: int = 100,
        exclude_items: Optional[List[int]] = None
    ) -> List[Tuple[int, float]]:
        """
        Generate top-K recommendations for a user.

        Args:
            user_id: User index
            top_k: Number of recommendations
            exclude_items: Items to exclude

        Returns:
            List of (item_id, score) tuples
        """
        self.eval()
        with torch.no_grad():
            if user_id >= self.num_users:
                return []

            # Get all item predictions
            device = self.user_embedding.weight.device
            user_tensor = torch.tensor([user_id], dtype=torch.long, device=device).expand(self.num_items)
            item_tensor = torch.arange(self.num_items, dtype=torch.long, device=device)

            scores = self.forward(user_tensor, item_tensor)
            scores_np = scores.cpu().numpy()

            # Set excluded items to -inf
            if exclude_items:
                for item_id in exclude_items:
                    if 0 <= item_id < len(scores_np):
                        scores_np[item_id] = float('-inf')

            # Get top-k
            top_indices = np.argsort(-scores_np)[:top_k]
            recommendations = [
                (int(idx), float(scores_np[idx]))
                for idx in top_indices
                if scores_np[idx] > float('-inf')
            ]

            return recommendations

    def compute_bpr_loss(
        self,
        user_indices: torch.Tensor,
        pos_item_indices: torch.Tensor,
        neg_item_indices: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute Bayesian Personalized Ranking (BPR) loss.

        BPR loss: -log(sigmoid(pos_score - neg_score))

        Args:
            user_indices: User indices
            pos_item_indices: Positive item indices
            neg_item_indices: Negative item indices
            edge_index: Edge indices
            edge_weight: Edge weights

        Returns:
            BPR loss value
        """
        # Get positive scores
        pos_scores = self.forward(user_indices, pos_item_indices, edge_index, edge_weight)

        # Get negative scores
        neg_scores = self.forward(user_indices, neg_item_indices, edge_index, edge_weight)

        # BPR loss
        loss = -F.logsigmoid(pos_scores - neg_scores).mean()

        return loss

    def save(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_config': {
                'num_users': self.num_users,
                'num_items': self.num_items,
                'embedding_dim': self.embedding_dim,
                'n_layers': self.n_layers,
            },
            'edge_index': self._edge_index,
            'edge_weight': self._edge_weight
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved LightGCN model to {path}")

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "LightGCNModel":
        """Load model from checkpoint."""
        device = device or config.device
        checkpoint = torch.load(path, map_location=device)

        model_config = checkpoint['model_config']
        model = cls(**model_config)
        model.load_state_dict(checkpoint['model_state_dict'])

        # Restore graph
        if checkpoint.get('edge_index') is not None:
            model._edge_index = checkpoint['edge_index'].to(device)
        if checkpoint.get('edge_weight') is not None:
            model._edge_weight = checkpoint['edge_weight'].to(device)

        model.to(device)
        logger.info(f"Loaded LightGCN model from {path}")
        return model


class BPRDataset(Dataset):
    """Dataset for Bayesian Personalized Ranking training."""

    def __init__(
        self,
        user_item_dict: Dict[int, List[int]],
        num_items: int,
        num_neg_samples: int = 1
    ):
        """
        Initialize BPR dataset.

        Args:
            user_item_dict: Dictionary mapping user_id to list of positive item_ids
            num_items: Total number of items
            num_neg_samples: Number of negative samples per positive
        """
        self.user_item_dict = user_item_dict
        self.num_items = num_items
        self.num_neg_samples = num_neg_samples

        # Create list of (user, positive_item) pairs
        self.samples = []
        for user_id, item_list in user_item_dict.items():
            for item_id in item_list:
                self.samples.append((user_id, item_id))

        logger.info(f"Created BPR dataset with {len(self.samples)} positive samples")

    def __len__(self) -> int:
        return len(self.samples) * self.num_neg_samples

    def __getitem__(self, idx: int) -> Tuple[int, int, int]:
        # Get positive pair
        pos_idx = idx % len(self.samples)
        user_id, pos_item_id = self.samples[pos_idx]

        # Sample negative item
        while True:
            neg_item_id = np.random.randint(0, self.num_items)
            if neg_item_id not in self.user_item_dict.get(user_id, []):
                break

        return (user_id, pos_item_id, neg_item_id)


class LightGCNTrainer:
    """Trainer for LightGCN model."""

    def __init__(
        self,
        model: LightGCNModel,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        device: Optional[str] = None
    ):
        """
        Initialize LightGCN trainer.

        Args:
            model: LightGCN model to train
            learning_rate: Learning rate
            weight_decay: Weight decay (L2 regularization)
            device: Device to train on
        """
        self.model = model
        self.device = device or config.device
        self.model.to(self.device)

        # Optimizer with different LR for embeddings and alpha
        self.optimizer = torch.optim.Adam([
            {'params': model.user_embedding.weight, 'lr': learning_rate},
            {'params': model.item_embedding.weight, 'lr': learning_rate},
            {'params': model.alpha, 'lr': learning_rate * 0.1}
        ], weight_decay=weight_decay)

        # Learning rate scheduler
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizer, gamma=0.95
        )

    def train_epoch(
        self,
        dataloader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            dataloader: Training data loader
            epoch: Current epoch number

        Returns:
            Dictionary with training metrics
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for user_indices, pos_item_indices, neg_item_indices in dataloader:
            user_indices = user_indices.to(self.device)
            pos_item_indices = pos_item_indices.to(self.device)
            neg_item_indices = neg_item_indices.to(self.device)

            # Forward pass
            loss = self.model.compute_bpr_loss(
                user_indices, pos_item_indices, neg_item_indices
            )

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()
            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        # Update learning rate
        self.scheduler.step()

        logger.info(f"Epoch {epoch}: Loss = {avg_loss:.4f}, LR = {self.scheduler.get_last_lr()[0]:.6f}")

        return {
            "loss": avg_loss,
            "learning_rate": self.scheduler.get_last_lr()[0]
        }

    def evaluate(
        self,
        dataloader: DataLoader,
        k_values: List[int] = [1, 5, 10, 20]
    ) -> Dict[str, float]:
        """
        Evaluate model on validation/test data.

        Args:
            dataloader: Validation data loader (user, positive_items)
            k_values: Values of k for recall/ndcg calculation

        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()

        recalls = {k: [] for k in k_values}
        ndcgs = {k: [] for k in k_values}

        with torch.no_grad():
            for user_indices, pos_items_list in dataloader:
                batch_size = user_indices.shape[0]

                for i in range(batch_size):
                    user_id = user_indices[i].item()
                    pos_items = pos_items_list[i]

                    # Get recommendations
                    recommendations = self.model.recommend(
                        user_id,
                        top_k=max(k_values),
                        exclude_items=None
                    )

                    # Convert to set of recommended item IDs
                    rec_items = {item_id for item_id, _ in recommendations}

                    # Calculate metrics
                    for k in k_values:
                        top_k_items = {item_id for item_id, _ in recommendations[:k]}
                        hit = len(top_k_items & set(pos_items))
                        recalls[k].append(hit / len(pos_items) if pos_items else 0.0)

                        # NDCG@K
                        dcg = 0.0
                        for rank, (item_id, _) in enumerate(recommendations[:k]):
                            if item_id in pos_items:
                                dcg += 1.0 / math.log2(rank + 2)
                        ndcgs[k].append(dcg / math.log2(min(len(pos_items), k) + 2) if pos_items else 0.0)

        metrics = {}
        for k in k_values:
            metrics[f"recall@{k}"] = np.mean(recalls[k]) if recalls[k] else 0.0
            metrics[f"ndcg@{k}"] = np.mean(ndcgs[k]) if ndcgs[k] else 0.0

        logger.info(f"Validation: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

        return metrics

    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader=None,
        num_epochs: int = 200,
        early_stopping_patience: int = 20,
        checkpoint_path: Optional[str] = None
    ) -> Dict[str, List[float]]:
        """
        Train the model for multiple epochs.

        Args:
            train_dataloader: Training data loader
            val_dataloader: Optional validation data loader
            num_epochs: Number of epochs to train
            early_stopping_patience: Patience for early stopping
            checkpoint_path: Path to save best model

        Returns:
            Training history
        """
        history = {
            "train_loss": [],
            "learning_rate": [],
            "val_recall@10": []
        }

        best_val_metric = float('-inf')
        patience_counter = 0

        for epoch in range(1, num_epochs + 1):
            # Train
            train_metrics = self.train_epoch(train_dataloader, epoch)
            history["train_loss"].append(train_metrics["loss"])
            history["learning_rate"].append(train_metrics["learning_rate"])

            # Validate
            if val_dataloader:
                val_metrics = self.evaluate(val_dataloader)
                history["val_recall@10"].append(val_metrics.get("recall@10", 0.0))

                # Early stopping based on recall@10
                current_metric = val_metrics.get("recall@10", 0.0)
                if current_metric > best_val_metric:
                    best_val_metric = current_metric
                    patience_counter = 0

                    # Save best model
                    if checkpoint_path:
                        self.model.save(checkpoint_path)
                        logger.info(f"Saved best model with recall@10={current_metric:.4f}")
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        logger.info(f"Early stopping at epoch {epoch}")
                        break
            else:
                patience_counter = 0

        return history


def create_lightgcn_model(
    num_users: int,
    num_items: int,
    **kwargs
) -> LightGCNModel:
    """Factory function to create LightGCN model."""
    return LightGCNModel(num_users, num_items, **kwargs)


def create_lightgcn_trainer(
    model: LightGCNModel,
    **kwargs
) -> LightGCNTrainer:
    """Factory function to create LightGCN trainer."""
    return LightGCNTrainer(model, **kwargs)
