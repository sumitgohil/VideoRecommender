"""Self-Attentive Sequential Recommendation (SASRec) model.

Based on the paper "Self-Attentive Sequential Recommendation" by Kang & McAuley (ICDM 2018).
Uses Transformer architecture with self-attention to model sequential user behavior.

Key features:
- Bidirectional self-attention for sequence modeling
- Positional encoding for order information
- Casual attention mask to prevent information leakage
- Item embedding + positional encoding
"""
from typing import List, Dict, Optional, Tuple
import numpy as np
import math
import torch
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from ...utils.config import config
from ...utils.logger import get_logger

logger = get_logger(__name__)


class PositionalEncoding(nn.Module):
    """Positional encoding for sequence order information."""

    def __init__(self, d_model: int, max_len: int = 200):
        """
        Initialize positional encoding.

        Args:
            d_model: Embedding dimension
            max_len: Maximum sequence length
        """
        super().__init__()
        self.d_model = d_model

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Tensor with positional encoding added
        """
        return x + self.pe[:, :x.size(1), :]


class PointWiseFeedForward(nn.Module):
    """Point-wise feed-forward network."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.2):
        """
        Initialize feed-forward network.

        Args:
            d_model: Input/output dimension
            d_ff: Hidden dimension
            dropout: Dropout rate
        """
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply feed-forward network."""
        return self.fc2(self.dropout(self.activation(self.fc1(x))))


class SASRecLayer(nn.Module):
    """Single SASRec transformer layer."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.2
    ):
        """
        Initialize SASRec layer.

        Args:
            d_model: Model dimension
            n_heads: Number of attention heads
            d_ff: Feed-forward hidden dimension
            dropout: Dropout rate
        """
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.ffn = PointWiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through SASRec layer.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Attention mask

        Returns:
            Output tensor and attention weights
        """
        # Self-attention with residual connection
        attn_output, attn_weights = self.self_attn(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout(attn_output))

        # Feed-forward with residual connection
        x = self.norm2(x + self.ffn(x))

        return x, attn_weights


class SASRecModel(nn.Module):
    """
    Self-Attentive Sequential Recommendation model.

    Architecture:
    1. Item embeddings
    2. Positional encoding
    3. Stacked transformer layers with causal masking
    4. Final prediction layer
    """

    def __init__(
        self,
        num_items: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 512,
        max_len: int = 200,
        dropout: float = 0.2,
        padding_idx: int = 0
    ):
        """
        Initialize SASRec model.

        Args:
            num_items: Number of unique items
            d_model: Model dimension
            n_heads: Number of attention heads
            n_layers: Number of transformer layers
            d_ff: Feed-forward hidden dimension
            max_len: Maximum sequence length
            dropout: Dropout rate
            padding_idx: Padding token index
        """
        super().__init__()

        self.num_items = num_items
        self.d_model = d_model
        self.max_len = max_len
        self.padding_idx = padding_idx

        # Item embeddings
        self.item_embedding = nn.Embedding(
            num_items + 1,  # +1 for padding token
            d_model,
            padding_idx=padding_idx
        )

        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, max_len)

        # Transformer layers
        self.layers = nn.ModuleList([
            SASRecLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Output projection
        self.output_projection = nn.Linear(d_model, num_items)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)

    def _generate_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Generate causal attention mask.

        Args:
            seq_len: Sequence length
            device: Device to create mask on

        Returns:
            Causal mask tensor
        """
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device) * float('-inf'),
            diagonal=1
        )
        return mask

    def forward(
        self,
        item_seq: torch.Tensor,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through SASRec.

        Args:
            item_seq: Item sequence of shape (batch_size, seq_len)
            return_attention: Whether to return attention weights

        Returns:
            Logits for next item prediction (batch_size, seq_len, num_items)
        """
        batch_size, seq_len = item_seq.shape
        device = item_seq.device

        # Create padding mask (True for padding tokens)
        padding_mask = (item_seq == self.padding_idx)

        # Generate causal mask
        causal_mask = self._generate_causal_mask(seq_len, device)

        # Embed items
        x = self.item_embedding(item_seq)  # (batch_size, seq_len, d_model)
        x = self.dropout(x)

        # Add positional encoding
        x = self.pos_encoding(x)

        # Apply transformer layers
        attention_weights = []
        for layer in self.layers:
            x, attn = layer(x, mask=causal_mask)
            if return_attention:
                attention_weights.append(attn)

        # Project to item space
        logits = self.output_projection(x)  # (batch_size, seq_len, num_items)

        if return_attention:
            return logits, attention_weights
        return logits

    def predict(
        self,
        item_seq: torch.Tensor,
        item_id: Optional[int] = None
    ) -> torch.Tensor:
        """
        Predict scores for specific items or all items.

        Args:
            item_seq: Item sequence of shape (batch_size, seq_len)
            item_id: Specific item to predict (None for all items)

        Returns:
            Prediction scores
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(item_seq)  # (batch_size, seq_len, num_items)

            # Get the last position (next item prediction)
            next_item_logits = logits[:, -1, :]  # (batch_size, num_items)

            if item_id is not None:
                return next_item_logits[:, item_id]
            return next_item_logits

    def get_sequence_embedding(
        self,
        item_seq: torch.Tensor
    ) -> torch.Tensor:
        """
        Get the embedding representation of a sequence.

        Args:
            item_seq: Item sequence of shape (batch_size, seq_len)

        Returns:
            Sequence embeddings (batch_size, d_model)
        """
        self.eval()
        with torch.no_grad():
            batch_size, seq_len = item_seq.shape
            device = item_seq.device

            # Embed items
            x = self.item_embedding(item_seq)
            x = self.pos_encoding(x)

            # Apply transformer layers
            for layer in self.layers:
                x, _ = layer(x)

            # Return mean pooling or last token
            # Using last non-padding token
            return x[:, -1, :]

    def recommend(
        self,
        item_seq: List[int],
        top_k: int = 100,
        exclude_items: Optional[List[int]] = None
    ) -> List[Tuple[int, float]]:
        """
        Generate top-K recommendations for a sequence.

        Args:
            item_seq: Item sequence (list of item IDs)
            top_k: Number of recommendations
            exclude_items: Items to exclude from recommendations

        Returns:
            List of (item_id, score) tuples
        """
        self.eval()
        with torch.no_grad():
            # Prepare input
            if len(item_seq) > self.max_len:
                item_seq = item_seq[-self.max_len:]

            # Pad sequence if needed
            padded_seq = item_seq.copy()
            if len(padded_seq) < self.max_len:
                padded_seq = padded_seq + [self.padding_idx] * (self.max_len - len(padded_seq))

            # Convert to tensor
            item_tensor = torch.tensor([padded_seq], dtype=torch.long).to(next(self.parameters()).device)

            # Get predictions
            logits = self.predict(item_tensor)  # (1, num_items)
            scores = logits[0].cpu().numpy()

            # Set excluded items to -inf
            if exclude_items:
                for item_id in exclude_items:
                    if 0 <= item_id < len(scores):
                        scores[item_id] = float('-inf')

            # Get top-k
            top_indices = np.argsort(-scores)[:top_k]
            recommendations = [
                (int(idx), float(scores[idx]))
                for idx in top_indices
                if scores[idx] > float('-inf')
            ]

            return recommendations

    def save(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_config': {
                'num_items': self.num_items,
                'd_model': self.d_model,
                'n_heads': self.layers[0].self_attn.num_heads if self.layers else 4,
                'n_layers': len(self.layers),
                'd_ff': 512,
                'max_len': self.max_len,
                'dropout': 0.2,
            }
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved SASRec model to {path}")

    @classmethod
    def load(cls, path: str, device: Optional[str] = None) -> "SASRecModel":
        """Load model from checkpoint."""
        device = device or config.device
        checkpoint = torch.load(path, map_location=device)

        model_config = checkpoint['model_config']
        model = cls(**model_config)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)

        logger.info(f"Loaded SASRec model from {path}")
        return model


class SequentialDataset(Dataset):
    """Dataset for sequential recommendation training."""

    def __init__(
        self,
        sequences: List[List[int]],
        max_len: int = 200,
        padding_idx: int = 0
    ):
        """
        Initialize sequential dataset.

        Args:
            sequences: List of item sequences
            max_len: Maximum sequence length
            padding_idx: Padding token index
        """
        self.max_len = max_len
        self.padding_idx = padding_idx

        # Process sequences: create input-target pairs
        self.samples = []

        for seq in sequences:
            # Skip sequences that are too short
            if len(seq) < 2:
                continue

            # Create sliding window samples
            for i in range(1, len(seq)):
                input_seq = seq[:i]
                target_item = seq[i]

                # Truncate if too long
                if len(input_seq) > max_len:
                    input_seq = input_seq[-max_len:]

                self.samples.append((input_seq, target_item))

        logger.info(f"Created {len(self.samples)} training samples from {len(sequences)} sequences")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        input_seq, target_item = self.samples[idx]

        # Pad input sequence
        padded_seq = input_seq.copy()
        if len(padded_seq) < self.max_len:
            padded_seq = padded_seq + [self.padding_idx] * (self.max_len - len(padded_seq))

        return (
            torch.tensor(padded_seq, dtype=torch.long),
            torch.tensor(target_item, dtype=torch.long)
        )


class SASRecTrainer:
    """Trainer for SASRec model."""

    def __init__(
        self,
        model: SASRecModel,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        device: Optional[str] = None
    ):
        """
        Initialize SASRec trainer.

        Args:
            model: SASRec model to train
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
            device: Device to train on
        """
        self.model = model
        self.device = device or config.device
        self.model.to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        self.criterion = nn.CrossEntropyLoss(ignore_index=model.padding_idx)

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

        for input_seq, target_item in dataloader:
            input_seq = input_seq.to(self.device)
            target_item = target_item.to(self.device)

            # Forward pass
            logits = self.model(input_seq)  # (batch_size, seq_len, num_items)

            # Get prediction at last position for each sequence
            batch_size, seq_len, num_items = logits.shape

            # For each sample, use the prediction at position len(input_seq) - 1
            # But we need to find the actual sequence length (excluding padding)
            predictions = []
            targets = []

            for i in range(batch_size):
                # Find the last non-padding position
                seq = input_seq[i].cpu().numpy()
                non_pad_mask = seq != self.model.padding_idx
                if non_pad_mask.any():
                    last_pos = np.where(non_pad_mask)[0][-1]
                else:
                    last_pos = 0

                # Use prediction at next position
                pred_pos = min(last_pos + 1, seq_len - 1)
                predictions.append(logits[i, pred_pos, :])
                targets.append(target_item[i])

            predictions = torch.stack(predictions)
            targets = torch.stack(targets)

            # Compute loss
            loss = self.criterion(predictions, targets)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        # Calculate perplexity
        perplexity = math.exp(avg_loss) if avg_loss < 20 else float('inf')

        logger.info(f"Epoch {epoch}: Loss = {avg_loss:.4f}, Perplexity = {perplexity:.2f}")

        return {
            "loss": avg_loss,
            "perplexity": perplexity
        }

    def evaluate(
        self,
        dataloader: DataLoader,
        k_values: List[int] = [1, 5, 10, 20]
    ) -> Dict[str, float]:
        """
        Evaluate model on validation/test data.

        Args:
            dataloader: Validation data loader
            k_values: Values of k for recall/ndcg calculation

        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()

        total_loss = 0.0
        num_batches = 0

        # For ranking metrics
        recalls = {k: [] for k in k_values}
        ndcgs = {k: [] for k in k_values}

        with torch.no_grad():
            for input_seq, target_item in dataloader:
                input_seq = input_seq.to(self.device)
                target_item = target_item.to(self.device)

                # Forward pass
                logits = self.model(input_seq)

                batch_size, seq_len, num_items = logits.shape

                # Get predictions and compute loss
                predictions = []
                targets = []

                for i in range(batch_size):
                    seq = input_seq[i].cpu().numpy()
                    non_pad_mask = seq != self.model.padding_idx
                    if non_pad_mask.any():
                        last_pos = np.where(non_pad_mask)[0][-1]
                    else:
                        last_pos = 0

                    pred_pos = min(last_pos + 1, seq_len - 1)
                    predictions.append(logits[i, pred_pos, :])
                    targets.append(target_item[i])

                predictions = torch.stack(predictions)
                targets = torch.stack(targets)

                loss = self.criterion(predictions, targets)
                total_loss += loss.item()
                num_batches += 1

                # Calculate ranking metrics
                scores = predictions.cpu().numpy()
                targets_np = targets.cpu().numpy()

                for i in range(len(targets_np)):
                    target = targets_np[i]
                    score = scores[i]

                    # Get ranking of target item
                    ranking = np.argsort(-score).tolist()
                    target_rank = ranking.index(target) if target in ranking else len(ranking)

                    # Calculate Recall@K
                    for k in k_values:
                        recalls[k].append(1.0 if target_rank < k else 0.0)

                    # Calculate NDCG@K
                    for k in k_values:
                        if target_rank < k:
                            ndcgs[k].append(1.0 / math.log2(target_rank + 2))
                        else:
                            ndcgs[k].append(0.0)

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        metrics = {
            "loss": avg_loss,
            "perplexity": math.exp(avg_loss) if avg_loss < 20 else float('inf')
        }

        for k in k_values:
            metrics[f"recall@{k}"] = np.mean(recalls[k]) if recalls[k] else 0.0
            metrics[f"ndcg@{k}"] = np.mean(ndcgs[k]) if ndcgs[k] else 0.0

        logger.info(f"Validation: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

        return metrics

    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 50,
        early_stopping_patience: int = 10,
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
            "train_perplexity": [],
            "val_loss": [],
            "val_recall@10": []
        }

        best_val_metric = float('-inf')
        patience_counter = 0

        for epoch in range(1, num_epochs + 1):
            # Train
            train_metrics = self.train_epoch(train_dataloader, epoch)
            history["train_loss"].append(train_metrics["loss"])
            history["train_perplexity"].append(train_metrics["perplexity"])

            # Validate
            if val_dataloader:
                val_metrics = self.evaluate(val_dataloader)
                history["val_loss"].append(val_metrics["loss"])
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


def create_sasrec_model(
    num_items: int,
    **kwargs
) -> SASRecModel:
    """Factory function to create SASRec model."""
    return SASRecModel(num_items, **kwargs)


def create_sasrec_trainer(
    model: SASRecModel,
    **kwargs
) -> SASRecTrainer:
    """Factory function to create SASRec trainer."""
    return SASRecTrainer(model, **kwargs)
