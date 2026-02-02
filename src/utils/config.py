"""Configuration management for VideoRecommender."""
import os
from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    """Main configuration class."""

    # Paths
    project_root: Path = field(default_factory=lambda: Path(__file__).parent.parent.parent)
    data_dir: Path = field(init=False)
    raw_video_dir: Path = field(init=False)
    processed_dir: Path = field(init=False)
    sample_dir: Path = field(init=False)
    users_dir: Path = field(init=False)

    # API Keys
    groq_api_key: str = field(init=False)
    openai_api_key: str = field(init=False)

    # Database URLs
    qdrant_url: str = field(init=False)
    qdrant_port: int = field(init=False)
    redis_url: str = field(init=False)
    database_url: str = field(init=False)

    # Model Settings
    embedding_dim: int = 256
    batch_size: int = 32
    max_frames: int = 16
    device: str = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"

    # Tagging Settings
    genre_prompts: List[str] = field(init=False)
    mood_prompts: List[str] = field(init=False)
    confidence_threshold: float = 0.3

    # Recommendation Settings
    num_candidates: int = 100
    num_recommendations: int = 5
    diversity_factor: float = 0.15

    # Content Moderation
    nsfw_threshold: float = 0.5
    violence_threshold: float = 0.5

    def __post_init__(self):
        """Initialize derived paths and settings."""
        self.data_dir = self.project_root / "data"
        self.raw_video_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.sample_dir = self.data_dir / "sample"
        self.users_dir = self.data_dir / "users"

        # Create directories
        for d in [self.data_dir, self.raw_video_dir, self.processed_dir,
                  self.sample_dir, self.users_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # Load environment variables
        self.groq_api_key = os.getenv("GROQ_API_KEY", "")
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        self.qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        self.qdrant_port = int(os.getenv("QDRANT_PORT", "6333"))
        self.redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        self.database_url = os.getenv("DATABASE_URL", "postgresql://admin:secret123@localhost:5432/videorecommender")

        # Genre and mood prompts for CLIP
        self.genre_prompts = [
            "entertainment video",
            "news broadcast",
            "music video",
            "comedy sketch",
            "sports highlight",
            "lifestyle vlog",
            "fashion video",
            "cooking tutorial",
            "tech review",
            "interview",
            "tutorial",
            "travel vlog",
            "gaming video",
            "fitness workout",
            "documentary",
            "dance video",
            "pets animals",
            "art creative",
            "business finance",
            "science education"
        ]

        self.mood_prompts = [
            "happy video",
            "emotional video",
            "inspirational video",
            "relaxed calm video",
            "exciting energetic video",
            "funny humorous video",
            "romantic video",
            "dramatic video",
            "serious video",
            "mysterious video",
            "nostalgic video",
            "hopeful video"
        ]


# Global config instance
config = Config()
