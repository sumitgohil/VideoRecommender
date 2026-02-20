"""Configuration management for VideoRecommender."""
import os
from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass, field
from dotenv import load_dotenv

# Deterministic dotenv loading for both local runs and Docker (/app/.env).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DOTENV_PATH = _PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=_DOTENV_PATH)


def _fallback_from_dotenv(key: str) -> str:
    """Read a key directly from .env when process env contains an empty value."""
    try:
        if not _DOTENV_PATH.exists():
            return ""
        for line in _DOTENV_PATH.read_text(errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            if k.strip() == key:
                return v.strip().strip("\"'")  # allow quoted secrets
    except Exception:
        return ""
    return ""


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
    audio_max_duration_seconds: int = field(init=False)
    audio_feature_max_duration_seconds: int = field(init=False)
    enable_audio_tempo_estimation: bool = field(init=False)
    whisper_model_size: str = field(init=False)
    transcription_backend: str = field(init=False)
    faster_whisper_model_size: str = field(init=False)
    faster_whisper_compute_type: str = field(init=False)
    faster_whisper_cpu_threads: int = field(init=False)

    # Tagging Settings
    genre_prompts: List[str] = field(init=False)
    mood_prompts: List[str] = field(init=False)
    confidence_threshold: float = 0.3

    # Keyword Extraction Settings
    keyword_extraction_method: str = field(init=False)

    # Object Detection Settings
    enable_object_detection: bool = field(init=False)
    yolo_model_size: str = field(init=False)
    yolo_confidence_threshold: float = field(init=False)
    yolo_max_frames: int = field(init=False)

    # Recommendation Settings
    num_candidates: int = 100
    num_recommendations: int = 5
    diversity_factor: float = 0.15

    # Collaborative Filtering Settings
    cold_start_threshold: int = 3
    cf_weight_base: float = 0.4
    cf_weight_max: float = 0.7
    min_co_occurrences: int = 3
    similarity_top_k: int = 50
    new_item_threshold: int = 10
    popular_item_threshold: int = 100

    # Enhanced Analysis Settings
    enable_enhanced_visual: bool = field(init=False)
    enable_enhanced_audio: bool = field(init=False)
    enable_content_understanding: bool = field(init=False)
    enable_video_quality: bool = field(init=False)
    enhanced_analysis_num_frames: int = 16
    enhanced_analysis_keyframe_count: int = 5

    # Caching Settings
    enable_cache: bool = field(init=False)
    cache_ttl: int = field(init=False)  # seconds
    cache_strategy: str = field(init=False)  # ttl, lfu, lru
    enable_recommendation_cache: bool = field(init=False)
    recommendation_cache_ttl: int = field(init=False)

    # Metrics Settings
    enable_metrics: bool = field(init=False)
    metrics_window_size: int = field(init=False)
    enable_prometheus: bool = field(init=False)
    prometheus_port: int = field(init=False)

    # Experimentation Settings
    enable_experimentation: bool = field(init=False)
    experiment_traffic_fraction: float = field(init=False)

    # Runtime Performance Settings
    lazy_load_tagging_models: bool = field(init=False)
    preload_content_moderator: bool = field(init=False)
    enable_async_task_queue: bool = field(init=False)
    task_queue_workers: int = field(init=False)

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
        if not self.groq_api_key:
            self.groq_api_key = _fallback_from_dotenv("GROQ_API_KEY")
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")
        if not self.openai_api_key:
            self.openai_api_key = _fallback_from_dotenv("OPENAI_API_KEY")
        self.qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
        self.qdrant_port = int(os.getenv("QDRANT_PORT", "6333"))
        self.redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        self.database_url = os.getenv("DATABASE_URL", "postgresql://admin:secret123@localhost:5432/videorecommender")
        self.audio_max_duration_seconds = int(os.getenv("AUDIO_MAX_DURATION_SECONDS", "60"))
        self.audio_feature_max_duration_seconds = int(
            os.getenv("AUDIO_FEATURE_MAX_DURATION_SECONDS", "20")
        )
        self.enable_audio_tempo_estimation = (
            os.getenv("ENABLE_AUDIO_TEMPO_ESTIMATION", "false").lower() == "true"
        )
        self.whisper_model_size = os.getenv("WHISPER_MODEL_SIZE", "base")
        self.transcription_backend = os.getenv("TRANSCRIPTION_BACKEND", "auto").strip().lower()
        self.faster_whisper_model_size = os.getenv("FASTER_WHISPER_MODEL_SIZE", self.whisper_model_size)
        self.faster_whisper_compute_type = os.getenv("FASTER_WHISPER_COMPUTE_TYPE", "int8")
        self.faster_whisper_cpu_threads = int(os.getenv("FASTER_WHISPER_CPU_THREADS", "2"))

        # Keyword Extraction Settings
        self.keyword_extraction_method = os.getenv("KEYWORD_EXTRACTION_METHOD", "groq")

        # Object Detection Settings
        self.enable_object_detection = os.getenv("ENABLE_OBJECT_DETECTION", "true").lower() == "true"
        self.yolo_model_size = os.getenv("YOLO_MODEL_SIZE", "nano")
        self.yolo_confidence_threshold = float(os.getenv("YOLO_CONFIDENCE_THRESHOLD", "0.3"))
        self.yolo_max_frames = int(os.getenv("YOLO_MAX_FRAMES", "4"))

        # Enhanced Analysis Settings
        self.enable_enhanced_visual = os.getenv("ENABLE_ENHANCED_VISUAL", "true").lower() == "true"
        self.enable_enhanced_audio = os.getenv("ENABLE_ENHANCED_AUDIO", "true").lower() == "true"
        self.enable_content_understanding = os.getenv("ENABLE_CONTENT_UNDERSTANDING", "true").lower() == "true"
        self.enable_video_quality = os.getenv("ENABLE_VIDEO_QUALITY", "true").lower() == "true"
        self.enhanced_analysis_num_frames = int(os.getenv("ENHANCED_ANALYSIS_NUM_FRAMES", "16"))
        self.enhanced_analysis_keyframe_count = int(os.getenv("ENHANCED_ANALYSIS_KEYFRAME_COUNT", "5"))

        # Caching Settings
        self.enable_cache = os.getenv("ENABLE_CACHE", "true").lower() == "true"
        self.cache_ttl = int(os.getenv("CACHE_TTL", "3600"))
        self.cache_strategy = os.getenv("CACHE_STRATEGY", "ttl")
        self.enable_recommendation_cache = os.getenv("ENABLE_RECOMMENDATION_CACHE", "true").lower() == "true"
        self.recommendation_cache_ttl = int(os.getenv("RECOMMENDATION_CACHE_TTL", "180"))

        # Metrics Settings
        self.enable_metrics = os.getenv("ENABLE_METRICS", "true").lower() == "true"
        self.metrics_window_size = int(os.getenv("METRICS_WINDOW_SIZE", "1000"))
        self.enable_prometheus = os.getenv("ENABLE_PROMETHEUS", "false").lower() == "true"
        self.prometheus_port = int(os.getenv("PROMETHEUS_PORT", "9090"))

        # Experimentation Settings
        self.enable_experimentation = os.getenv("ENABLE_EXPERIMENTATION", "true").lower() == "true"
        self.experiment_traffic_fraction = float(os.getenv("EXPERIMENT_TRAFFIC_FRACTION", "1.0"))

        # Runtime Performance Settings
        self.lazy_load_tagging_models = os.getenv("LAZY_LOAD_TAGGING_MODELS", "true").lower() == "true"
        self.preload_content_moderator = os.getenv("PRELOAD_CONTENT_MODERATOR", "false").lower() == "true"
        self.enable_async_task_queue = os.getenv("ENABLE_ASYNC_TASK_QUEUE", "true").lower() == "true"
        self.task_queue_workers = int(os.getenv("TASK_QUEUE_WORKERS", "2"))
        self.nsfw_threshold = float(os.getenv("NSFW_THRESHOLD", str(self.nsfw_threshold)))
        self.violence_threshold = float(os.getenv("VIOLENCE_THRESHOLD", str(self.violence_threshold)))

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
