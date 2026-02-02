"""FastAPI application for VideoRecommender."""
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uuid
from pathlib import Path
import shutil

from ..utils.config import config
from ..utils.vector_db import VectorDBClient
from ..utils.logger import get_logger
from ..recommendation.candidate_gen import CandidateGenerator
from ..recommendation.ranking import RecommendationRankingService
from ..recommendation.diversity import DiversityFilter
from ..tagging.visual_analyzer import VisualTagger
from ..tagging.audio_analyzer import AudioTagger
from ..tagging.text_analyzer import TextTagger
from ..tagging.fusion import TagFusion
from ..tagging.moderation import ContentModerator

logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="VideoRecommender API",
    description="Video recommendation and auto-tagging API",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global components (initialized on startup)
vector_db: Optional[VectorDBClient] = None
candidate_gen: Optional[CandidateGenerator] = None
ranking_service: Optional[RecommendationRankingService] = None
visual_tagger: Optional[VisualTagger] = None
audio_tagger: Optional[AudioTagger] = None
text_tagger: Optional[TextTagger] = None
tag_fusion: Optional[TagFusion] = None
content_moderator: Optional[ContentModerator] = None


# Request/Response Models
class RecommendationRequest(BaseModel):
    user_id: str
    num_recommendations: int = Field(default=5, ge=1, le=20)
    diversity_factor: float = Field(default=0.15, ge=0.0, le=0.5)


class RecommendationResponse(BaseModel):
    user_id: str
    recommendations: List[Dict[str, Any]]
    candidates_considered: int


class VideoUploadResponse(BaseModel):
    video_id: str
    status: str
    tags: Optional[Dict[str, Any]] = None
    message: str


class HealthResponse(BaseModel):
    status: str
    components: Dict[str, str]


class UserProfile(BaseModel):
    user_id: str
    genre_affinity: Optional[Dict[str, float]] = None
    mood_affinity: Optional[Dict[str, float]] = None
    viewing_history: Optional[List[Dict[str, Any]]] = None


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize components on startup."""
    global vector_db, candidate_gen, ranking_service
    global visual_tagger, audio_tagger, text_tagger, tag_fusion, content_moderator

    logger.info("Starting VideoRecommender API")

    try:
        # Initialize vector database
        vector_db = VectorDBClient()
        vector_db.ensure_collections()
        logger.info("Vector database initialized")

        # Initialize recommendation services
        candidate_gen = CandidateGenerator(vector_db=vector_db)
        ranking_service = RecommendationRankingService()
        logger.info("Recommendation services initialized")

        # Initialize tagging components
        visual_tagger = VisualTagger()
        audio_tagger = AudioTagger()
        text_tagger = TextTagger()
        tag_fusion = TagFusion()
        content_moderator = ContentModerator()
        logger.info("Tagging components initialized")

        logger.info("API startup complete")
    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    components = {
        "vector_db": "ok" if vector_db else "not initialized",
        "candidate_gen": "ok" if candidate_gen else "not initialized",
        "ranking_service": "ok" if ranking_service else "not initialized",
        "tagging": "ok" if visual_tagger else "not initialized"
    }

    return HealthResponse(
        status="healthy" if all(c == "ok" for c in components.values()) else "degraded",
        components=components
    )


@app.post("/recommend", response_model=RecommendationResponse)
async def get_recommendations(request: RecommendationRequest):
    """
    Get personalized video recommendations for a user.

    Args:
        request: Recommendation request with user_id and preferences

    Returns:
        List of recommended videos with scores and explanations
    """
    if not candidate_gen or not ranking_service:
        raise HTTPException(status_code=503, detail="Services not initialized")

    try:
        # Generate candidates
        candidates = candidate_gen.get_candidates(
            user_id=request.user_id,
            limit=100
        )

        if not candidates:
            logger.warning(f"No candidates found for user {request.user_id}")
            return RecommendationResponse(
                user_id=request.user_id,
                recommendations=[],
                candidates_considered=0
            )

        # Get user profile (simplified - in production would fetch from feature store)
        user_profile = _get_user_profile(request.user_id)

        # Rank candidates
        ranked = ranking_service.rank_candidates(
            user_id=request.user_id,
            candidates=candidates,
            user_profile=user_profile
        )

        # Apply diversity and get final recommendations
        final = ranking_service.get_final_recommendations(
            user_id=request.user_id,
            candidates=ranked,
            user_profile=user_profile,
            num_recommendations=request.num_recommendations
        )

        return RecommendationResponse(
            user_id=request.user_id,
            recommendations=final,
            candidates_considered=len(candidates)
        )

    except Exception as e:
        logger.error(f"Recommendation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload", response_model=VideoUploadResponse)
async def upload_video(
    background_tasks: BackgroundTasks,
    video: UploadFile = File(...),
    auto_tag: bool = True
):
    """
    Upload a new video and optionally auto-tag it.

    Args:
        video: Video file
        auto_tag: Whether to automatically tag the video

    Returns:
        Video ID and status
    """
    # Generate video ID
    video_id = str(uuid.uuid4())

    # Save video file
    upload_dir = config.raw_video_dir
    upload_dir.mkdir(parents=True, exist_ok=True)

    video_path = upload_dir / f"{video_id}{Path(video.filename).suffix or '.mp4'}"

    try:
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)

        logger.info(f"Video saved: {video_path}")

        # Schedule tagging in background
        if auto_tag:
            background_tasks.add_task(process_video, video_id, str(video_path))
        else:
            background_tasks.add_task(store_video_only, video_id, str(video_path))

        return VideoUploadResponse(
            video_id=video_id,
            status="processing" if auto_tag else "uploaded",
            message=f"Video uploaded successfully. Processing in background."
        )

    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/videos/{video_id}")
async def get_video(video_id: str):
    """Get video details by ID."""
    if not vector_db:
        raise HTTPException(status_code=503, detail="Vector DB not initialized")

    video = vector_db.get_video(video_id)
    if not video:
        raise HTTPException(status_code=404, detail="Video not found")

    return {
        "id": video.id,
        "payload": video.payload
    }


@app.get("/videos")
async def list_videos(limit: int = 100, offset: int = 0):
    """List all videos."""
    if not vector_db:
        raise HTTPException(status_code=503, detail="Vector DB not initialized")

    videos, _ = vector_db.scroll_videos(limit=limit)
    return {
        "videos": [{"id": v.id, **(v.payload or {})} for v in videos],
        "count": len(videos)
    }


@app.post("/users")
async def create_user(profile: UserProfile):
    """Create or update user profile."""
    if not vector_db:
        raise HTTPException(status_code=503, detail="Vector DB not initialized")

    # Create user embedding from profile
    user_embedding = _create_user_embedding(profile)

    # Store in vector DB
    success = vector_db.upsert_user(
        user_id=profile.user_id,
        embedding=user_embedding,
        payload={
            "user_id": profile.user_id,
            "genre_affinity": profile.genre_affinity or {},
            "mood_affinity": profile.mood_affinity or {}
        }
    )

    if not success:
        raise HTTPException(status_code=500, detail="Failed to store user")

    return {"status": "created", "user_id": profile.user_id}


@app.get("/users/{user_id}")
async def get_user(user_id: str):
    """Get user profile by ID."""
    if not vector_db:
        raise HTTPException(status_code=503, detail="Vector DB not initialized")

    user = vector_db.get_user(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    return {
        "id": user.id,
        "payload": user.payload
    }


# Background tasks
async def process_video(video_id: str, video_path: str):
    """Process video for tagging and storage."""
    try:
        logger.info(f"Processing video {video_id}")

        # Analyze video
        tags = await analyze_video_content(video_path)

        # Generate embedding
        if visual_tagger:
            embedding = visual_tagger.get_embedding(video_path)
        else:
            embedding = None

        # Store in vector DB
        if vector_db and embedding is not None:
            payload = {
                "video_id": video_id,
                "video_path": video_path,
                "genres": tags.get("genres", {}),
                "moods": tags.get("moods", {}),
                "topics": tags.get("topics", []),
                "upload_date": Path(video_path).stat().st_mtime
            }

            vector_db.upsert_video(video_id, embedding, payload)

        logger.info(f"Video {video_id} processed successfully")

    except Exception as e:
        logger.error(f"Error processing video {video_id}: {e}")


async def store_video_only(video_id: str, video_path: str):
    """Store video without tagging."""
    # Placeholder embedding
    import numpy as np
    embedding = np.random.randn(512)

    if vector_db:
        vector_db.upsert_video(
            video_id,
            embedding,
            {"video_id": video_id, "video_path": video_path}
        )


async def analyze_video_content(video_path: str) -> Dict[str, Any]:
    """Analyze video content using all taggers."""
    tags = {"genres": {}, "moods": {}, "topics": []}

    try:
        # Visual analysis
        if visual_tagger:
            frames = visual_tagger.sample_frames(video_path, num_frames=8)
            visual_tags = visual_tagger.classify_frames(frames)
            tags["genres"].update(visual_tags.get("genres", {}))
            tags["moods"].update(visual_tags.get("moods", {}))

        # Audio analysis
        if audio_tagger:
            audio_tags = audio_tagger.analyze(video_path)
            tags["moods"].update(audio_tags.get("audio_moods", {}))

        # Text analysis
        if text_tagger and audio_tagger:
            transcript = audio_tagger.transcribe(video_path)
            text_tags = text_tagger.analyze(transcript.get("text", ""))
            tags["genres"].update(text_tags.get("genres", {}))
            tags["moods"].update(text_tags.get("moods", {}))
            tags["topics"] = text_tags.get("topics", [])

        # Fuse tags
        if tag_fusion:
            fused = tag_fusion.fuse_tags(
                {"genres": tags["genres"], "moods": tags["moods"]},
                {"audio_moods": tags["moods"]},
                {"genres": {}, "moods": {}, "topics": tags["topics"]}
            )
            tags = fused

        return tags

    except Exception as e:
        logger.error(f"Error analyzing video: {e}")
        return tags


# Helper functions
def _get_user_profile(user_id: str) -> Dict[str, Any]:
    """Get user profile from vector DB or return default."""
    if vector_db:
        user = vector_db.get_user(user_id)
        if user and user.payload:
            return user.payload

    # Default profile
    return {
        "user_id": user_id,
        "genre_affinity": {},
        "mood_affinity": {}
    }


def _create_user_embedding(profile: UserProfile) -> Any:
    """Create user embedding from profile."""
    import numpy as np

    # Simple embedding based on preferences
    embedding = np.zeros(config.embedding_dim)

    # Add genre affinity
    if profile.genre_affinity:
        for genre, score in profile.genre_affinity.items():
            idx = hash(genre) % config.embedding_dim
            embedding[idx] += score * 0.5

    # Add mood affinity
    if profile.mood_affinity:
        for mood, score in profile.mood_affinity.items():
            idx = hash(mood) % config.embedding_dim
            embedding[idx] += score * 0.3

    # Normalize
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm

    return embedding
