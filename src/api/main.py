"""FastAPI application for VideoRecommender."""
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import uuid
from pathlib import Path
import shutil
from datetime import datetime, timezone
from time import perf_counter
import hashlib
import json
import threading
import asyncio

from ..utils.config import config
from ..utils.vector_db import VectorDBClient
from ..utils.logger import get_logger
from ..recommendation.candidate_gen import CandidateGenerator
from ..recommendation.ranking import RecommendationRankingService
from ..recommendation.diversity import DiversityFilter
from ..recommendation.interaction_store import InteractionStore, create_interaction_store
from ..recommendation.collaborative import ItemBasedCF, UserBasedCF, create_item_based_cf, create_user_based_cf
from ..recommendation.hybrid_fusion import HybridFusion, create_hybrid_fusion
from ..recommendation.similarity_computer import SimilarityComputer, create_similarity_computer
from ..tagging.visual_analyzer import VisualTagger
from ..tagging.audio_analyzer import AudioTagger
from ..tagging.text_analyzer import TextTagger
from ..tagging.fusion import TagFusion
from ..tagging.moderation import ContentModerator
from .interactions import router as interactions_router, init_interactions_api

# Enhanced analysis imports
from ..tagging.enhanced_visual_analyzer import EnhancedVisualAnalyzer
from ..tagging.enhanced_audio_analyzer import EnhancedAudioAnalyzer
from ..tagging.content_understanding import ContentUnderstandingAnalyzer
from ..utils.video_quality import VideoQualityAssessor
from ..utils.cache import VideoAnalysisCache
from ..utils.metrics import MetricsCollector
from ..utils.experimentation import ExperimentationFramework
from ..utils.hashing import stable_index
from ..utils.task_queue import (
    TaskPriority,
    start_task_queue,
    stop_task_queue,
    get_task_queue,
    enqueue_task,
)

# State-of-the-art recommenders
try:
    from ..recommendation.sequential import (
        SASRecModel,
        SessionBasedRecommender,
        SequentialRecommender,
        create_session_recommender
    )
    SEQUENTIAL_AVAILABLE = True
except ImportError:
    SEQUENTIAL_AVAILABLE = False
    SessionBasedRecommender = None
    SequentialRecommender = None

try:
    from ..recommendation.gnn import (
        LightGCNModel,
        GNNRecommender,
        GraphBuilder,
        InteractionGraph,
        create_gnn_recommender,
        create_graph_builder
    )
    GNN_AVAILABLE = True
except ImportError:
    GNN_AVAILABLE = False
    GNNRecommender = None
    GraphBuilder = None
    InteractionGraph = None

# Continuous learning
try:
    from ..continuous_learning import (
        ContinuousLearningOrchestrator,
        ModelType,
        create_continuous_learning_orchestrator
    )
    CONTINUOUS_LEARNING_AVAILABLE = True
except ImportError:
    CONTINUOUS_LEARNING_AVAILABLE = False
    ContinuousLearningOrchestrator = None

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

# Collaborative filtering components
interaction_store: Optional[InteractionStore] = None
item_cf: Optional[ItemBasedCF] = None
user_cf: Optional[UserBasedCF] = None
hybrid_fusion: Optional[HybridFusion] = None
similarity_computer: Optional[SimilarityComputer] = None

# Enhanced analysis components
enhanced_visual_analyzer: Optional[EnhancedVisualAnalyzer] = None
enhanced_audio_analyzer: Optional[EnhancedAudioAnalyzer] = None
content_understanding_analyzer: Optional[ContentUnderstandingAnalyzer] = None
video_quality_assessor: Optional[VideoQualityAssessor] = None
video_cache: Optional[VideoAnalysisCache] = None
metrics_collector: Optional[MetricsCollector] = None
experimentation_framework: Optional[ExperimentationFramework] = None

# State-of-the-art recommenders
session_recommender: Optional[SessionBasedRecommender] = None
sequential_recommender: Optional[SequentialRecommender] = None
gnn_recommender: Optional[GNNRecommender] = None
graph_builder: Optional[GraphBuilder] = None
interaction_graph: Optional[InteractionGraph] = None
sasrec_model: Optional[SASRecModel] = None
lightgcn_model: Optional[LightGCNModel] = None

# Continuous learning
continuous_learning: Optional[ContinuousLearningOrchestrator] = None

# Synchronize lazy model initialization across concurrent requests.
_tagger_init_lock = threading.Lock()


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
    task_id: Optional[str] = None
    message: str


class HealthResponse(BaseModel):
    status: str
    components: Dict[str, str]


class UserProfile(BaseModel):
    user_id: str
    genre_affinity: Optional[Dict[str, float]] = None
    mood_affinity: Optional[Dict[str, float]] = None
    viewing_history: Optional[List[Dict[str, Any]]] = None


def _ensure_visual_tagger() -> Optional[VisualTagger]:
    """Lazily initialize VisualTagger."""
    global visual_tagger
    if visual_tagger is not None:
        return visual_tagger

    with _tagger_init_lock:
        if visual_tagger is None:
            logger.info("Lazy-loading VisualTagger")
            visual_tagger = VisualTagger()
    return visual_tagger


def _ensure_audio_tagger() -> Optional[AudioTagger]:
    """Lazily initialize AudioTagger."""
    global audio_tagger
    if audio_tagger is not None:
        return audio_tagger

    with _tagger_init_lock:
        if audio_tagger is None:
            logger.info("Lazy-loading AudioTagger")
            audio_tagger = AudioTagger(
                whisper_model_size=config.whisper_model_size,
                transcription_backend=config.transcription_backend
            )
    return audio_tagger


def _ensure_text_tagger() -> Optional[TextTagger]:
    """Lazily initialize TextTagger."""
    global text_tagger
    if text_tagger is not None:
        return text_tagger

    with _tagger_init_lock:
        if text_tagger is None:
            logger.info("Lazy-loading TextTagger")
            text_tagger = TextTagger()
    return text_tagger


def _ensure_tag_fusion() -> Optional[TagFusion]:
    """Lazily initialize TagFusion."""
    global tag_fusion
    if tag_fusion is not None:
        return tag_fusion

    with _tagger_init_lock:
        if tag_fusion is None:
            tag_fusion = TagFusion()
    return tag_fusion


def _ensure_content_moderator() -> Optional[ContentModerator]:
    """Lazily initialize ContentModerator."""
    global content_moderator
    if content_moderator is not None:
        return content_moderator

    with _tagger_init_lock:
        if content_moderator is None:
            logger.info("Lazy-loading ContentModerator")
            content_moderator = ContentModerator()
    return content_moderator


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize components on startup."""
    global vector_db, candidate_gen, ranking_service
    global visual_tagger, audio_tagger, text_tagger, tag_fusion, content_moderator
    global interaction_store, item_cf, user_cf, hybrid_fusion, similarity_computer
    global enhanced_visual_analyzer, enhanced_audio_analyzer, content_understanding_analyzer
    global video_quality_assessor, video_cache, metrics_collector, experimentation_framework
    global session_recommender, sequential_recommender, gnn_recommender
    global graph_builder, interaction_graph, sasrec_model, lightgcn_model
    global continuous_learning

    logger.info("Starting VideoRecommender API")

    try:
        # Initialize vector database
        vector_db = VectorDBClient()
        vector_db.ensure_collections()
        logger.info("Vector database initialized")

        # Initialize collaborative filtering components
        interaction_store = create_interaction_store(vector_db=vector_db)
        interaction_store.ensure_collections()

        similarity_computer = create_similarity_computer(interaction_store=interaction_store)
        item_cf = create_item_based_cf(
            interaction_store=interaction_store,
            similarity_computer=similarity_computer,
            vector_db=vector_db
        )
        user_cf = create_user_based_cf(
            interaction_store=interaction_store,
            similarity_computer=similarity_computer
        )
        hybrid_fusion = create_hybrid_fusion(
            interaction_store=interaction_store,
            item_cf=item_cf,
            user_cf=user_cf
        )
        logger.info("Collaborative filtering components initialized")

        # Initialize recommendation services with CF components
        candidate_gen = CandidateGenerator(
            vector_db=vector_db,
            item_cf=item_cf,
            user_cf=user_cf,
            interaction_store=interaction_store
        )
        ranking_service = RecommendationRankingService()
        logger.info("Recommendation services initialized")

        # Initialize tagging components (lazy by default for fast startup).
        if config.lazy_load_tagging_models:
            visual_tagger = None
            audio_tagger = None
            text_tagger = _ensure_text_tagger()
            tag_fusion = _ensure_tag_fusion()
            if config.preload_content_moderator:
                content_moderator = _ensure_content_moderator()
            logger.info("Tagging components configured for lazy loading")
        else:
            visual_tagger = _ensure_visual_tagger()
            audio_tagger = _ensure_audio_tagger()
            text_tagger = _ensure_text_tagger()
            tag_fusion = _ensure_tag_fusion()
            content_moderator = _ensure_content_moderator()
            logger.info("Tagging components initialized")

        # Initialize enhanced analysis components (production features)
        if config.enable_enhanced_visual:
            try:
                enhanced_visual_analyzer = EnhancedVisualAnalyzer()
                logger.info("Enhanced visual analyzer initialized")
            except Exception as e:
                logger.warning(f"Enhanced visual analyzer not available: {e}")
        else:
            logger.info("Enhanced visual analyzer disabled by config")

        if config.enable_enhanced_audio:
            try:
                enhanced_audio_analyzer = EnhancedAudioAnalyzer()
                logger.info("Enhanced audio analyzer initialized")
            except Exception as e:
                logger.warning(f"Enhanced audio analyzer not available: {e}")
        else:
            logger.info("Enhanced audio analyzer disabled by config")

        if config.enable_content_understanding:
            try:
                content_understanding_analyzer = ContentUnderstandingAnalyzer()
                logger.info("Content understanding analyzer initialized")
            except Exception as e:
                logger.warning(f"Content understanding analyzer not available: {e}")
        else:
            logger.info("Content understanding analyzer disabled by config")

        if config.enable_video_quality:
            try:
                video_quality_assessor = VideoQualityAssessor()
                logger.info("Video quality assessor initialized")
            except Exception as e:
                logger.warning(f"Video quality assessor not available: {e}")
        else:
            logger.info("Video quality assessor disabled by config")

        try:
            video_cache = VideoAnalysisCache()
            logger.info("Video analysis cache initialized")
        except Exception as e:
            logger.warning(f"Video analysis cache not available: {e}")

        try:
            metrics_collector = MetricsCollector()
            logger.info("Metrics collector initialized")
        except Exception as e:
            logger.warning(f"Metrics collector not available: {e}")

        try:
            experimentation_framework = ExperimentationFramework()
            logger.info("Experimentation framework initialized")
        except Exception as e:
            logger.warning(f"Experimentation framework not available: {e}")

        if config.enable_async_task_queue:
            try:
                await start_task_queue(num_workers=max(1, int(config.task_queue_workers)))
                logger.info("Async task queue initialized (%d workers)", int(config.task_queue_workers))
            except Exception as e:
                logger.warning(f"Async task queue not available: {e}")

        # Initialize state-of-the-art recommenders (if models are available)
        if SEQUENTIAL_AVAILABLE:
            try:
                # Try to load trained SASRec model
                model_path = "models/sasrec/best_model.pt"
                import os
                if os.path.exists(model_path):
                    import torch
                    from ..recommendation.sequential import SASRecModel
                    sasrec_model = SASRecModel.load(model_path)

                    # Load mappings
                    mappings_path = "models/sasrec/mappings.pkl"
                    if os.path.exists(mappings_path):
                        import pickle
                        with open(mappings_path, 'rb') as f:
                            mappings = pickle.load(f)
                            sasrec_model.set_mappings(mappings.get("item_to_idx", {}), mappings.get("idx_to_item", {}))

                    session_recommender = create_session_recommender(model=sasrec_model)
                    sequential_recommender = SequentialRecommender(model=sasrec_model, interaction_store=interaction_store)
                    logger.info("SASRec recommenders initialized")
            except Exception as e:
                logger.warning(f"SASRec recommenders not available: {e}")

        if GNN_AVAILABLE:
            try:
                # Try to load trained LightGCN model
                model_path = "models/lightgcn/best_model.pt"
                if os.path.exists(model_path):
                    from ..recommendation.gnn import LightGCNModel
                    lightgcn_model = LightGCNModel.load(model_path)

                    # Build interaction graph
                    graph_builder = create_graph_builder(interaction_store=interaction_store)
                    interaction_graph = graph_builder.build_graph()

                    gnn_recommender = create_gnn_recommender(
                        model=lightgcn_model,
                        interaction_graph=interaction_graph
                    )
                    logger.info("LightGCN recommender initialized")
            except Exception as e:
                logger.warning(f"LightGCN recommender not available: {e}")

        # Initialize continuous learning
        if CONTINUOUS_LEARNING_AVAILABLE:
            try:
                continuous_learning = create_continuous_learning_orchestrator()
                await continuous_learning.start()

                # Setup online learning if models are available
                continuous_learning.setup_online_learning(
                    sasrec_model=sasrec_model,
                    lightgcn_model=lightgcn_model
                )

                logger.info("Continuous learning system initialized")
            except Exception as e:
                logger.warning(f"Continuous learning not available: {e}")

        # Include interactions router
        init_interactions_api(vector_db=vector_db)
        app.include_router(interactions_router)

        logger.info("API startup complete")
    except Exception as e:
        logger.error(f"Failed to initialize components: {e}")


@app.on_event("shutdown")
async def shutdown_event():
    """Gracefully stop background systems."""
    try:
        if config.enable_async_task_queue and get_task_queue() is not None:
            await stop_task_queue()
            logger.info("Async task queue stopped")
    except Exception as e:
        logger.warning(f"Failed to stop async task queue: {e}")

    try:
        if continuous_learning and hasattr(continuous_learning, "stop"):
            await continuous_learning.stop()
            logger.info("Continuous learning stopped")
    except Exception as e:
        logger.warning(f"Failed to stop continuous learning: {e}")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    components = {
        "vector_db": "ok" if vector_db else "not initialized",
        "candidate_gen": "ok" if candidate_gen else "not initialized",
        "ranking_service": "ok" if ranking_service else "not initialized",
        "tagging": "ok" if (visual_tagger or config.lazy_load_tagging_models) else "not initialized",
        "interaction_store": "ok" if interaction_store else "not initialized",
        "item_cf": "ok" if item_cf else "not initialized",
        "user_cf": "ok" if user_cf else "not initialized",
        "hybrid_fusion": "ok" if hybrid_fusion else "not initialized",
        "task_queue": "ok" if (not config.enable_async_task_queue or get_task_queue() is not None) else "not initialized",
        "sasrec": "ok" if sasrec_model else "not initialized",
        "lightgcn": "ok" if lightgcn_model else "not initialized",
        "session_recommender": "ok" if session_recommender else "not initialized",
        "gnn_recommender": "ok" if gnn_recommender else "not initialized",
        "continuous_learning": "ok" if continuous_learning else "not initialized"
    }

    core_components = [
        "vector_db",
        "candidate_gen",
        "ranking_service",
        "interaction_store",
        "item_cf",
        "user_cf",
        "hybrid_fusion"
    ]
    core_ok = all(components.get(name) == "ok" for name in core_components)

    return HealthResponse(
        status="healthy" if core_ok else "degraded",
        components=components
    )


class SequentialRecommendationRequest(BaseModel):
    user_id: str
    num_recommendations: int = Field(default=10, ge=1, le=50)
    exclude_seen: bool = True


class SessionRecommendationRequest(BaseModel):
    user_id: str
    video_id: str  # To add to session
    num_recommendations: int = Field(default=10, ge=1, le=50)
    action: str = Field(default="watch", description="Action to record: watch, like, share")


@app.post("/recommend/sequential")
async def get_sequential_recommendations(request: SequentialRecommendationRequest):
    """
    Get sequential recommendations based on user's long-term history.

    Uses SASRec (Self-Attentive Sequential Recommendation) to model
    temporal patterns in user behavior.
    """
    if not sequential_recommender:
        raise HTTPException(status_code=503, detail="Sequential recommender not available")

    try:
        recommendations = sequential_recommender.recommend(
            user_id=request.user_id,
            top_k=request.num_recommendations,
            exclude_seen=request.exclude_seen
        )

        return {
            "user_id": request.user_id,
            "recommendations": recommendations,
            "rec_source": "sasrec_sequential"
        }
    except Exception as e:
        logger.error(f"Sequential recommendation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/recommend/session")
async def get_session_recommendations(request: SessionRecommendationRequest):
    """
    Get session-based recommendations.

    First adds the video to the user's current session, then generates
    recommendations based on the session context.
    """
    if not session_recommender:
        raise HTTPException(status_code=503, detail="Session recommender not available")

    try:
        # Add to session
        session_recommender.add_to_session(
            user_id=request.user_id,
            video_id=request.video_id,
            interaction_type=request.action
        )

        # Get recommendations
        recommendations = session_recommender.recommend_for_session(
            user_id=request.user_id,
            top_k=request.num_recommendations,
            exclude_seen=True
        )

        return {
            "user_id": request.user_id,
            "recommendations": recommendations,
            "session_length": len(session_recommender.get_session(request.user_id)),
            "rec_source": "sasrec_session"
        }
    except Exception as e:
        logger.error(f"Session recommendation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/users/{user_id}/session")
async def get_user_session(user_id: str):
    """Get the current session items for a user."""
    if not session_recommender:
        raise HTTPException(status_code=503, detail="Session recommender not available")

    session_items = session_recommender.get_session(user_id)
    stats = session_recommender.get_statistics()

    return {
        "user_id": user_id,
        "session_items": session_items,
        "session_length": len(session_items),
        "stats": stats
    }


@app.delete("/users/{user_id}/session")
async def clear_user_session(user_id: str):
    """Clear the session for a user."""
    if not session_recommender:
        raise HTTPException(status_code=503, detail="Session recommender not available")

    session_recommender.clear_session(user_id)
    return {"message": f"Session cleared for user {user_id}"}


@app.post("/recommend/gnn")
async def get_gnn_recommendations(request: RecommendationRequest):
    """
    Get GNN-based recommendations using LightGCN.

    Uses graph neural networks to model high-order user-item
    relationships for collaborative filtering.
    """
    if not gnn_recommender:
        raise HTTPException(status_code=503, detail="GNN recommender not available")

    try:
        recommendations = gnn_recommender.recommend(
            user_id=request.user_id,
            top_k=request.num_recommendations,
            exclude_seen=True
        )

        return {
            "user_id": request.user_id,
            "recommendations": recommendations,
            "rec_source": "lightgcn",
            "graph_stats": gnn_recommender.get_graph_statistics()
        }
    except Exception as e:
        logger.error(f"GNN recommendation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/videos/{video_id}/similar/gnn")
async def get_similar_items_gnn(video_id: str, top_k: int = 20):
    """Get similar videos using GNN embeddings."""
    if not gnn_recommender:
        raise HTTPException(status_code=503, detail="GNN recommender not available")

    try:
        similar_items = gnn_recommender.find_similar_items(
            item_id=video_id,
            top_k=top_k
        )

        return {
            "video_id": video_id,
            "similar_items": similar_items,
            "method": "gnn_embedding"
        }
    except Exception as e:
        logger.error(f"GNN similar items error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/users/{user_id}/recommendations/{video_id}/explain/gnn")
async def explain_gnn_recommendation(user_id: str, video_id: str):
    """Get explanation for a GNN-based recommendation."""
    if not gnn_recommender:
        raise HTTPException(status_code=503, detail="GNN recommender not available")

    explanation = gnn_recommender.explain_recommendation(user_id, video_id)
    return explanation


# ============================================================================
# Continuous Learning Endpoints
# ============================================================================

class TrainingRequest(BaseModel):
    model_type: str  # "sasrec" or "lightgcn"
    force: bool = False


class ContinuousLearningStatus(BaseModel):
    running: bool
    online_learning_enabled: bool
    periodic_training_enabled: bool
    scheduler_status: Dict[str, Any] = {}
    registry_stats: Dict[str, Any] = {}
    online_buffers: Dict[str, Any] = {}
    training_recommendations: Dict[str, List[str]] = {}


@app.get("/continuous-learning/status", response_model=ContinuousLearningStatus)
async def get_continuous_learning_status():
    """Get continuous learning system status."""
    if not continuous_learning:
        raise HTTPException(status_code=503, detail="Continuous learning not available")

    status = continuous_learning.get_status()
    status["training_recommendations"] = continuous_learning.get_training_recommendations()

    return ContinuousLearningStatus(**status)


@app.post("/continuous-learning/train")
async def trigger_training(request: TrainingRequest):
    """
    Manually trigger training for a model type.

    Trains the specified model immediately, bypassing the schedule.
    Useful for on-demand training after significant data changes.
    """
    if not continuous_learning:
        raise HTTPException(status_code=503, detail="Continuous learning not available")

    try:
        # Map string to ModelType
        model_type_map = {
            "sasrec": ModelType.SASREC,
            "lightgcn": ModelType.LIGHTGCN
        }

        model_type = model_type_map.get(request.model_type)
        if not model_type:
            raise HTTPException(status_code=400, detail=f"Invalid model_type: {request.model_type}")

        # Trigger training
        model_id = await continuous_learning.train_model(model_type, force=request.force)

        if model_id:
            return {
                "status": "training_started",
                "model_type": request.model_type,
                "model_id": model_id,
                "message": f"Training started for {request.model_type}"
            }
        else:
            return {
                "status": "training_skipped",
                "model_type": request.model_type,
                "message": "Training skipped (insufficient data or already in progress)"
            }
    except Exception as e:
        logger.error(f"Manual training error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/continuous-learning/models")
async def list_models():
    """List all registered models with their versions and status."""
    if not continuous_learning:
        raise HTTPException(status_code=503, detail="Continuous learning not available")

    try:
        models = []

        for model_type in [ModelType.SASREC, ModelType.LIGHTGCN]:
            type_models = continuous_learning.registry.get_models_by_type(model_type)
            deployed = continuous_learning.registry.get_deployed_model(model_type)

            for model in type_models:
                models.append({
                    "model_id": model.model_id,
                    "model_type": model.model_type.value,
                    "version": model.version,
                    "status": model.status.value,
                    "created_at": model.created_at.isoformat(),
                    "trained_at": model.trained_at.isoformat() if model.trained_at else None,
                    "metrics": model.metrics,
                    "is_deployed": deployed and deployed.model_id == model.model_id,
                    "notes": model.notes
                })

        return {
            "models": models,
            "total": len(models)
        }
    except Exception as e:
        logger.error(f"List models error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/continuous-learning/models/{model_id}")
async def get_model_details(model_id: str):
    """Get detailed information about a specific model."""
    if not continuous_learning:
        raise HTTPException(status_code=503, detail="Continuous learning not available")

    model_metadata = continuous_learning.registry.get_model(model_id)
    if not model_metadata:
        raise HTTPException(status_code=404, detail=f"Model {model_id} not found")

    return {
        "model_id": model_metadata.model_id,
        "model_type": model_metadata.model_type.value,
        "version": model_metadata.version,
        "status": model_metadata.status.value,
        "created_at": model_metadata.created_at.isoformat(),
        "trained_at": model_metadata.trained_at.isoformat() if model_metadata.trained_at else None,
        "metrics": model_metadata.metrics,
        "config": model_metadata.config,
        "data_hash": model_metadata.data_hash,
        "training_samples": model_metadata.training_samples,
        "file_size_bytes": model_metadata.file_size_bytes,
        "notes": model_metadata.notes,
        "model_path": continuous_learning.registry.get_model_path(model_id)
    }


@app.post("/continuous-learning/rollback")
async def rollback_model(model_type: str, to_version: Optional[int] = None):
    """
    Rollback to a previous model version.

    Restores the previously deployed model version.
    """
    if not continuous_learning:
        raise HTTPException(status_code=503, detail="Continuous learning not available")

    try:
        model_type_map = {
            "sasrec": ModelType.SASREC,
            "lightgcn": ModelType.LIGHTGCN
        }

        mt = model_type_map.get(model_type)
        if not mt:
            raise HTTPException(status_code=400, detail=f"Invalid model_type: {model_type}")

        # Rollback
        model_id = continuous_learning.registry.rollback_model(mt, to_version)

        if model_id:
            model = continuous_learning.registry.get_model(model_id)
            return {
                "status": "rolled_back",
                "model_type": model_type,
                "model_id": model_id,
                "version": model.version if model else None,
                "message": f"Rolled back to version {model.version if model else to_version}"
            }
        else:
            raise HTTPException(status_code=400, detail="No previous version found for rollback")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Rollback error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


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
        # Get/derive user profile first so candidate generation can use updated embeddings.
        user_profile = _get_user_profile(request.user_id)
        cache_key = _build_recommendation_cache_key(
            scope="hybrid",
            user_id=request.user_id,
            num_recommendations=request.num_recommendations,
            diversity_factor=request.diversity_factor,
            user_profile=user_profile,
        )
        cached_response = _get_cached_recommendation(cache_key)
        if cached_response:
            return RecommendationResponse(**cached_response)

        # Generate content candidates
        content_candidates = candidate_gen.get_candidates(
            user_id=request.user_id,
            limit=100
        )

        # Get collaborative candidates if available
        cf_candidates: List[Dict[str, Any]] = []
        if item_cf:
            cf_candidates = candidate_gen.get_collaborative_candidates(
                user_id=request.user_id,
                limit=100,
                exclude_seen=True
            )

        # Adaptive fusion for main endpoint
        cold_start_status = candidate_gen.get_user_cold_start_status(request.user_id)
        if hybrid_fusion and cold_start_status.get("is_cold_start"):
            trending_candidates = candidate_gen.get_trending_candidates(limit=20)
            candidates = hybrid_fusion.handle_new_user(
                user_id=request.user_id,
                content_candidates=content_candidates,
                trending_candidates=trending_candidates
            )
        elif hybrid_fusion:
            candidates = hybrid_fusion.fuse_candidates(
                user_id=request.user_id,
                content_candidates=content_candidates,
                cf_candidates=cf_candidates,
                user_profile=user_profile
            )
        else:
            candidates = content_candidates + cf_candidates

        if not candidates:
            logger.warning(f"No candidates found for user {request.user_id}")
            empty_response = RecommendationResponse(
                user_id=request.user_id,
                recommendations=[],
                candidates_considered=0
            )
            _cache_recommendation(cache_key, empty_response.model_dump())
            return empty_response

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
            num_recommendations=request.num_recommendations,
            diversity_factor=request.diversity_factor
        )
        final = [_sanitize_for_response(item) for item in final]

        response = RecommendationResponse(
            user_id=request.user_id,
            recommendations=final,
            candidates_considered=len(candidates)
        )
        _cache_recommendation(cache_key, response.model_dump())
        return response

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

        # Schedule processing asynchronously.
        task_id: Optional[str] = None
        if auto_tag:
            if config.enable_async_task_queue and get_task_queue() is not None:
                task_id = await enqueue_task(
                    process_video,
                    video_id,
                    str(video_path),
                    video.filename,
                    priority=TaskPriority.NORMAL,
                    metadata={"kind": "video_process", "video_id": video_id}
                )
            else:
                background_tasks.add_task(process_video, video_id, str(video_path), video.filename)
        else:
            if config.enable_async_task_queue and get_task_queue() is not None:
                task_id = await enqueue_task(
                    store_video_only,
                    video_id,
                    str(video_path),
                    priority=TaskPriority.LOW,
                    metadata={"kind": "video_store_only", "video_id": video_id}
                )
            else:
                background_tasks.add_task(store_video_only, video_id, str(video_path))

        return VideoUploadResponse(
            video_id=video_id,
            status="processing" if auto_tag else "uploaded",
            task_id=task_id,
            message="Video uploaded successfully. Processing in background."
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


@app.get("/tasks/queue/stats")
async def get_queue_stats():
    """Get async task queue statistics."""
    queue = get_task_queue()
    if not queue:
        raise HTTPException(status_code=503, detail="Task queue not initialized")
    return queue.get_queue_stats()


@app.get("/tasks/{task_id}")
async def get_task_status(task_id: str):
    """Get async processing task status."""
    queue = get_task_queue()
    if not queue:
        raise HTTPException(status_code=503, detail="Task queue not initialized")

    status = await queue.get_task_status(task_id)
    if not status:
        raise HTTPException(status_code=404, detail="Task not found")
    return status


@app.get("/videos")
async def list_videos(limit: int = 100, offset: int = 0):
    """List all videos."""
    if not vector_db:
        raise HTTPException(status_code=503, detail="Vector DB not initialized")

    videos, _ = vector_db.scroll_videos(limit=limit)
    return {
        "videos": [
            {"id": (v.payload or {}).get("video_id", str(v.id)), **(v.payload or {})}
            for v in videos
        ],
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
async def process_video(video_id: str, video_path: str, source_filename: Optional[str] = None):
    """Process video for tagging and storage."""
    await asyncio.to_thread(_process_video_sync, video_id, video_path, source_filename)


async def store_video_only(video_id: str, video_path: str):
    """Store video without tagging."""
    await asyncio.to_thread(_store_video_only_sync, video_id, video_path)


def _process_video_sync(video_id: str, video_path: str, source_filename: Optional[str] = None) -> None:
    """Synchronous video processing implementation for worker threads."""
    try:
        logger.info(f"Processing video {video_id}")
        source_path = Path(video_path)
        source_name = source_filename or source_path.name
        source_stem = Path(source_name).stem

        # Analyze video
        tags = _analyze_video_content_sync(video_path)

        # Generate embedding
        visual = _ensure_visual_tagger()
        embedding = visual.get_embedding(video_path) if visual else None

        # Store in vector DB
        if vector_db and embedding is not None:
            uploaded_at = datetime.now(timezone.utc).isoformat()
            title = source_stem.replace("_", " ").strip()
            payload = {
                "video_id": video_id,
                "video_path": video_path,
                "filename": source_name,
                "title": title,
                "genres": tags.get("genres", {}),
                "moods": tags.get("moods", {}),
                "topics": tags.get("topics", []),
                "keywords": tags.get("keywords", []),
                "objects": tags.get("objects", []),
                "transcript": tags.get("transcript", ""),
                "transcript_language": tags.get("language", "unknown"),
                "uploaded_at": uploaded_at,
                "upload_date": uploaded_at
            }
            vector_db.upsert_video(video_id, embedding, payload)

        logger.info(f"Video {video_id} processed successfully")
    except Exception as e:
        logger.error(f"Error processing video {video_id}: {e}")


def _store_video_only_sync(video_id: str, video_path: str) -> None:
    """Synchronous store-only implementation for worker threads."""
    # Prefer real visual embeddings for better recommendation quality.
    import numpy as np
    embedding = None

    visual = _ensure_visual_tagger()
    if visual:
        try:
            embedding = visual.get_embedding(video_path)
        except Exception as e:
            logger.warning(f"Failed to compute visual embedding for {video_id}: {e}")

    if embedding is None:
        # Deterministic fallback (stable across restarts).
        embedding = np.zeros(config.embedding_dim, dtype=float)
        embedding[stable_index(video_id, config.embedding_dim)] = 1.0

    if vector_db:
        vector_db.upsert_video(
            video_id,
            embedding,
            {"video_id": video_id, "video_path": video_path}
        )


async def analyze_video_content(video_path: str) -> Dict[str, Any]:
    """Analyze video content using all taggers."""
    return await asyncio.to_thread(_analyze_video_content_sync, video_path)


def _analyze_video_content_sync(video_path: str) -> Dict[str, Any]:
    """Synchronous video analysis implementation for worker threads."""
    tags = {
        "genres": {},
        "moods": {},
        "topics": [],
        "keywords": [],
        "objects": [],
        "transcript": "",
        "language": "unknown",
    }
    timings = {"visual_s": 0.0, "audio_s": 0.0, "text_s": 0.0}
    started_at = perf_counter()

    try:
        visual = _ensure_visual_tagger()
        audio = _ensure_audio_tagger()
        text = _ensure_text_tagger()
        fusion = _ensure_tag_fusion()
        transcript_text = ""

        # Visual analysis
        if visual:
            visual_started = perf_counter()
            frame_count = max(1, min(8, int(config.max_frames)))
            frames = visual.sample_frames(video_path, num_frames=frame_count)
            visual_tags = visual.classify_frames(frames)
            tags["genres"].update(visual_tags.get("genres", {}))
            tags["moods"].update(visual_tags.get("moods", {}))

            # Extract objects from frames
            if config.enable_object_detection:
                object_frames = frames[:max(1, config.yolo_max_frames)]
                objects = visual.extract_objects(object_frames)
                tags["objects"] = objects
            timings["visual_s"] = round(perf_counter() - visual_started, 3)

        # Audio analysis
        if audio:
            audio_started = perf_counter()
            audio_tags = audio.analyze(video_path)
            tags["moods"].update(audio_tags.get("audio_moods", {}))
            transcript_text = (audio_tags.get("transcript") or "").strip()
            tags["transcript"] = transcript_text
            tags["language"] = audio_tags.get("language", "unknown")
            timings["audio_s"] = round(perf_counter() - audio_started, 3)
            audio_breakdown = audio_tags.get("timings", {}) or {}
            if audio_breakdown:
                logger.info(
                    "Audio breakdown: extract=%.3fs transcribe=%.3fs features=%.3fs classify=%.3fs",
                    float(audio_breakdown.get("extract_s", 0.0)),
                    float(audio_breakdown.get("transcribe_s", 0.0)),
                    float(audio_breakdown.get("features_s", 0.0)),
                    float(audio_breakdown.get("classify_s", 0.0)),
                )

        # Text analysis
        if text and transcript_text:
            text_started = perf_counter()
            text_tags = text.analyze(transcript_text)
            tags["genres"].update(text_tags.get("genres", {}))
            tags["moods"].update(text_tags.get("moods", {}))
            tags["topics"] = text_tags.get("topics", [])
            topic_keywords = [
                str(topic).strip()
                for topic in text_tags.get("topics", [])
                if str(topic).strip()
            ]
            local_keywords = text.extract_keywords(transcript_text, max_keywords=10)
            needs_extra_llm = (
                config.keyword_extraction_method == "groq"
                and text_tags.get("analyzer") != "groq"
            )
            llm_keywords = audio.extract_keywords(
                transcript_text,
                max_keywords=10,
                use_llm=True
            ) if needs_extra_llm else []
            merged_keywords: List[str] = []
            seen_keywords = set()
            for kw in topic_keywords + llm_keywords + local_keywords:
                normalized = str(kw).strip().lower()
                if not normalized or normalized in seen_keywords:
                    continue
                seen_keywords.add(normalized)
                merged_keywords.append(normalized)
                if len(merged_keywords) >= 10:
                    break
            tags["keywords"] = merged_keywords
            timings["text_s"] = round(perf_counter() - text_started, 3)

        # Fuse tags
        if fusion:
            fused = fusion.fuse_tags(
                {"genres": tags["genres"], "moods": tags["moods"]},
                {"audio_moods": tags["moods"]},
                {"genres": {}, "moods": {}, "topics": tags["topics"]}
            )
            # Preserve non-fused metadata (keywords/objects) and avoid wiping
            # useful weak signals when fusion threshold is strict.
            fused_genres = fused.get("genres", {}) or {}
            fused_moods = fused.get("moods", {}) or {}
            tags["genres"] = fused_genres or tags["genres"]
            tags["moods"] = fused_moods or tags["moods"]
            tags["topics"] = fused.get("topics", tags["topics"]) or tags["topics"]

        # Fallback metadata enrichment from filename when transcript/object
        # extraction is sparse or unavailable.
        stem_tokens = [
            t.strip(" _-").lower()
            for t in Path(video_path).stem.replace(".", " ").split()
            if len(t.strip(" _-")) > 2
        ]
        if not tags["keywords"] and stem_tokens:
            tags["keywords"] = stem_tokens[:10]
        if not tags["topics"] and stem_tokens:
            tags["topics"] = stem_tokens[:10]

        total_s = round(perf_counter() - started_at, 3)
        logger.info(
            "Video analysis timing: total=%.3fs visual=%.3fs audio=%.3fs text=%.3fs",
            total_s,
            timings["visual_s"],
            timings["audio_s"],
            timings["text_s"],
        )
        return tags

    except Exception as e:
        logger.error(f"Error analyzing video: {e}")
        return tags


@app.get("/recommend/collaborative/{user_id}")
async def get_collaborative_recommendations(
    user_id: str,
    num_recommendations: int = 10
):
    """
    Get collaborative filtering recommendations for a user.

    Args:
        user_id: User identifier
        num_recommendations: Number of recommendations

    Returns:
        Collaborative filtering recommendations
    """
    if not item_cf:
        raise HTTPException(status_code=503, detail="Item-based CF not initialized")

    try:
        user_profile = _get_user_profile(user_id)
        cache_key = _build_recommendation_cache_key(
            scope="collaborative",
            user_id=user_id,
            num_recommendations=num_recommendations,
            diversity_factor=config.diversity_factor,
            user_profile=user_profile,
        )
        cached_response = _get_cached_recommendation(cache_key)
        if cached_response:
            return cached_response

        candidates = item_cf.get_candidates(
            user_id=user_id,
            limit=num_recommendations * 2,
            exclude_seen=True
        )

        # Rank and apply diversity
        if ranking_service:
            ranked = ranking_service.rank_candidates(user_id, candidates, user_profile)
            final = ranking_service.get_final_recommendations(
                user_id, ranked, user_profile, num_recommendations
            )
        else:
            final = candidates[:num_recommendations]
        final = [_sanitize_for_response(item) for item in final]

        response = {
            "user_id": user_id,
            "recommendations": final,
            "count": len(final)
        }
        _cache_recommendation(cache_key, response)
        return response

    except Exception as e:
        logger.error(f"Collaborative recommendation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/similarity/items/{video_id}")
async def get_similar_items(
    video_id: str,
    limit: int = 20
):
    """
    Get similar items for a video using collaborative filtering.

    Args:
        video_id: Video identifier
        limit: Maximum number of similar items

    Returns:
        List of similar items with similarity scores
    """
    if not similarity_computer:
        raise HTTPException(status_code=503, detail="Similarity computer not initialized")

    try:
        similar_items = similarity_computer.get_similar_items(video_id, limit)

        # Enrich with video details
        enriched = []
        for item in similar_items:
            item_id = item.get("video_id")
            if item_id and vector_db:
                video = vector_db.get_video(item_id)
                if video and video.payload:
                    item["metadata"] = video.payload

            enriched.append(item)

        return {
            "video_id": video_id,
            "similar_items": enriched,
            "count": len(enriched)
        }

    except Exception as e:
        logger.error(f"Similar items error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/user/{user_id}/cold-start")
async def get_cold_start_status(user_id: str):
    """
    Check if a user is in cold-start state.

    Args:
        user_id: User identifier

    Returns:
        Cold-start status information
    """
    if not candidate_gen:
        raise HTTPException(status_code=503, detail="Candidate generator not initialized")

    try:
        status = candidate_gen.get_user_cold_start_status(user_id)
        return {
            "user_id": user_id,
            **status
        }

    except Exception as e:
        logger.error(f"Cold start status error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/compute-similarities")
async def compute_similarities(background_tasks: BackgroundTasks):
    """
    Trigger background job to compute item and user similarities.

    Returns:
        Job status
    """
    if not similarity_computer:
        raise HTTPException(status_code=503, detail="Similarity computer not initialized")

    try:
        background_tasks.add_task(_compute_all_similarities)
        return {
            "status": "started",
            "message": "Similarity computation (item + user) started in background"
        }

    except Exception as e:
        logger.error(f"Similarity computation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


async def _compute_all_similarities():
    """Background task to compute all item and user similarities."""
    try:
        if similarity_computer and interaction_store:
            item_rows = similarity_computer.store_similarities_batch()
            user_rows = similarity_computer.store_user_similarities_batch()
            logger.info(
                "Computed and stored similarities: item_rows=%s user_rows=%s",
                item_rows,
                user_rows,
            )
    except Exception as e:
        logger.error(f"Error computing similarities: {e}")


# ============================================================================
# Enhanced Analysis Endpoints (Production Features)
# ============================================================================

class EnhancedAnalysisRequest(BaseModel):
    """Request for enhanced video analysis."""
    video_id: str
    include_visual: bool = True
    include_audio: bool = True
    include_content_understanding: bool = True
    include_quality_assessment: bool = True
    use_cache: bool = True


@app.post("/videos/{video_id}/analyze-enhanced")
async def analyze_video_enhanced(
    video_id: str,
    request: EnhancedAnalysisRequest,
    background_tasks: BackgroundTasks
):
    """
    Perform enhanced video analysis with all production features.

    Args:
        video_id: Video identifier
        request: Enhanced analysis request with feature flags

    Returns:
        Enhanced analysis results with version 2.0 schema
    """
    # Get video from vector DB
    if not vector_db:
        raise HTTPException(status_code=503, detail="Vector DB not initialized")

    video = vector_db.get_video(video_id)
    if not video or not video.payload:
        raise HTTPException(status_code=404, detail="Video not found")

    video_path = video.payload.get("video_path")
    if not video_path:
        raise HTTPException(status_code=400, detail="Video has no path")

    # Check cache first
    if request.use_cache and video_cache:
        cached = video_cache.get_cached_analysis(video_path, "enhanced")
        if cached:
            logger.info(f"Returning cached enhanced analysis for {video_id}")
            return {"video_id": video_id, **cached, "cached": True}

    # Schedule enhanced analysis in background
    background_tasks.add_task(_run_enhanced_analysis, video_id, video_path, request)

    return {
        "video_id": video_id,
        "status": "processing",
        "message": "Enhanced analysis started in background"
    }


async def _run_enhanced_analysis(
    video_id: str,
    video_path: str,
    request: EnhancedAnalysisRequest
):
    """Background task for enhanced video analysis."""
    try:
        logger.info(f"Running enhanced analysis for {video_id}")

        result = {
            "video_id": video_id,
            "analysis_version": "2.0",
            "visual_analysis": {},
            "audio_analysis": {},
            "content_understanding": {},
            "quality_metrics": {},
            "recommendation_features": {}
        }

        # Enhanced visual analysis
        if request.include_visual and enhanced_visual_analyzer:
            visual_result = enhanced_visual_analyzer.analyze_video(video_path, video_id)
            result["visual_analysis"] = enhanced_visual_analyzer.to_dict(visual_result)

        # Enhanced audio analysis
        if request.include_audio and enhanced_audio_analyzer:
            audio_result = enhanced_audio_analyzer.analyze_video(video_path, video_id)
            result["audio_analysis"] = enhanced_audio_analyzer.to_dict(audio_result)

        # Content understanding
        if request.include_content_understanding and content_understanding_analyzer:
            # Get transcript
            transcript = ""
            audio = _ensure_audio_tagger()
            if audio:
                trans = audio.transcribe(video_path)
                transcript = trans.get("text", "")

            content_result = content_understanding_analyzer.analyze_content(
                video_path, transcript, video_id=video_id
            )
            result["content_understanding"] = content_understanding_analyzer.to_dict(content_result)

        # Quality assessment
        if request.include_quality_assessment and video_quality_assessor:
            quality_result = video_quality_assessor.assess_video(
                video_path, video_id,
                audio_analysis=result.get("audio_analysis"),
                visual_analysis=result.get("visual_analysis")
            )
            result["quality_metrics"] = video_quality_assessor.to_dict(quality_result)

        # Generate recommendation features
        result["recommendation_features"] = _generate_recommendation_features_from_enhanced(result)

        # Cache the result
        if video_cache:
            video_cache.cache_video_analysis(video_path, result, "enhanced")

        # Update in vector DB
        if vector_db:
            video_data = vector_db.get_video(video_id)
            payload = {}
            if video_data and video_data.payload:
                payload = video_data.payload.copy()
            payload["enhanced_analysis"] = result
            payload["video_path"] = video_path
            # Get or create embedding
            visual = _ensure_visual_tagger()
            if visual:
                embedding = visual.get_embedding(video_path)
                vector_db.upsert_video(video_id, embedding, payload)

        logger.info(f"Enhanced analysis complete for {video_id}")

    except Exception as e:
        logger.error(f"Enhanced analysis failed for {video_id}: {e}")


def _generate_recommendation_features_from_enhanced(result: Dict[str, Any]) -> Dict[str, float]:
    """Generate recommendation features from enhanced analysis."""
    features = {
        "engagement_score": 0.5,
        "production_value": 0.5,
        "content_quality": 0.5,
        "technical_quality": 0.5,
        "aesthetic_score": 0.5,
        "pace_score": 0.5,
        "narrative_score": 0.5
    }

    # Extract from quality metrics
    quality = result.get("quality_metrics", {})
    if quality:
        features["technical_quality"] = quality.get("overall_score", 0.5)
        qm = quality.get("quality_metrics", quality)
        features["production_value"] = qm.get("production_value", {}).get("overall_production_value", 0.5)
        features["content_quality"] = qm.get("content_quality", {}).get("overall_content_quality", 0.5)

    # Extract from visual analysis
    visual = result.get("visual_analysis", {})
    if visual:
        va = visual.get("visual_analysis", visual)
        aesthetics = va.get("aesthetics", {})
        if aesthetics and aesthetics.get("color_palette"):
            features["aesthetic_score"] = 0.7

        pace = va.get("pace", {})
        if pace:
            features["pace_score"] = pace.get("energy_level", 0.5)

    # Extract from content understanding
    content = result.get("content_understanding", {})
    if content:
        cu = content.get("content_understanding", content)
        narrative = cu.get("narrative_structure", {})
        if narrative and narrative.get("has_intro") and narrative.get("has_outro"):
            features["narrative_score"] = 0.8

        # Check for engaging content types
        content_type = cu.get("content_type", {})
        if content_type.get("primary_type") in ["tutorial", "review", "vlog"]:
            features["engagement_score"] = 0.7

    # Calculate overall engagement score
    features["engagement_score"] = (
        features["production_value"] * 0.3 +
        features["content_quality"] * 0.3 +
        features["aesthetic_score"] * 0.2 +
        features["pace_score"] * 0.1 +
        features["narrative_score"] * 0.1
    )

    return features


@app.get("/videos/{video_id}/keyframes")
async def get_video_keyframes(video_id: str, limit: int = 5):
    """
    Get keyframe candidates for a video.

    Args:
        video_id: Video identifier
        limit: Maximum number of keyframes to return

    Returns:
        Keyframe candidates with scores
    """
    if not vector_db:
        raise HTTPException(status_code=503, detail="Vector DB not initialized")

    video = vector_db.get_video(video_id)
    if not video or not video.payload:
        raise HTTPException(status_code=404, detail="Video not found")

    # Check enhanced analysis
    enhanced = video.payload.get("enhanced_analysis", {})
    if enhanced:
        visual = enhanced.get("visual_analysis", {})
        va = visual.get("visual_analysis", visual)
        keyframes = va.get("keyframes", [])

        return {
            "video_id": video_id,
            "keyframes": keyframes[:limit],
            "count": len(keyframes[:limit])
        }

    # Generate keyframes if enhanced analysis not available
    if enhanced_visual_analyzer:
        video_path = video.payload.get("video_path")
        if video_path:
            analysis = enhanced_visual_analyzer.analyze_video(video_path, video_id)
            keyframes = [
                {
                    "timestamp": k.timestamp,
                    "frame_index": k.frame_index,
                    "score": k.score,
                    "reason": k.reason,
                    "features": k.features
                }
                for k in analysis.keyframes
            ]

            return {
                "video_id": video_id,
                "keyframes": keyframes[:limit],
                "count": len(keyframes[:limit])
            }

    return {"video_id": video_id, "keyframes": [], "count": 0}


@app.get("/metrics")
async def get_metrics():
    """
    Get system metrics and statistics.

    Returns:
        Current system metrics
    """
    if not metrics_collector:
        raise HTTPException(status_code=503, detail="Metrics collector not initialized")

    return metrics_collector.get_all_metrics()


@app.get("/experiments")
async def list_experiments(status: Optional[str] = None):
    """
    List all A/B testing experiments.

    Args:
        status: Optional filter by status (draft, running, completed)

    Returns:
        List of experiments
    """
    if not experimentation_framework:
        raise HTTPException(status_code=503, detail="Experimentation framework not initialized")

    from ..utils.experimentation import ExperimentStatus

    status_filter = None
    if status:
        try:
            status_filter = ExperimentStatus(status)
        except ValueError:
            pass

    experiments = experimentation_framework.list_experiments(status_filter)

    return {
        "experiments": [
            {
                "name": e.name,
                "description": e.description,
                "status": e.status.value,
                "variants": [{"name": v.name, "weight": v.weight} for v in e.variants],
                "created_at": e.created_at.isoformat(),
                "tags": e.tags
            }
            for e in experiments
        ],
        "count": len(experiments)
    }


@app.post("/experiments/{experiment_name}/start")
async def start_experiment(experiment_name: str):
    """Start an A/B testing experiment."""
    if not experimentation_framework:
        raise HTTPException(status_code=503, detail="Experimentation framework not initialized")

    try:
        experimentation_framework.start_experiment(experiment_name)
        return {"status": "started", "experiment": experiment_name}
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/experiments/{experiment_name}/results")
async def get_experiment_results(experiment_name: str):
    """Get results for an A/B testing experiment."""
    if not experimentation_framework:
        raise HTTPException(status_code=503, detail="Experimentation framework not initialized")

    try:
        results = experimentation_framework.analyze_experiment(experiment_name)
        return {
            "experiment_name": experiment_name,
            "variant_stats": results.variant_stats,
            "winner": results.winner,
            "is_significant": results.is_significant,
            "recommendation": results.recommendation
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


# Helper functions
def _profile_cache_signature(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Build a compact, stable profile signature for cache keys."""
    genres = profile.get("genre_affinity") or {}
    moods = profile.get("mood_affinity") or {}
    return {
        "profile_source": profile.get("profile_source", "unknown"),
        "profile_updated_at": profile.get("profile_updated_at", ""),
        "genres": sorted(genres.items())[:10],
        "moods": sorted(moods.items())[:8],
    }


def _build_recommendation_cache_key(
    scope: str,
    user_id: str,
    num_recommendations: int,
    diversity_factor: float,
    user_profile: Dict[str, Any],
) -> Optional[str]:
    """Build deterministic cache key for recommendation responses."""
    if not video_cache or not config.enable_cache or not config.enable_recommendation_cache:
        return None

    raw = {
        "scope": scope,
        "user_id": user_id,
        "num_recommendations": num_recommendations,
        "diversity_factor": round(float(diversity_factor), 4),
        "profile": _profile_cache_signature(user_profile),
    }
    payload = json.dumps(raw, sort_keys=True, separators=(",", ":"))
    digest = hashlib.md5(payload.encode()).hexdigest()
    return f"recommend:{scope}:{digest}"


def _get_cached_recommendation(key: Optional[str]) -> Optional[Dict[str, Any]]:
    """Get cached recommendation response."""
    if not key or not video_cache:
        return None
    cached = video_cache.get(key)
    if isinstance(cached, dict):
        return cached
    return None


def _cache_recommendation(key: Optional[str], value: Dict[str, Any]) -> None:
    """Cache recommendation response with short TTL."""
    if not key or not video_cache:
        return
    video_cache.set(
        key=key,
        value=value,
        ttl=config.recommendation_cache_ttl,
        tags=["recommendations"],
    )


def _get_user_profile(user_id: str) -> Dict[str, Any]:
    """Get user profile, deriving affinities from interaction history when needed."""
    if vector_db:
        user = vector_db.get_user(user_id)
        if user and user.payload:
            genres = user.payload.get("genre_affinity") or {}
            moods = user.payload.get("mood_affinity") or {}
            if genres or moods or user.payload.get("profile_source") == "derived_from_interactions":
                return user.payload

    derived = _build_profile_from_interactions(user_id)
    derived_embedding = _derive_user_embedding_from_interactions(user_id)
    if derived or derived_embedding is not None:
        payload = derived or {
            "user_id": user_id,
            "genre_affinity": {},
            "mood_affinity": {},
            "profile_source": "derived_from_interactions",
            "profile_updated_at": datetime.now(timezone.utc).isoformat()
        }

        # Backfill user profile to vector DB for future content-based retrieval.
        if vector_db:
            embedding = derived_embedding if derived_embedding is not None else _create_user_embedding_from_affinities(
                payload.get("genre_affinity", {}),
                payload.get("mood_affinity", {})
            )
            vector_db.upsert_user(
                user_id=user_id,
                embedding=embedding,
                payload=payload
            )
        return payload

    # Default profile
    return {
        "user_id": user_id,
        "genre_affinity": {},
        "mood_affinity": {}
    }


def _create_user_embedding(profile: UserProfile) -> Any:
    """Create user embedding from profile."""
    return _create_user_embedding_from_affinities(
        profile.genre_affinity or {},
        profile.mood_affinity or {}
    )


def _create_user_embedding_from_affinities(
    genre_affinity: Dict[str, float],
    mood_affinity: Dict[str, float]
) -> Any:
    """Create user embedding from affinity dictionaries."""
    import numpy as np

    # Simple embedding based on preferences
    embedding = np.zeros(config.embedding_dim)

    # Add genre affinity
    for genre, score in genre_affinity.items():
        idx = stable_index(genre, config.embedding_dim)
        embedding[idx] += score * 0.5

    # Add mood affinity
    for mood, score in mood_affinity.items():
        idx = stable_index(mood, config.embedding_dim)
        embedding[idx] += score * 0.3

    # Normalize
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm

    return embedding


def _build_profile_from_interactions(user_id: str) -> Optional[Dict[str, Any]]:
    """Infer user affinities from watched content and interaction strength."""
    if not interaction_store or not vector_db:
        return None

    interactions = interaction_store.get_user_interactions(user_id=user_id, limit=500)
    if not interactions:
        return None

    genre_scores: Dict[str, float] = {}
    mood_scores: Dict[str, float] = {}
    contributing = 0

    for interaction in interactions:
        video = vector_db.get_video(interaction.video_id)
        payload = video.payload if (video and video.payload) else {}
        genres = payload.get("genres") or {}
        moods = payload.get("moods") or {}

        if not genres and not moods:
            continue

        rating = float(interaction.rating_score or 0.0)
        completion = float(interaction.completion_rate or 0.0)
        watch_weight = max(0.05, (0.65 * rating) + (0.35 * completion))

        for genre, g_score in genres.items():
            genre_scores[genre] = genre_scores.get(genre, 0.0) + (watch_weight * float(g_score))
        for mood, m_score in moods.items():
            mood_scores[mood] = mood_scores.get(mood, 0.0) + (watch_weight * float(m_score))

        contributing += 1

    if contributing == 0:
        return None

    def _normalize(scores: Dict[str, float], top_k: int) -> Dict[str, float]:
        if not scores:
            return {}
        sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        max_score = max(v for _, v in sorted_items) or 1.0
        return {k: round(v / max_score, 4) for k, v in sorted_items}

    return {
        "user_id": user_id,
        "genre_affinity": _normalize(genre_scores, top_k=10),
        "mood_affinity": _normalize(mood_scores, top_k=8),
        "profile_source": "derived_from_interactions",
        "profile_updated_at": datetime.now(timezone.utc).isoformat()
    }


def _derive_user_embedding_from_interactions(user_id: str) -> Optional[Any]:
    """Derive user embedding from watched video embeddings."""
    if not interaction_store or not vector_db:
        return None

    interactions = interaction_store.get_user_interactions(user_id=user_id, limit=300)
    if not interactions:
        return None

    import numpy as np
    weighted_sum = np.zeros(config.embedding_dim, dtype=float)
    total_weight = 0.0

    for interaction in interactions:
        video = vector_db.get_video(interaction.video_id)
        vector = getattr(video, "vector", None) if video else None
        if vector is None:
            continue

        weight = max(
            0.05,
            0.60 * float(interaction.rating_score or 0.0) +
            0.40 * float(interaction.completion_rate or 0.0)
        )
        weighted_sum += np.array(vector, dtype=float) * weight
        total_weight += weight

    if total_weight <= 0:
        return None

    embedding = weighted_sum / total_weight
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    return embedding


def _sanitize_for_response(value: Any) -> Any:
    """Convert runtime objects (e.g., numpy arrays) to JSON-safe values."""
    if isinstance(value, dict):
        sanitized = {k: _sanitize_for_response(v) for k, v in value.items()}
        if not sanitized.get("title"):
            fallback_title = sanitized.get("video_name") or sanitized.get("filename")
            if not fallback_title and sanitized.get("video_path"):
                fallback_title = Path(str(sanitized["video_path"])).stem
            if fallback_title:
                sanitized["title"] = str(fallback_title).replace("_", " ").strip()
        return sanitized
    if isinstance(value, list):
        return [_sanitize_for_response(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            return str(value)
    return value
