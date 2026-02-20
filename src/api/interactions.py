"""API endpoints for tracking user interactions.

This module provides endpoints for recording user interactions with videos,
which are essential for collaborative filtering recommendations.
"""
from fastapi import APIRouter, HTTPException, BackgroundTasks, Query
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime, timezone

from ..recommendation.interaction_store import (
    InteractionStore,
    UserInteraction,
    create_interaction_store
)
from ..utils.vector_db import VectorDBClient
from ..utils.logger import get_logger

logger = get_logger(__name__)

# Create router
router = APIRouter(prefix="/interactions", tags=["interactions"])

# Global components
interaction_store: Optional[InteractionStore] = None


def init_interactions_api(vector_db: VectorDBClient):
    """Initialize the interactions API with dependencies."""
    global interaction_store
    interaction_store = create_interaction_store(vector_db=vector_db)
    interaction_store.ensure_collections()
    logger.info("Interactions API initialized")


# Request/Response Models
class TrackInteractionRequest(BaseModel):
    """Request to track a user interaction."""
    user_id: str = Field(..., description="User identifier")
    video_id: str = Field(..., description="Video identifier")
    interaction_type: str = Field(default="view", description="Type of interaction")
    watch_duration: float = Field(default=0.0, ge=0, description="Watch duration in seconds")
    completion_rate: float = Field(default=0.0, ge=0, le=1, description="Completion rate (0-1)")
    liked: bool = Field(default=False, description="Whether the user liked the video")
    shared: bool = Field(default=False, description="Whether the user shared the video")
    clicked: bool = Field(default=False, description="Whether the user clicked the video")
    skipped: bool = Field(default=False, description="Whether the user skipped the video")


class TrackInteractionResponse(BaseModel):
    """Response for tracking interaction."""
    success: bool
    message: str
    rating_score: float


class UserInteractionsResponse(BaseModel):
    """Response for user interactions."""
    user_id: str
    interactions: List[Dict[str, Any]]
    count: int


class ItemInteractionsResponse(BaseModel):
    """Response for item interactions."""
    video_id: str
    interactions: List[Dict[str, Any]]
    count: int


class InteractionStatsResponse(BaseModel):
    """Response for interaction statistics."""
    video_id: str
    count: float
    avg_rating: float
    max_rating: float
    min_rating: float
    total_completions: float
    completion_rate: float


class TopRatedResponse(BaseModel):
    """Response for top rated items."""
    user_id: str
    top_rated: List[Dict[str, Any]]


# Endpoints
@router.post("/track", response_model=TrackInteractionResponse)
async def track_interaction(request: TrackInteractionRequest):
    """
    Record a user interaction with a video.

    This endpoint tracks various user interactions including views, likes, shares,
    and other engagement signals. These interactions are used for collaborative
    filtering and building user profiles.

    Args:
        request: Interaction details

    Returns:
        Success status and computed rating score
    """
    if not interaction_store:
        raise HTTPException(status_code=503, detail="Interaction store not initialized")

    try:
        # Create interaction object
        interaction = UserInteraction(
            user_id=request.user_id,
            video_id=request.video_id,
            interaction_type=request.interaction_type,
            watch_duration=request.watch_duration,
            completion_rate=request.completion_rate,
            liked=request.liked,
            shared=request.shared,
            clicked=request.clicked,
            skipped=request.skipped
        )

        # Store interaction
        success = interaction_store.store_interaction(interaction)

        if success:
            logger.info(
                f"Tracked {request.interaction_type} interaction: "
                f"user={request.user_id}, video={request.video_id}"
            )
            return TrackInteractionResponse(
                success=True,
                message="Interaction recorded successfully",
                rating_score=interaction.rating_score or 0.0
            )
        else:
            raise HTTPException(status_code=500, detail="Failed to store interaction")

    except Exception as e:
        logger.error(f"Error tracking interaction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/track-batch", response_model=Dict[str, Any])
async def track_interactions_batch(requests: List[TrackInteractionRequest]):
    """
    Record multiple user interactions in batch.

    Args:
        requests: List of interaction details

    Returns:
        Success status and count of stored interactions
    """
    if not interaction_store:
        raise HTTPException(status_code=503, detail="Interaction store not initialized")

    try:
        interactions = []
        for req in requests:
            interaction = UserInteraction(
                user_id=req.user_id,
                video_id=req.video_id,
                interaction_type=req.interaction_type,
                watch_duration=req.watch_duration,
                completion_rate=req.completion_rate,
                liked=req.liked,
                shared=req.shared,
                clicked=req.clicked,
                skipped=req.skipped
            )
            interactions.append(interaction)

        count = interaction_store.store_interactions_batch(interactions)

        logger.info(f"Batch tracked {count} interactions")
        return {
            "success": True,
            "message": f"Stored {count} interactions",
            "count": count
        }

    except Exception as e:
        logger.error(f"Error tracking batch interactions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/user/{user_id}", response_model=UserInteractionsResponse)
async def get_user_interactions(
    user_id: str,
    limit: int = Query(default=100, ge=1, le=1000),
    min_rating: Optional[float] = Query(default=None, ge=0, le=1)
):
    """
    Get all interactions for a user.

    Args:
        user_id: User identifier
        limit: Maximum number of interactions to return
        min_rating: Minimum rating score to filter

    Returns:
        List of user interactions
    """
    if not interaction_store:
        raise HTTPException(status_code=503, detail="Interaction store not initialized")

    try:
        interactions = interaction_store.get_user_interactions(
            user_id=user_id,
            limit=limit,
            min_rating=min_rating
        )

        return UserInteractionsResponse(
            user_id=user_id,
            interactions=[i.to_payload() for i in interactions],
            count=len(interactions)
        )

    except Exception as e:
        logger.error(f"Error getting user interactions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/item/{video_id}", response_model=ItemInteractionsResponse)
async def get_item_interactions(
    video_id: str,
    limit: int = Query(default=100, ge=1, le=1000)
):
    """
    Get all interactions for a video.

    Args:
        video_id: Video identifier
        limit: Maximum number of interactions to return

    Returns:
        List of item interactions
    """
    if not interaction_store:
        raise HTTPException(status_code=503, detail="Interaction store not initialized")

    try:
        interactions = interaction_store.get_item_interactions(
            video_id=video_id,
            limit=limit
        )

        return ItemInteractionsResponse(
            video_id=video_id,
            interactions=[i.to_payload() for i in interactions],
            count=len(interactions)
        )

    except Exception as e:
        logger.error(f"Error getting item interactions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/user/{user_id}/top-rated", response_model=TopRatedResponse)
async def get_user_top_rated(
    user_id: str,
    limit: int = Query(default=50, ge=1, le=100)
):
    """
    Get user's top rated videos.

    Args:
        user_id: User identifier
        limit: Maximum number of items to return

    Returns:
        List of top rated (video_id, rating_score) pairs
    """
    if not interaction_store:
        raise HTTPException(status_code=503, detail="Interaction store not initialized")

    try:
        top_rated = interaction_store.get_top_rated_items(
            user_id=user_id,
            limit=limit
        )

        return TopRatedResponse(
            user_id=user_id,
            top_rated=[{"video_id": vid, "rating_score": score} for vid, score in top_rated]
        )

    except Exception as e:
        logger.error(f"Error getting top rated items: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/item/{video_id}/stats", response_model=InteractionStatsResponse)
async def get_item_stats(video_id: str):
    """
    Get rating statistics for a video.

    Args:
        video_id: Video identifier

    Returns:
        Video rating statistics
    """
    if not interaction_store:
        raise HTTPException(status_code=503, detail="Interaction store not initialized")

    try:
        stats = interaction_store.get_item_rating_stats(video_id=video_id)

        return InteractionStatsResponse(**stats)

    except Exception as e:
        logger.error(f"Error getting item stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/user/{user_id}/count")
async def get_user_interaction_count(user_id: str):
    """
    Get total interaction count for a user.

    Args:
        user_id: User identifier

    Returns:
        User interaction count
    """
    if not interaction_store:
        raise HTTPException(status_code=503, detail="Interaction store not initialized")

    try:
        count = interaction_store.get_interaction_count(user_id=user_id)
        return {"user_id": user_id, "count": count}

    except Exception as e:
        logger.error(f"Error getting user count: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/user/{user_id}")
async def delete_user_interactions(user_id: str):
    """
    Delete all interactions for a user.

    Args:
        user_id: User identifier

    Returns:
        Success status
    """
    if not interaction_store:
        raise HTTPException(status_code=503, detail="Interaction store not initialized")

    try:
        success = interaction_store.delete_user_interactions(user_id=user_id)

        if success:
            return {"success": True, "message": f"Deleted interactions for user {user_id}"}
        else:
            raise HTTPException(status_code=500, detail="Failed to delete interactions")

    except Exception as e:
        logger.error(f"Error deleting user interactions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/users/all")
async def get_all_users(limit: int = Query(default=10000, ge=1, le=100000)):
    """
    Get all users with interactions.

    Args:
        limit: Maximum users to return

    Returns:
        List of unique user IDs
    """
    if not interaction_store:
        raise HTTPException(status_code=503, detail="Interaction store not initialized")

    try:
        user_ids = interaction_store.get_all_user_ids(limit=limit)
        return {"user_ids": user_ids, "count": len(user_ids)}

    except Exception as e:
        logger.error(f"Error getting all users: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/videos/all")
async def get_all_videos(limit: int = Query(default=10000, ge=1, le=100000)):
    """
    Get all videos with interactions.

    Args:
        limit: Maximum videos to return

    Returns:
        List of unique video IDs
    """
    if not interaction_store:
        raise HTTPException(status_code=503, detail="Interaction store not initialized")

    try:
        video_ids = interaction_store.get_all_video_ids(limit=limit)
        return {"video_ids": video_ids, "count": len(video_ids)}

    except Exception as e:
        logger.error(f"Error getting all videos: {e}")
        raise HTTPException(status_code=500, detail=str(e))
