"""Tests for collaborative filtering algorithms."""
import pytest
import numpy as np
from datetime import datetime, timezone

from src.recommendation.interaction_store import UserInteraction, InteractionStore
from src.recommendation.collaborative import ItemBasedCF, UserBasedCF
from src.recommendation.similarity_computer import SimilarityComputer
from src.recommendation.hybrid_fusion import HybridFusion
from src.utils.config import config


@pytest.fixture
def sample_interactions():
    """Create sample interaction data for testing."""
    return [
        UserInteraction(
            user_id="user1",
            video_id="video1",
            interaction_type="view",
            watch_duration=120.0,
            completion_rate=0.8,
            liked=True
        ),
        UserInteraction(
            user_id="user1",
            video_id="video2",
            interaction_type="view",
            watch_duration=60.0,
            completion_rate=0.4,
            liked=False
        ),
        UserInteraction(
            user_id="user1",
            video_id="video3",
            interaction_type="view",
            watch_duration=180.0,
            completion_rate=0.9,
            liked=True,
            shared=True
        ),
        UserInteraction(
            user_id="user2",
            video_id="video1",
            interaction_type="view",
            watch_duration=150.0,
            completion_rate=0.9,
            liked=True
        ),
        UserInteraction(
            user_id="user2",
            video_id="video4",
            interaction_type="view",
            watch_duration=90.0,
            completion_rate=0.5,
            liked=False
        ),
        UserInteraction(
            user_id="user3",
            video_id="video2",
            interaction_type="view",
            watch_duration=45.0,
            completion_rate=0.3,
            liked=False,
            skipped=True
        ),
        UserInteraction(
            user_id="user3",
            video_id="video3",
            interaction_type="view",
            watch_duration=200.0,
            completion_rate=1.0,
            liked=True,
            shared=True
        ),
    ]


class TestUserInteraction:
    """Tests for UserInteraction dataclass."""

    def test_rating_score_computation(self):
        """Test that rating score is computed correctly."""
        interaction = UserInteraction(
            user_id="user1",
            video_id="video1",
            interaction_type="view",
            watch_duration=120.0,
            completion_rate=0.8,
            liked=True
        )

        # Should have a rating score
        assert interaction.rating_score is not None
        assert 0 <= interaction.rating_score <= 1

    def test_high_rating_for_completion_and_like(self):
        """Test that completion + like results in high rating."""
        interaction = UserInteraction(
            user_id="user1",
            video_id="video1",
            interaction_type="view",
            watch_duration=200.0,
            completion_rate=1.0,
            liked=True,
            shared=True
        )

        assert interaction.rating_score > 0.7

    def test_low_rating_for_skip(self):
        """Test that skip results in low rating."""
        interaction = UserInteraction(
            user_id="user1",
            video_id="video1",
            interaction_type="view",
            watch_duration=10.0,
            completion_rate=0.1,
            skipped=True
        )

        assert interaction.rating_score < 0.3

    def test_to_payload(self):
        """Test conversion to payload format."""
        interaction = UserInteraction(
            user_id="user1",
            video_id="video1",
            interaction_type="view",
            watch_duration=120.0,
            completion_rate=0.8,
            liked=True
        )

        payload = interaction.to_payload()

        assert payload["user_id"] == "user1"
        assert payload["video_id"] == "video1"
        assert payload["watch_duration"] == 120.0
        assert payload["completion_rate"] == 0.8
        assert payload["liked"] is True
        assert payload["rating_score"] is not None

    def test_from_payload(self):
        """Test creation from payload format."""
        payload = {
            "user_id": "user1",
            "video_id": "video1",
            "interaction_type": "view",
            "watch_duration": 120.0,
            "completion_rate": 0.8,
            "liked": True,
            "shared": False,
            "clicked": True,
            "skipped": False,
            "rating_score": 0.8
        }

        interaction = UserInteraction.from_payload(payload)

        assert interaction.user_id == "user1"
        assert interaction.video_id == "video1"
        assert interaction.watch_duration == 120.0
        assert interaction.rating_score == 0.8


class TestSimilarityComputer:
    """Tests for SimilarityComputer."""

    def test_build_co_occurrence_matrix(self, sample_interactions):
        """Test co-occurrence matrix building."""
        computer = SimilarityComputer()
        co_occurrences = computer.build_co_occurrence_matrix(sample_interactions)

        # user1 watched video1, video2, video3
        # Should have co-occurrences between these pairs
        assert ("video1", "video2") in co_occurrences
        assert ("video1", "video3") in co_occurrences
        assert ("video2", "video3") in co_occurrences

        # user2 watched video1, video4
        assert ("video1", "video4") in co_occurrences

        # user3 watched video2, video3
        # video2-video3 should have count of 2 (user1 and user3)
        assert co_occurrences[("video2", "video3")] == 2

    def test_jaccard_similarity(self):
        """Test Jaccard similarity computation."""
        computer = SimilarityComputer()

        viewers1 = {"user1", "user2", "user3"}
        viewers2 = {"user1", "user2", "user4"}
        co_count = 2  # user1 and user2

        similarity = computer.compute_jaccard_similarity(
            viewers1, viewers2, co_count
        )

        # J(A,B) = |A ∩ B| / |A ∪ B|
        # = 2 / 4 = 0.5
        assert similarity == 0.5


class TestItemBasedCF:
    """Tests for ItemBasedCF recommender."""

    def test_get_candidates_with_no_interactions(self):
        """Test candidate generation with no interactions."""
        cf = ItemBasedCF()
        candidates = cf.get_candidates("user1")

        assert candidates == []

    def test_explain_recommendation(self):
        """Test explanation generation."""
        # This would require a mock interaction store
        # For now just test that the method exists and returns a list
        cf = ItemBasedCF()
        explanations = cf.explain_recommendation("user1", "video1")

        assert isinstance(explanations, list)


class TestUserBasedCF:
    """Tests for UserBasedCF recommender."""

    def test_uses_precomputed_similar_users(self):
        """User-based CF should use precomputed similar users when available."""

        class StubStore:
            def get_user_interactions(self, user_id, limit=1000, min_rating=None):
                if user_id == "user1":
                    return [
                        UserInteraction(user_id="user1", video_id="video1", interaction_type="view", completion_rate=0.9, liked=True),
                    ]
                if user_id == "user2":
                    return [
                        UserInteraction(user_id="user2", video_id="video2", interaction_type="view", completion_rate=0.95, liked=True),
                    ]
                return []

            def get_all_user_ids(self, limit=10000):
                return ["user1", "user2"]

        class StubSimilarityComputer:
            def __init__(self):
                self.called = False

            def get_similar_users(self, user_id, limit=50):
                self.called = True
                return [
                    {"user_id": "user2", "similarity": 0.9, "common_items": 1}
                ]

        sim = StubSimilarityComputer()
        cf = UserBasedCF(interaction_store=StubStore(), similarity_computer=sim)
        candidates = cf.get_candidates("user1", limit=10, exclude_seen=True)

        assert sim.called is True
        assert any(c["id"] == "video2" for c in candidates)


class TestHybridFusion:
    """Tests for HybridFusion."""

    def test_compute_cf_weight_cold_user(self):
        """Test CF weight computation for cold-start users."""
        fusion = HybridFusion()
        weight = fusion.compute_cf_weight(
            user_interaction_count=2,  # Below threshold
            item_interaction_counts={}
        )

        # Cold users should have 0 CF weight
        assert weight == 0.0

    def test_compute_cf_weight_established_user(self):
        """Test CF weight computation for established users."""
        fusion = HybridFusion()
        weight = fusion.compute_cf_weight(
            user_interaction_count=25,  # Above threshold
            item_interaction_counts={"video1": 50}
        )

        # Established users should have positive CF weight
        assert weight > 0

    def test_fuse_candidates_no_cf(self):
        """Test fusion with no CF candidates."""
        fusion = HybridFusion()

        content_candidates = [
            {"id": "video1", "score": 0.8},
            {"id": "video2", "score": 0.6}
        ]

        fused = fusion.fuse_candidates(
            user_id="user1",
            content_candidates=content_candidates,
            cf_candidates=[],
            user_profile={}
        )

        assert len(fused) == 2
        # Cold user, so should use content only
        assert all(c["cf_weight"] == 0 for c in fused)

    def test_fuse_candidates_both_sources(self):
        """Test fusion with both content and CF candidates."""
        fusion = HybridFusion()

        content_candidates = [
            {"id": "video1", "score": 0.8, "genres": {"comedy": 0.9}},
            {"id": "video2", "score": 0.6, "genres": {"action": 0.8}}
        ]

        cf_candidates = [
            {"id": "video3", "score": 0.9, "cf_source": "item_based"},
            {"id": "video1", "score": 0.7, "cf_source": "item_based"}  # Overlap
        ]

        fused = fusion.fuse_candidates(
            user_id="user1",
            content_candidates=content_candidates,
            cf_candidates=cf_candidates,
            user_profile={}
        )

        # Should have 3 unique videos
        assert len(fused) == 3

        # video1 should be hybrid (from both sources)
        video1 = next(c for c in fused if c["id"] == "video1")
        assert video1["fusion_source"] == "hybrid"


class TestColdStartScenarios:
    """Tests for cold-start handling."""

    def test_new_user_threshold(self):
        """Test that new user threshold is correctly configured."""
        assert config.cold_start_threshold > 0
        assert config.cold_start_threshold <= 10

    def test_cf_weight_bounds(self):
        """Test that CF weight bounds are sensible."""
        assert 0 <= config.cf_weight_base <= 0.5
        assert 0.5 <= config.cf_weight_max <= 1.0
        assert config.cf_weight_max > config.cf_weight_base

    def test_new_item_threshold(self):
        """Test that new item threshold is configured."""
        assert config.new_item_threshold > 0
        assert config.new_item_threshold <= 50


@pytest.mark.integration
class TestCollaborativeFilteringIntegration:
    """Integration tests for collaborative filtering."""

    def test_end_to_end_cf_workflow(self, sample_interactions):
        """Test complete CF workflow from interactions to recommendations."""
        # This would require a real interaction store
        # For now, test the structure

        computer = SimilarityComputer()
        co_occurrences = computer.build_co_occurrence_matrix(sample_interactions)

        assert len(co_occurrences) > 0

        # Verify some expected co-occurrences
        assert ("video1", "video2") in co_occurrences
        assert ("video1", "video3") in co_occurrences


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
