#!/usr/bin/env python3
"""
Comprehensive testing script for VideoRecommender with Collaborative Filtering.

Usage: python scripts/test_recommendations.py <user_id> [options]
"""
import sys
import os
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.recommendation.candidate_gen import CandidateGenerator
from src.recommendation.ranking import RecommendationRankingService
from src.recommendation.interaction_store import (
    InteractionStore,
    create_interaction_store,
    UserInteraction
)
from src.recommendation.collaborative import ItemBasedCF, UserBasedCF, create_item_based_cf, create_user_based_cf
from src.recommendation.hybrid_fusion import HybridFusion, create_hybrid_fusion
from src.recommendation.similarity_computer import SimilarityComputer, create_similarity_computer
from src.utils.vector_db import VectorDBClient
from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ComprehensiveRecommendationTester:
    """Comprehensive test suite for recommendation system."""

    def __init__(self):
        self.vector_db = VectorDBClient()
        self.vector_db.ensure_collections()

        # Initialize interaction store
        self.interaction_store = create_interaction_store(vector_db=self.vector_db)
        self.interaction_store.ensure_collections()

        # Initialize similarity computer
        self.similarity_computer = create_similarity_computer(
            interaction_store=self.interaction_store
        )

        # Initialize CF components
        self.item_cf = create_item_based_cf(
            interaction_store=self.interaction_store,
            similarity_computer=self.similarity_computer,
            vector_db=self.vector_db
        )
        self.user_cf = create_user_based_cf(
            interaction_store=self.interaction_store,
            similarity_computer=self.similarity_computer
        )
        self.hybrid_fusion = create_hybrid_fusion(
            interaction_store=self.interaction_store,
            item_cf=self.item_cf,
            user_cf=self.user_cf
        )

        # Initialize recommendation services with CF
        self.candidate_gen = CandidateGenerator(
            vector_db=self.vector_db,
            item_cf=self.item_cf,
            user_cf=self.user_cf,
            interaction_store=self.interaction_store
        )
        self.ranking_service = RecommendationRankingService()

    def load_user_profile(self, user_id: str) -> Dict:
        """Load user profile from file or database."""
        # Try loading from file first
        user_file = Path(f"data/users/{user_id}.json")
        if user_file.exists():
            with open(user_file) as f:
                return json.load(f)

        # Try fetching from vector DB
        user = self.vector_db.get_user(user_id)
        if user and user.payload:
            return user.payload

        print(f"⚠️  User profile not found for {user_id}")
        print(f"   Ensure you've run generate_fake_user.py for this user")
        return None

    def get_user_interaction_stats(self, user_id: str) -> Dict:
        """Get user's interaction statistics."""
        interaction_count = self.interaction_store.get_interaction_count(user_id=user_id)
        interactions = self.interaction_store.get_user_interactions(user_id, limit=1000)

        top_items = self.interaction_store.get_top_rated_items(user_id, limit=5)

        return {
            "total_interactions": interaction_count,
            "interactions_analyzed": len(interactions),
            "top_rated_items": top_items,
            "is_cold_start": interaction_count < config.cold_start_threshold
        }

    def get_hybrid_recommendations(
        self,
        user_id: str,
        num_recommendations: int = 5,
        use_cf: bool = True,
        use_content: bool = True
    ) -> Dict:
        """Get hybrid recommendations for a user."""
        print(f"\n{'='*70}")
        print(f"🎯 Getting HYBRID Recommendations for: {user_id}")
        print(f"{'='*70}\n")

        # Load user profile
        profile = self.load_user_profile(user_id)
        if not profile:
            profile = {
                "user_id": user_id,
                "genre_affinity": {},
                "mood_affinity": {}
            }

        # Get user interaction stats
        stats = self.get_user_interaction_stats(user_id)
        self._display_user_context(profile, stats)

        # Get recommendations
        print(f"\n🔄 Fetching recommendations...")

        # 1. Candidate Generation (Hybrid)
        print(f"   [1/4] Generating candidates (hybrid content + CF)...")
        candidates = self.candidate_gen.get_hybrid_candidates(
            user_id,
            limit=100,
            use_cf=use_cf,
            use_content=use_content
        )
        print(f"       Found {len(candidates)} candidates")

        # Breakdown by source
        content_count = sum(1 for c in candidates if c.get("source") == "content")
        cf_count = sum(1 for c in candidates if c.get("source") == "collaborative")
        hybrid_count = sum(1 for c in candidates if c.get("source") == "hybrid")

        print(f"       Breakdown: Content={content_count}, CF={cf_count}, Hybrid={hybrid_count}")

        if not candidates:
            print("\n   ⚠️  No candidates found. Ensure videos are in the database.")
            return None

        # 2. Ranking
        print(f"   [2/4] Ranking candidates...")
        ranked = self.ranking_service.rank_candidates(
            user_id,
            candidates,
            profile
        )
        print(f"       Ranked {len(ranked)} candidates")

        # 3. Fusion and Final Selection
        print(f"   [3/4] Applying hybrid fusion and diversity filters...")

        # Separate content and CF candidates for fusion
        content_candidates = [c for c in ranked if c.get("source") in ["content", "hybrid"]]
        cf_candidates = [c for c in ranked if c.get("source") in ["collaborative", "hybrid"]]

        fused = self.hybrid_fusion.fuse_candidates(
            user_id,
            content_candidates,
            cf_candidates,
            profile
        )

        print(f"       Fused {len(fused)} candidates")

        # 4. Apply diversity
        final = self.ranking_service.get_final_recommendations(
            user_id,
            fused,
            profile,
            num_recommendations
        )

        # Display results
        self._display_recommendations(final, profile)

        return {
            "user_id": user_id,
            "user_profile": profile,
            "recommendations": final,
            "candidates_considered": len(candidates),
            "interaction_stats": stats
        }

    def get_collaborative_recommendations(
        self,
        user_id: str,
        num_recommendations: int = 10
    ) -> Dict:
        """Get collaborative filtering recommendations only."""
        print(f"\n{'='*70}")
        print(f"🎯 Getting COLLABORATIVE FILTERING Recommendations for: {user_id}")
        print(f"{'='*70}\n")

        profile = self.load_user_profile(user_id)
        stats = self.get_user_interaction_stats(user_id)
        self._display_user_context(profile, stats)

        print(f"\n🔄 Generating collaborative recommendations...")

        candidates = self.item_cf.get_candidates(
            user_id,
            limit=num_recommendations * 2,
            exclude_seen=True
        )

        print(f"       Found {len(candidates)} CF candidates")

        if not candidates:
            print("\n   ⚠️  No CF candidates found. User may be in cold-start.")
            return None

        # Rank and apply diversity
        ranked = self.ranking_service.rank_candidates(user_id, candidates, profile)
        final = self.ranking_service.get_final_recommendations(
            user_id, ranked, profile, num_recommendations
        )

        self._display_recommendations(final, profile, show_cf_source=True)

        return {
            "user_id": user_id,
            "recommendations": final,
            "candidates_considered": len(candidates),
            "interaction_stats": stats
        }

    def test_interaction_tracking(self, user_id: str) -> bool:
        """Test interaction tracking by adding sample interactions."""
        print(f"\n{'='*70}")
        print(f"📊 Testing Interaction Tracking for: {user_id}")
        print(f"{'='*70}\n")

        # Create sample interactions
        sample_interactions = [
            UserInteraction(
                user_id=user_id,
                video_id=f"test_video_{i}",
                interaction_type="view",
                watch_duration=120.0,
                completion_rate=0.8,
                liked=(i % 2 == 0)  # Alternate liked/not liked
            )
            for i in range(1, 6)
        ]

        print(f"   Storing {len(sample_interactions)} sample interactions...")
        stored = self.interaction_store.store_interactions_batch(sample_interactions)
        print(f"   ✅ Stored {stored} interactions")

        # Verify retrieval
        retrieved = self.interaction_store.get_user_interactions(user_id, limit=10)
        print(f"   ✅ Retrieved {len(retrieved)} interactions for user {user_id}")

        return stored > 0

    def test_similarity_computation(self, video_id: str) -> bool:
        """Test similarity computation for a video."""
        print(f"\n{'='*70}")
        print(f"🔗 Testing Similarity Computation for: {video_id}")
        print(f"{'='*70}\n")

        similar_items = self.similarity_computer.get_similar_items(video_id, limit=10)

        print(f"   Found {len(similar_items)} similar items:")
        for i, item in enumerate(similar_items[:5], 1):
            print(f"      {i}. {item.get('video_id')} - similarity: {item.get('similarity', 0):.3f}")

        return len(similar_items) > 0

    def _display_user_context(self, profile: Dict, stats: Dict):
        """Display user context for recommendations."""
        print(f"👤 User Context:")
        print(f"   Interaction Count: {stats.get('total_interactions', 0)}")
        print(f"   Cold Start: {'Yes ⚠️' if stats.get('is_cold_start') else 'No ✅'}")

        total_watched = profile.get('statistics', {}).get('total_videos_watched', 0)
        total_time = profile.get('statistics', {}).get('total_watch_time', 0) // 60
        print(f"   Total videos watched: {total_watched}")
        print(f"   Total watch time: {total_time} minutes")

        print(f"\n   Top Genre Interests:")
        genre_dist = profile.get('statistics', {}).get('genre_distribution', {})
        for genre, score in sorted(genre_dist.items(), key=lambda x: -x[1])[:3]:
            print(f"      • {genre}: {score:.0%}")

        if stats.get('top_rated_items'):
            print(f"\n   Top Rated Items:")
            for video_id, rating in stats['top_rated_items'][:3]:
                print(f"      • {video_id}: {rating:.2f}")

    def _display_recommendations(self, recommendations: List[Dict], profile: Dict, show_cf_source: bool = False):
        """Display the final recommendations."""
        print(f"\n{'='*70}")
        print(f"📺 YOUR RECOMMENDATIONS")
        print(f"{'='*70}\n")

        for i, rec in enumerate(recommendations, 1):
            score = rec.get("score", 0)
            name = rec.get("video_name") or rec.get("id", "Unknown")
            genres = rec.get("genres", {})
            moods = rec.get("moods", {})
            cf_source = rec.get("cf_source", "")
            fusion_source = rec.get("fusion_source", "")

            top_genre = max(genres.items(), key=lambda x: x[1])[0] if genres else "N/A"
            top_mood = max(moods.items(), key=lambda x: x[1])[0] if moods else "N/A"

            score_bar = "█" * int(score * 30)

            # Source indicator
            source_icon = "🔄" if cf_source or fusion_source == "cf" else "🎯"
            if fusion_source == "hybrid":
                source_icon = "🔀"

            print(f"  {i}. {name}")
            print(f"     {source_icon} Score: [{score_bar}] {score:.2f}")
            print(f"     Genre: {top_genre} | Mood: {top_mood}")

            if show_cf_source and cf_source:
                print(f"     CF Method: {cf_source}")

            reason = rec.get("explanation", "we think you might like this")
            print(f"     Why: {reason}")
            print()

    def save_results(self, results: Dict, output_path: str):
        """Save recommendation results."""
        output = {
            "user_id": results["user_id"],
            "recommendations": [
                {
                    "video_id": r.get("id"),
                    "video_name": r.get("video_name"),
                    "score": r.get("score"),
                    "cf_source": r.get("cf_source"),
                    "fusion_source": r.get("fusion_source"),
                    "explanation": r.get("explanation"),
                }
                for r in results["recommendations"]
            ],
            "interaction_stats": results.get("interaction_stats", {}),
            "candidates_considered": results["candidates_considered"]
        }

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"✅ Results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive recommendation system tester",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Get hybrid recommendations (default)
  python scripts/test_recommendations.py test_user

  # Get collaborative filtering recommendations only
  python scripts/test_recommendations.py test_user --mode cf

  # Test interaction tracking
  python scripts/test_recommendations.py test_user --test-interactions

  # Test similarity computation
  python scripts/test_recommendations.py test_video_123 --test-similarity

  # Get recommendations without collaborative filtering
  python scripts/test_recommendations.py test_user --mode content-only
        """
    )
    parser.add_argument("user_id", help="User ID to get recommendations for")
    parser.add_argument(
        "--num", "-n",
        type=int,
        default=5,
        help="Number of recommendations (default: 5)"
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["hybrid", "cf", "content-only"],
        default="hybrid",
        help="Recommendation mode (default: hybrid)"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output JSON file path"
    )
    parser.add_argument(
        "--test-interactions",
        action="store_true",
        help="Test interaction tracking with sample data"
    )
    parser.add_argument(
        "--test-similarity",
        action="store_true",
        help="Test similarity computation for a video"
    )

    args = parser.parse_args()

    tester = ComprehensiveRecommendationTester()

    # Run tests based on arguments
    if args.test_interactions:
        tester.test_interaction_tracking(args.user_id)

    if args.test_similarity:
        tester.test_similarity_computation(args.user_id)

    # Get recommendations based on mode
    results = None
    if args.mode == "hybrid":
        results = tester.get_hybrid_recommendations(args.user_id, args.num)
    elif args.mode == "cf":
        results = tester.get_collaborative_recommendations(args.user_id, args.num)
    elif args.mode == "content-only":
        results = tester.get_hybrid_recommendations(
            args.user_id, args.num, use_cf=False, use_content=True
        )

    if results and args.output:
        tester.save_results(results, args.output)

    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    main()
