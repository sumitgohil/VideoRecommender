#!/usr/bin/env python3
"""
Get and display recommendations for a specific user.

Usage: python scripts/test_recommendations.py <user_id>
"""
import sys
import os
import argparse
import json
from pathlib import Path
from typing import Dict, List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.recommendation.candidate_gen import CandidateGenerator
from src.recommendation.ranking import RecommendationRankingService
from src.utils.vector_db import VectorDBClient
from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RecommendationTester:
    """Test recommendation system."""

    def __init__(self):
        self.vector_db = VectorDBClient()
        self.vector_db.ensure_collections()
        self.candidate_gen = CandidateGenerator(vector_db=self.vector_db)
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

    def get_recommendations(
        self,
        user_id: str,
        num_recommendations: int = 5
    ) -> Dict:
        """Get recommendations for a user."""
        print(f"\n{'='*60}")
        print(f"🎯 Getting Recommendations for: {user_id}")
        print(f"{'='*60}\n")

        # Load user profile
        profile = self.load_user_profile(user_id)
        if not profile:
            return None

        # Display user context
        self._display_user_context(profile)

        # Get recommendations
        print(f"\n🔄 Fetching recommendations...")

        # 1. Candidate Generation
        print(f"   [1/3] Generating candidates (vector search)...")
        candidates = self.candidate_gen.get_candidates(
            user_id,
            limit=100
        )
        print(f"       Found {len(candidates)} candidates")

        if not candidates:
            print("\n   ⚠️  No candidates found. Ensure videos are in the database.")
            return None

        # 2. Ranking
        print(f"   [2/3] Ranking candidates...")
        ranked = self.ranking_service.rank_candidates(
            user_id,
            candidates,
            profile
        )
        print(f"       Ranked {len(ranked)} candidates")

        # 3. Final Selection
        print(f"   [3/3] Applying diversity filters...")
        final = self.ranking_service.get_final_recommendations(
            user_id,
            ranked,
            profile,
            num_recommendations
        )

        # Display results
        self._display_recommendations(final, profile)

        return {
            "user_id": user_id,
            "user_profile": profile,
            "recommendations": final,
            "candidates_considered": len(candidates)
        }

    def _display_user_context(self, profile: Dict):
        """Display user context for recommendations."""
        print(f"👤 User Context:")
        print(f"   Total videos watched: {profile.get('statistics', {}).get('total_videos_watched', 0)}")
        print(f"   Total watch time: {profile.get('statistics', {}).get('total_watch_time', 0) // 60} minutes")

        print(f"\n   Top Genre Interests:")
        genre_dist = profile.get('statistics', {}).get('genre_distribution', {})
        for genre, score in sorted(genre_dist.items(), key=lambda x: -x[1])[:3]:
            print(f"      • {genre}: {score:.0%}")

    def _display_recommendations(self, recommendations: List[Dict], profile: Dict):
        """Display the final recommendations."""
        print(f"\n{'='*60}")
        print(f"📺 YOUR RECOMMENDATIONS")
        print(f"{'='*60}\n")

        for i, rec in enumerate(recommendations, 1):
            score = rec.get("score", 0)
            name = rec.get("video_name", "Unknown")
            genres = rec.get("genres", {})
            moods = rec.get("moods", {})

            top_genre = max(genres.items(), key=lambda x: x[1])[0] if genres else "N/A"
            top_mood = max(moods.items(), key=lambda x: x[1])[0] if moods else "N/A"

            score_bar = "█" * int(score * 30)

            print(f"  {i}. {name}")
            print(f"     Score: [{score_bar}] {score:.2f}")
            print(f"     Genre: {top_genre} | Mood: {top_mood}")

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
                    "genres": r.get("genres", {}),
                    "moods": r.get("moods", {}),
                }
                for r in results["recommendations"]
            ],
            "user_genre_affinity": results["user_profile"].get("genre_affinity", {}),
            "candidates_considered": results["candidates_considered"]
        }

        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"✅ Results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Get recommendations for a test user"
    )
    parser.add_argument("user_id", help="User ID to get recommendations for")
    parser.add_argument(
        "--num", "-n",
        type=int,
        default=5,
        help="Number of recommendations (default: 5)"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output JSON file path"
    )

    args = parser.parse_args()

    tester = RecommendationTester()
    results = tester.get_recommendations(args.user_id, args.num)

    if results and args.output:
        tester.save_results(results, args.output)

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()
