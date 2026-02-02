#!/usr/bin/env python3
"""
Create a test user with fake viewing history and preferences.

Usage: python scripts/generate_fake_user.py <user_id> [--preset <type>]
"""
import sys
import os
import argparse
import random
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.vector_db import VectorDBClient
from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


# Preset user profiles
USER_PRESETS = {
    "music_lover": {
        "description": "Loves music videos and upbeat content",
        "genre_affinity": {"music": 0.90, "entertainment": 0.60, "dance": 0.70},
        "mood_affinity": {"happy": 0.85, "exciting": 0.80, "energetic": 0.75},
        "watch_patterns": {
            "avg_duration": 180,
            "completion_rate": 0.75,
            "like_rate": 0.20,
            "share_rate": 0.10
        }
    },
    "news_junkie": {
        "description": "Prefers news and serious content",
        "genre_affinity": {"news": 0.85, "politics": 0.70, "documentary": 0.60},
        "mood_affinity": {"serious": 0.80, "informative": 0.75, "emotional": 0.40},
        "watch_patterns": {
            "avg_duration": 300,
            "completion_rate": 0.85,
            "like_rate": 0.08,
            "share_rate": 0.15
        }
    },
    "comedy_fan": {
        "description": "Loves funny and entertaining content",
        "genre_affinity": {"comedy": 0.85, "entertainment": 0.80, "sketch": 0.70},
        "mood_affinity": {"funny": 0.90, "happy": 0.75, "exciting": 0.50},
        "watch_patterns": {
            "avg_duration": 120,
            "completion_rate": 0.70,
            "like_rate": 0.30,
            "share_rate": 0.20
        }
    },
    "fitness_enthusiast": {
        "description": "Interested in fitness and sports",
        "genre_affinity": {"fitness": 0.85, "sports": 0.75, "health": 0.70},
        "mood_affinity": {"inspirational": 0.80, "energetic": 0.85, "motivating": 0.75},
        "watch_patterns": {
            "avg_duration": 600,
            "completion_rate": 0.60,
            "like_rate": 0.15,
            "share_rate": 0.05
        }
    },
    "cooking_fan": {
        "description": "Loves cooking and food content",
        "genre_affinity": {"cooking": 0.85, "food": 0.80, "lifestyle": 0.60},
        "mood_affinity": {"calm": 0.70, "inspirational": 0.65, "happy": 0.60},
        "watch_patterns": {
            "avg_duration": 480,
            "completion_rate": 0.80,
            "like_rate": 0.25,
            "share_rate": 0.12
        }
    },
    "tech_geek": {
        "description": "Interested in tech and science",
        "genre_affinity": {"tech": 0.85, "science": 0.75, "education": 0.70},
        "mood_affinity": {"informative": 0.85, "serious": 0.60, "inspirational": 0.55},
        "watch_patterns": {
            "avg_duration": 420,
            "completion_rate": 0.85,
            "like_rate": 0.12,
            "share_rate": 0.08
        }
    }
}


class FakeUserGenerator:
    """Generate fake user profiles for testing."""

    def __init__(self):
        self.vector_db = VectorDBClient()
        self.vector_db.ensure_collections()
        self.available_videos = self._get_available_videos()

    def _get_available_videos(self) -> List:
        """Get all videos from Qdrant."""
        videos = []
        offset = None
        batch_size = 100

        while True:
            results, offset = self.vector_db.scroll_videos(
                limit=batch_size,
                offset=offset
            )
            videos.extend(results)

            if offset is None or len(results) < batch_size:
                break

        return videos

    def generate_user(
        self,
        user_id: str,
        preset: str = None,
        num_history: int = 50,
        days_back: int = 30
    ) -> Dict:
        """Generate a fake user profile with viewing history."""
        # Use preset or random
        if preset and preset in USER_PRESETS:
            profile = USER_PRESETS[preset].copy()
            preset_name = preset
        else:
            preset_name = random.choice(list(USER_PRESETS.keys()))
            profile = USER_PRESETS[preset_name].copy()

        print(f"\n{'='*60}")
        print(f"👤 Generating Fake User: {user_id}")
        print(f"{'='*60}")
        print(f"📋 Preset: {preset_name}")
        print(f"📝 Description: {profile['description']}")

        # Generate user profile
        user_profile = {
            "user_id": user_id,
            "created_at": datetime.now().isoformat(),
            "genre_affinity": profile["genre_affinity"],
            "mood_affinity": profile["mood_affinity"],
            "watch_patterns": profile["watch_patterns"],
            "viewing_history": [],
            "statistics": {
                "total_videos_watched": num_history,
                "total_watch_time": 0,
                "total_likes": 0,
                "total_shares": 0,
                "avg_completion_rate": 0
            }
        }

        # Generate viewing history
        history = self._generate_viewing_history(
            user_profile,
            num_history,
            days_back
        )
        user_profile["viewing_history"] = history

        # Calculate statistics
        self._calculate_statistics(user_profile)

        # Display profile
        self._display_user_profile(user_profile)

        return user_profile

    def _generate_viewing_history(
        self,
        profile: Dict,
        num_videos: int,
        days_back: int
    ) -> List[Dict]:
        """Generate fake viewing history."""
        history = []
        now = datetime.now()

        preferred_genres = set(
            k for k, v in profile["genre_affinity"].items() if v > 0.5
        )

        # Select videos matching preferences
        matching_videos = []
        for video in self.available_videos:
            video_genres = set(video.payload.get("genres", {}).keys())
            if preferred_genres & video_genres:
                matching_videos.append(video)

        # Shuffle and select
        if not matching_videos:
            matching_videos = self.available_videos

        selected = random.sample(
            matching_videos,
            min(num_videos, len(matching_videos))
        )

        # Generate watch events
        for video in selected:
            days_ago = random.uniform(0, days_back)
            watch_time = now - timedelta(days=days_ago)

            liked = random.random() < profile["watch_patterns"]["like_rate"]
            shared = random.random() < profile["watch_patterns"]["share_rate"]

            completion = random.gauss(
                profile["watch_patterns"]["completion_rate"],
                0.15
            )
            completion = max(0.1, min(1.0, completion))

            watch_event = {
                "video_id": video.id,
                "video_name": video.payload.get("video_name", "Unknown"),
                "watched_at": watch_time.isoformat(),
                "watch_duration_seconds": int(
                    profile["watch_patterns"]["avg_duration"] * completion
                ),
                "completion_rate": round(completion, 2),
                "liked": liked,
                "shared": shared,
                "video_genres": video.payload.get("genres", {}),
                "video_moods": video.payload.get("moods", {})
            }
            history.append(watch_event)

        history.sort(key=lambda x: x["watched_at"], reverse=True)
        return history

    def _calculate_statistics(self, profile: Dict):
        """Calculate aggregate statistics."""
        history = profile["viewing_history"]
        stats = profile["statistics"]

        stats["total_watch_time"] = sum(
            h["watch_duration_seconds"] for h in history
        )
        stats["total_likes"] = sum(1 for h in history if h["liked"])
        stats["total_shares"] = sum(1 for h in history if h["shared"])
        stats["avg_completion_rate"] = round(
            sum(h["completion_rate"] for h in history) / len(history),
            2
        ) if history else 0

        # Genre distribution
        genre_counts = {}
        for h in history:
            for genre, score in h["video_genres"].items():
                genre_counts[genre] = genre_counts.get(genre, 0) + score

        total = sum(genre_counts.values()) or 1
        stats["genre_distribution"] = {
            k: round(v / total, 2) for k, v in genre_counts.items()
        }

    def _display_user_profile(self, profile: Dict):
        """Display the user profile."""
        print(f"\n📊 User Profile:")
        print(f"   User ID: {profile['user_id']}")

        print(f"\n   🎬 Genre Affinity:")
        for genre, score in sorted(
            profile["genre_affinity"].items(),
            key=lambda x: x[1],
            reverse=True
        ):
            bar = "█" * int(score * 20)
            print(f"      {genre:15s} {bar} {score:.2f}")

        print(f"\n   🎭 Mood Affinity:")
        for mood, score in sorted(
            profile["mood_affinity"].items(),
            key=lambda x: x[1],
            reverse=True
        ):
            bar = "█" * int(score * 20)
            print(f"      {mood:15s} {bar} {score:.2f}")

        print(f"\n   📈 Statistics:")
        stats = profile["statistics"]
        print(f"      Total Videos:     {stats['total_videos_watched']}")
        print(f"      Total Watch Time: {stats['total_watch_time'] // 60} min")
        print(f"      Total Likes:      {stats['total_likes']}")
        print(f"      Total Shares:     {stats['total_shares']}")
        print(f"      Avg Completion:   {stats['avg_completion_rate']:.0%}")

    def save_user(self, profile: Dict, output_path: str = None):
        """Save user profile to file."""
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, 'w') as f:
                json.dump(profile, f, indent=2)
            print(f"\n✅ User profile saved to: {output_path}")
        else:
            default_output = f"data/users/{profile['user_id']}.json"
            os.makedirs(os.path.dirname(default_output), exist_ok=True)
            with open(default_output, 'w') as f:
                json.dump(profile, f, indent=2)
            print(f"\n✅ User profile saved to: {default_output}")

    def store_in_qdrant(self, profile: Dict):
        """Store user embedding in Qdrant."""
        # Create embedding from profile
        embedding = self._create_user_embedding(profile)

        payload = {
            "user_id": profile["user_id"],
            "genre_affinity": profile["genre_affinity"],
            "mood_affinity": profile["mood_affinity"],
            "created_at": profile["created_at"]
        }

        self.vector_db.upsert_user(
            user_id=profile["user_id"],
            embedding=embedding,
            payload=payload
        )
        print(f"✅ User embedding stored in Qdrant")

    def _create_user_embedding(self, profile: Dict) -> np.ndarray:
        """Create user embedding from profile."""
        embedding = np.zeros(config.embedding_dim)

        for genre, score in profile["genre_affinity"].items():
            idx = hash(genre) % config.embedding_dim
            embedding[idx] += score * 0.5

        for mood, score in profile["mood_affinity"].items():
            idx = hash(mood) % config.embedding_dim
            embedding[idx] += score * 0.3

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding


def main():
    parser = argparse.ArgumentParser(
        description="Generate a fake user with viewing history for testing"
    )
    parser.add_argument("user_id", help="ID for the test user")
    parser.add_argument(
        "--preset", "-p",
        choices=list(USER_PRESETS.keys()),
        help="Use a preset user profile"
    )
    parser.add_argument(
        "--history", "-n",
        type=int,
        default=50,
        help="Number of videos in viewing history (default: 50)"
    )
    parser.add_argument(
        "--days", "-d",
        type=int,
        default=30,
        help="Number of days back for history (default: 30)"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output JSON file path"
    )
    parser.add_argument(
        "--store",
        action="store_true",
        help="Store in Qdrant"
    )

    args = parser.parse_args()

    generator = FakeUserGenerator()

    if not generator.available_videos:
        print("❌ No videos found in Qdrant!")
        print("   Run analyze_videos.py first to populate the database.")
        sys.exit(1)

    profile = generator.generate_user(
        args.user_id,
        args.preset,
        args.history,
        args.days
    )

    generator.save_user(profile, args.output)

    if args.store:
        generator.store_in_qdrant(profile)

    print(f"\n{'='*60}")
    print(f"✅ User generation complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
