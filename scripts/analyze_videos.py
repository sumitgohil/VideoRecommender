#!/usr/bin/env python3
"""
Analyze videos in a folder and store their tags/embeddings.

Usage: python scripts/analyze_videos.py <folder_path> [--recursive] [--store]
"""
import sys
import os
import argparse
import json
import hashlib
from pathlib import Path
from typing import Dict, List
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.tagging.visual_analyzer import VisualTagger
from src.tagging.audio_analyzer import AudioTagger
from src.tagging.text_analyzer import TextTagger
from src.tagging.fusion import TagFusion
from src.tagging.moderation import ContentModerator
from src.utils.vector_db import VectorDBClient
from src.utils.config import config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def sanitize_video_id(filename: str) -> int:
    """
    Create a safe numeric video ID from filename.
    Qdrant requires IDs to be unsigned integers or UUIDs.
    Uses hash to ensure consistency.
    """
    # Use MD5 hash and convert to unsigned integer
    hash_val = int(hashlib.md5(filename.encode('utf-8')).hexdigest(), 16)
    # Ensure it's positive and fits in 64-bit unsigned int range
    return hash_val & 0xFFFFFFFFFFFFFFFF


class VideoAnalyzer:
    """Video analysis pipeline."""

    def __init__(self):
        self.visual_tagger = VisualTagger()
        self.audio_tagger = AudioTagger()
        self.text_tagger = TextTagger()
        self.fusion = TagFusion()
        self.moderator = ContentModerator()
        self.vector_db = VectorDBClient()
        self.vector_db.ensure_collections()

    def analyze_video(self, video_path: str) -> Dict:
        """Analyze a single video and return all tags + embedding."""
        print(f"\n{'='*60}")
        print(f"Analyzing: {os.path.basename(video_path)}")
        print(f"{'='*60}")

        result = {
            "video_path": video_path,
            "video_name": os.path.basename(video_path),
            "tags": {},
            "embedding": None,
            "status": "success",
            "error": None,
            "moderation": {}
        }

        try:
            # 1. Visual Analysis
            print("  [1/5] Analyzing visuals...")
            frames = self.visual_tagger.sample_frames(video_path)
            visual_tags = self.visual_tagger.classify_frames(frames)
            print(f"       Found {len(visual_tags.get('genres', {}))} genres, "
                  f"{len(visual_tags.get('moods', {}))} moods")

            # 2. Audio Analysis
            print("  [2/5] Analyzing audio...")
            audio_tags = self.audio_tagger.analyze(video_path)
            print(f"       Audio type: {audio_tags.get('audio_type', 'unknown')}")

            # 3. Text Analysis
            print("  [3/5] Analyzing transcript...")
            text_tags = self.text_tagger.analyze(audio_tags.get('transcript', ''))
            print(f"       Language: {text_tags.get('language', 'unknown')}")

            # 4. Content Moderation
            print("  [4/5] Checking content safety...")
            moderation_result = self.moderator.moderate_video(
                video_path,
                frames=frames[:4] if frames else None,
                transcript=audio_tags.get('transcript', '')
            )
            result["moderation"] = moderation_result

            if not moderation_result["safe"]:
                print(f"       ⚠️  Content flags: {moderation_result['flags']}")

            # 5. Fuse Tags
            print("  [5/5] Fusing all tags...")
            final_tags = self.fusion.fuse_tags(visual_tags, audio_tags, text_tags)
            result["tags"] = final_tags

            # 6. Generate Embedding
            print("  [6/6] Generating embedding...")
            embedding = self.visual_tagger.get_embedding(video_path)
            result["embedding"] = embedding.tolist()

            # Display results
            self._display_results(final_tags)

        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)
            print(f"  ❌ Error: {e}")

        return result

    def _display_results(self, tags: Dict):
        """Pretty print the tagging results."""
        print("\n  📋 TAGS:")

        print("\n  🎬 Genres:")
        for genre, conf in sorted(
            tags.get("genres", {}).items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]:
            bar = "█" * int(conf * 20)
            print(f"     {genre:20s} {bar} {conf:.2f}")

        print("\n  🎭 Moods:")
        for mood, conf in sorted(
            tags.get("moods", {}).items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]:
            bar = "█" * int(conf * 20)
            print(f"     {mood:20s} {bar} {conf:.2f}")

        if "topics" in tags:
            print("\n  📝 Topics:")
            for topic in tags["topics"][:3]:
                print(f"     - {topic}")

    def store_in_qdrant(self, analysis_result: Dict, video_id: str = None):
        """Store the video embedding and metadata in Qdrant."""
        if analysis_result["status"] != "success":
            print(f"  ⚠️  Skipping storage due to analysis error")
            return

        if video_id is None:
            # Sanitize video ID for Qdrant compatibility (handles Unicode filenames)
            video_name = Path(analysis_result["video_path"]).stem
            video_id = sanitize_video_id(video_name)

        import numpy as np
        payload = {
            "video_name": analysis_result["video_name"],
            "video_path": analysis_result["video_path"],
            "genres": analysis_result["tags"].get("genres", {}),
            "moods": analysis_result["tags"].get("moods", {}),
            "topics": analysis_result["tags"].get("topics", []),
            "safe": analysis_result["moderation"].get("safe", True),
            "upload_date": analysis_result["moderation"].get("upload_date", "")
        }

        self.vector_db.upsert_video(
            video_id=video_id,
            embedding=np.array(analysis_result["embedding"]),
            payload=payload
        )
        print(f"  ✅ Stored in Qdrant with ID: {video_id}")

    def save_results(self, results: List[Dict], output_path: str):
        """Save analysis results to JSON file."""
        output = []
        for r in results:
            output.append({
                "video_name": r["video_name"],
                "video_path": r["video_path"],
                "status": r["status"],
                "error": r["error"],
                "safe": r.get("moderation", {}).get("safe", True),
                "genres": r.get("tags", {}).get("genres", {}),
                "moods": r.get("tags", {}).get("moods", {}),
                "topics": r.get("tags", {}).get("topics", []),
            })

        with open(output_path, 'w') as f:
            json.dump(output, f, indent=2)

        print(f"\n✅ Results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze videos in a folder and store tags/embeddings"
    )
    parser.add_argument("folder", help="Path to folder containing videos")
    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="Search recursively in subfolders"
    )
    parser.add_argument(
        "--extensions",
        default="mp4,mov,avi,mkv,webm",
        help="Comma-separated video extensions to process"
    )
    parser.add_argument(
        "--output", "-o",
        default="data/analysis_results.json",
        help="Output JSON file path"
    )
    parser.add_argument(
        "--store",
        action="store_true",
        help="Store results in Qdrant vector database"
    )
    parser.add_argument(
        "--skip-errors",
        action="store_true",
        help="Continue processing even if some videos fail"
    )

    args = parser.parse_args()

    # Find all videos
    folder_path = Path(args.folder)
    if not folder_path.exists():
        print(f"❌ Error: Folder not found: {args.folder}")
        sys.exit(1)

    extensions = args.extensions.split(",")
    if args.recursive:
        videos = [
            f for f in folder_path.rglob("*")
            if f.suffix.lstrip('.') in extensions
        ]
    else:
        videos = [
            f for f in folder_path.iterdir()
            if f.suffix.lstrip('.') in extensions
        ]

    if not videos:
        print(f"❌ No videos found with extensions: {args.extensions}")
        sys.exit(1)

    print(f"\n🎬 Found {len(videos)} video(s) to process\n")

    # Process videos
    analyzer = VideoAnalyzer()
    results = []

    for video_path in tqdm(videos, desc="Processing videos"):
        result = analyzer.analyze_video(str(video_path))
        results.append(result)

        if args.store:
            analyzer.store_in_qdrant(result)

        if result["status"] == "error" and not args.skip_errors:
            print(f"\n❌ Stopping due to error. Use --skip-errors to continue.")
            break

    # Save results
    analyzer.save_results(results, args.output)

    # Summary
    success_count = sum(1 for r in results if r["status"] == "success")
    print(f"\n{'='*60}")
    print(f"✅ Processing complete!")
    print(f"   Success: {success_count}/{len(results)}")
    print(f"   Errors:  {len(results) - success_count}/{len(results)}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
