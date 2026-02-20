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
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any
from time import perf_counter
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
from src.utils.hashing import stable_index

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

    def __init__(
        self,
        max_frames: int = 8,
        yolo_frames: int = 2,
        store_enabled: bool = False,
        skip_moderation: bool = False,
        skip_embedding: bool = False,
        use_llm_keywords: bool = True
    ):
        self.max_frames = max(1, int(max_frames))
        self.yolo_frames = max(1, int(yolo_frames))
        self.store_enabled = store_enabled
        self.skip_moderation = skip_moderation
        self.skip_embedding = skip_embedding
        self.use_llm_keywords = use_llm_keywords
        self.visual_tagger = VisualTagger()
        self.audio_tagger = AudioTagger()
        self.text_tagger = TextTagger()
        self.fusion = TagFusion()
        self.moderator = None if skip_moderation else ContentModerator()
        self.vector_db = None
        if store_enabled:
            self.vector_db = VectorDBClient()
            self.vector_db.ensure_collections()

    def analyze_video(self, video_path: str) -> Dict[str, Any]:
        """Analyze a single video and return all tags + embedding."""
        print(f"\n{'='*60}")
        print(f"Analyzing: {os.path.basename(video_path)}")
        print(f"{'='*60}")
        started = perf_counter()

        result = {
            "video_path": video_path,
            "video_name": os.path.basename(video_path),
            "tags": {},
            "embedding": None,
            "status": "success",
            "error": None,
            "moderation": {},
            "timings": {}
        }

        try:
            # 1. Visual Analysis
            t0 = perf_counter()
            print("  [1/6] Analyzing visuals...")
            frames = self.visual_tagger.sample_frames(video_path, num_frames=self.max_frames)
            visual_tags = self.visual_tagger.classify_frames(frames)
            objects = []
            if config.enable_object_detection:
                objects = self.visual_tagger.extract_objects(frames[:self.yolo_frames])
            result["timings"]["visual_s"] = round(perf_counter() - t0, 3)
            print(f"       Found {len(visual_tags.get('genres', {}))} genres, "
                  f"{len(visual_tags.get('moods', {}))} moods, {len(objects)} objects")

            # 2. Audio Analysis
            t0 = perf_counter()
            print("  [2/6] Analyzing audio...")
            audio_tags = self.audio_tagger.analyze(video_path)
            result["timings"]["audio_s"] = round(perf_counter() - t0, 3)
            audio_timings = audio_tags.get("timings", {}) or {}
            for key, value in audio_timings.items():
                result["timings"][f"audio_{key}"] = value
            print(f"       Audio type: {audio_tags.get('audio_type', 'unknown')}")
            if audio_timings:
                print(
                    "       Audio breakdown:"
                    f" extract={audio_timings.get('extract_s', 0.0)}s"
                    f" transcribe={audio_timings.get('transcribe_s', 0.0)}s"
                    f" features={audio_timings.get('features_s', 0.0)}s"
                )

            # 3. Text Analysis
            t0 = perf_counter()
            print("  [3/6] Analyzing transcript...")
            transcript = (audio_tags.get("transcript") or "").strip()
            text_tags = self.text_tagger.analyze(transcript) if transcript else {
                "genres": {},
                "moods": {},
                "topics": [],
                "language": "unknown",
                "sentiment": "neutral",
                "analyzer": "empty_transcript",
            }
            keywords: List[str] = []
            if transcript:
                topic_keywords = [
                    str(topic).strip()
                    for topic in text_tags.get("topics", [])
                    if str(topic).strip()
                ]
                local_keywords = self.text_tagger.extract_keywords(transcript, max_keywords=10)
                needs_extra_llm = self.use_llm_keywords and text_tags.get("analyzer") != "groq"
                llm_keywords = self.audio_tagger.extract_keywords(
                    transcript,
                    max_keywords=10,
                    use_llm=True
                ) if needs_extra_llm else []

                seen = set()
                for kw in topic_keywords + llm_keywords + local_keywords:
                    normalized = str(kw).strip().lower()
                    if not normalized or normalized in seen:
                        continue
                    seen.add(normalized)
                    keywords.append(normalized)
                    if len(keywords) >= 10:
                        break
            result["timings"]["text_s"] = round(perf_counter() - t0, 3)
            print(f"       Language: {text_tags.get('language', 'unknown')}")

            # 4. Content Moderation
            t0 = perf_counter()
            if self.skip_moderation:
                print("  [4/6] Skipping content safety (fast mode)...")
                moderation_result = {"safe": True, "flags": [], "reason": "skipped"}
            else:
                print("  [4/6] Checking content safety...")
                moderation_result = self.moderator.moderate_video(
                    video_path,
                    frames=frames[:min(4, len(frames))] if frames else None,
                    transcript=transcript
                )
                if not moderation_result.get("safe", True):
                    print(f"       ⚠️  Content flags: {moderation_result.get('flags', [])}")
            result["timings"]["moderation_s"] = round(perf_counter() - t0, 3)
            result["moderation"] = moderation_result

            # 5. Fuse Tags
            print("  [5/6] Fusing all tags...")
            final_tags = self.fusion.fuse_tags(visual_tags, audio_tags, text_tags)
            final_tags["keywords"] = keywords
            final_tags["objects"] = objects
            final_tags["transcript"] = transcript
            final_tags["language"] = audio_tags.get("language", text_tags.get("language", "unknown"))
            if not final_tags.get("topics"):
                final_tags["topics"] = text_tags.get("topics", [])
            result["tags"] = final_tags

            # 6. Generate Embedding
            t0 = perf_counter()
            if self.skip_embedding:
                print("  [6/6] Skipping embedding (fast mode)...")
                result["embedding"] = None
            else:
                print("  [6/6] Generating embedding...")
                embedding = self.visual_tagger.get_embedding(video_path)
                result["embedding"] = embedding.tolist()
            result["timings"]["embedding_s"] = round(perf_counter() - t0, 3)
            result["timings"]["total_s"] = round(perf_counter() - started, 3)

            # Display results
            self._display_results(final_tags)
            print(f"  ⏱️  Total: {result['timings']['total_s']}s")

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

        if tags.get("keywords"):
            print("\n  🔑 Keywords:")
            for kw in tags["keywords"][:8]:
                print(f"     - {kw}")

        if tags.get("objects"):
            print("\n  🧱 Objects:")
            for obj in tags["objects"][:8]:
                print(f"     - {obj}")

    def _build_embedding_for_storage(self, analysis_result: Dict[str, Any], video_id: Any):
        """Return a valid embedding even when embedding generation is skipped."""
        import numpy as np
        emb = analysis_result.get("embedding")
        if emb:
            return np.array(emb, dtype=float)
        fallback = np.zeros(config.embedding_dim, dtype=float)
        fallback[stable_index(str(video_id), config.embedding_dim)] = 1.0
        return fallback

    def store_in_qdrant(self, analysis_result: Dict, video_id: str = None):
        """Store the video embedding and metadata in Qdrant."""
        if analysis_result["status"] != "success":
            print(f"  ⚠️  Skipping storage due to analysis error")
            return
        if self.vector_db is None:
            print("  ⚠️  Qdrant storage not initialized (use --store)")
            return

        if video_id is None:
            # Sanitize video ID for Qdrant compatibility (handles Unicode filenames)
            video_name = Path(analysis_result["video_path"]).stem
            video_id = sanitize_video_id(video_name)

        tags = analysis_result.get("tags", {})
        now_iso = datetime.now(timezone.utc).isoformat()
        payload = {
            "video_name": analysis_result["video_name"],
            "filename": analysis_result["video_name"],
            "title": Path(analysis_result["video_name"]).stem.replace("_", " ").strip(),
            "video_path": analysis_result["video_path"],
            "genres": tags.get("genres", {}),
            "moods": tags.get("moods", {}),
            "topics": tags.get("topics", []),
            "keywords": tags.get("keywords", []),
            "objects": tags.get("objects", []),
            "transcript": tags.get("transcript", ""),
            "transcript_language": tags.get("language", "unknown"),
            "safe": analysis_result["moderation"].get("safe", True),
            "uploaded_at": now_iso,
            "upload_date": now_iso
        }

        self.vector_db.upsert_video(
            video_id=video_id,
            embedding=self._build_embedding_for_storage(analysis_result, video_id),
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
                "keywords": r.get("tags", {}).get("keywords", []),
                "objects": r.get("tags", {}).get("objects", []),
                "timings": r.get("timings", {}),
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
    parser.add_argument(
        "--max-frames",
        type=int,
        default=8,
        help="Number of frames to sample per video"
    )
    parser.add_argument(
        "--yolo-frames",
        type=int,
        default=2,
        help="Max sampled frames to run object detection on"
    )
    parser.add_argument(
        "--skip-moderation",
        action="store_true",
        help="Skip moderation stage to speed up batch runs"
    )
    parser.add_argument(
        "--skip-embedding",
        action="store_true",
        help="Skip visual embedding generation (uses deterministic fallback if --store)"
    )
    parser.add_argument(
        "--no-keyword-llm",
        action="store_true",
        help="Disable LLM keyword extraction and use local fallback"
    )

    args = parser.parse_args()

    # Find all videos
    folder_path = Path(args.folder)
    if not folder_path.exists():
        print(f"❌ Error: Folder not found: {args.folder}")
        sys.exit(1)

    extensions = {e.strip().lower() for e in args.extensions.split(",") if e.strip()}
    if args.recursive:
        videos = [
            f for f in folder_path.rglob("*")
            if f.is_file() and f.suffix.lstrip('.').lower() in extensions
        ]
    else:
        videos = [
            f for f in folder_path.iterdir()
            if f.is_file() and f.suffix.lstrip('.').lower() in extensions
        ]

    if not videos:
        print(f"❌ No videos found with extensions: {args.extensions}")
        sys.exit(1)

    print(f"\n🎬 Found {len(videos)} video(s) to process\n")

    # Process videos
    analyzer = VideoAnalyzer(
        max_frames=args.max_frames,
        yolo_frames=args.yolo_frames,
        store_enabled=args.store,
        skip_moderation=args.skip_moderation,
        skip_embedding=args.skip_embedding,
        use_llm_keywords=not args.no_keyword_llm
    )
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
    successful = [r for r in results if r.get("status") == "success"]
    if successful:
        totals = {
            "visual_s": 0.0,
            "audio_s": 0.0,
            "text_s": 0.0,
            "moderation_s": 0.0,
            "embedding_s": 0.0,
            "total_s": 0.0,
            "audio_extract_s": 0.0,
            "audio_transcribe_s": 0.0,
            "audio_features_s": 0.0,
            "audio_classify_s": 0.0,
        }
        for row in successful:
            timings = row.get("timings", {}) or {}
            for key in totals:
                totals[key] += float(timings.get(key, 0.0))

        avg_total = totals["total_s"] / len(successful)
        print("   Timing totals:")
        print(
            f"   total={totals['total_s']:.2f}s avg/video={avg_total:.2f}s"
            f" visual={totals['visual_s']:.2f}s audio={totals['audio_s']:.2f}s"
            f" text={totals['text_s']:.2f}s"
        )
        print(
            f"   audio breakdown: extract={totals['audio_extract_s']:.2f}s"
            f" transcribe={totals['audio_transcribe_s']:.2f}s"
            f" features={totals['audio_features_s']:.2f}s"
            f" classify={totals['audio_classify_s']:.2f}s"
        )
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
