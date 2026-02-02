"""Content moderation for safety filtering."""
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
from PIL import Image

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ContentModerator:
    """
    Content moderation for NSFW, violence, and other safety concerns.
    """

    def __init__(
        self,
        nsfw_threshold: float = 0.5,
        violence_threshold: float = 0.5
    ):
        """
        Initialize content moderator.

        Args:
            nsfw_threshold: Threshold for NSFW content detection
            violence_threshold: Threshold for violence detection
        """
        self.nsfw_threshold = nsfw_threshold
        self.violence_threshold = violence_threshold

        # TODO: Load actual moderation models
        # For now, using heuristic-based approach
        logger.info("ContentModerator initialized (heuristic mode)")

    def moderate_video(
        self,
        video_path: str,
        frames: Optional[List[Image.Image]] = None,
        transcript: Optional[str] = None
    ) -> Dict[str, any]:
        """
        Moderate video content for safety.

        Args:
            video_path: Path to video file
            frames: Optional pre-extracted frames
            transcript: Optional video transcript

        Returns:
            Moderation results dictionary
        """
        result = {
            "safe": True,
            "confidence": 0.0,
            "flags": [],
            "categories": {
                "nsfw": {"detected": False, "confidence": 0.0},
                "violence": {"detected": False, "confidence": 0.0},
                "hate_speech": {"detected": False, "confidence": 0.0},
                "self_harm": {"detected": False, "confidence": 0.0}
            }
        }

        # Check text content
        if transcript:
            text_flags = self.moderate_text(transcript)
            for flag in text_flags:
                result["flags"].append(flag)
                result["categories"][flag]["detected"] = True

        # Check visual content
        if frames:
            visual_flags = self.moderate_frames(frames)
            for flag, confidence in visual_flags:
                result["flags"].append(flag)
                if flag in result["categories"]:
                    result["categories"][flag]["detected"] = True
                    result["categories"][flag]["confidence"] = max(
                        result["categories"][flag]["confidence"],
                        confidence
                    )

        # Determine overall safety
        result["safe"] = len(result["flags"]) == 0
        result["confidence"] = max(
            cat["confidence"] for cat in result["categories"].values()
        )

        if not result["safe"]:
            logger.warning(f"Content moderation flags for {video_path}: {result['flags']}")

        return result

    def moderate_frames(
        self,
        frames: List[Image.Image]
    ) -> List[Tuple[str, float]]:
        """
        Moderate individual frames for visual safety issues.

        Args:
            frames: List of PIL Images

        Returns:
            List of (flag_type, confidence) tuples
        """
        flags = []

        # TODO: Integrate actual NSFW detection model
        # For POC, use simple heuristics

        # Check for potential issues based on image statistics
        for frame in frames:
            # Convert to numpy for analysis
            img_array = np.array(frame)

            # Simple skin-tone detection (basic heuristic)
            # This is NOT a reliable NSFW detector, just for POC
            skin_ratio = self._detect_skin_ratio(img_array)

            # High skin ratio + certain aspect ratios might indicate NSFW
            if skin_ratio > 0.3:
                aspect_ratio = frame.width / frame.height
                if 0.5 < aspect_ratio < 2.0:
                    flags.append(("nsfw", min(0.8, skin_ratio)))

        return flags

    def moderate_text(self, text: str) -> List[str]:
        """
        Moderate text transcript for safety issues.

        Args:
            text: Text to analyze

        Returns:
            List of detected flag types
        """
        flags = []
        text_lower = text.lower()

        # Hate speech patterns (simplified)
        hate_patterns = [
            "hate", "kill all", "terrorist", "supremacist"
        ]

        for pattern in hate_patterns:
            if pattern in text_lower:
                flags.append("hate_speech")
                break

        # Self-harm patterns
        self_harm_patterns = [
            "kill myself", "suicide", "end it all", "want to die"
        ]

        for pattern in self_harm_patterns:
            if pattern in text_lower:
                flags.append("self_harm")
                break

        # Violence patterns
        violence_patterns = [
            "murder", "kill them", "shoot", "stab", "bomb"
        ]

        for pattern in violence_patterns:
            if pattern in text_lower:
                flags.append("violence")
                break

        return flags

    def _detect_skin_ratio(self, img_array: np.ndarray) -> float:
        """
        Detect approximate skin-colored pixels ratio.

        Args:
            img_array: RGB image array

        Returns:
            Ratio of skin-colored pixels
        """
        # Simple skin color range (RGB)
        # This is a very basic heuristic
        lower = np.array([0, 20, 70])
        upper = np.array([50, 150, 255])

        # Count pixels in range
        mask = np.all(
            (img_array >= lower) & (img_array <= upper),
            axis=-1
        )

        return np.mean(mask)

    def check_video_metadata(
        self,
        video_path: str
    ) -> Dict[str, any]:
        """
        Check video metadata for potential issues.

        Args:
            video_path: Path to video file

        Returns:
            Metadata check results
        """
        result = {
            "size_ok": True,
            "duration_ok": True,
            "issues": []
        }

        path = Path(video_path)

        # Check file size
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > 500:  # 500 MB limit
            result["size_ok"] = False
            result["issues"].append(f"File too large: {size_mb:.1f}MB")

        # Check duration (using opencv)
        try:
            import cv2
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()

            if fps > 0:
                duration = frame_count / fps
                if duration > 600:  # 10 minutes
                    result["duration_ok"] = False
                    result["issues"].append(f"Video too long: {duration:.1f}s")
        except Exception as e:
            logger.warning(f"Could not check video duration: {e}")

        return result

    def generate_moderation_report(
        self,
        moderation_result: Dict[str, any]
    ) -> str:
        """
        Generate human-readable moderation report.

        Args:
            moderation_result: Result from moderate_video()

        Returns:
            Formatted report string
        """
        if moderation_result["safe"]:
            return "✅ Content passed safety checks"

        report = ["⚠️ Content moderation flags:"]
        for flag in moderation_result["flags"]:
            category = moderation_result["categories"].get(flag, {})
            confidence = category.get("confidence", 0.0)
            report.append(f"  - {flag}: {confidence:.1%} confidence")

        return "\n".join(report)

    def should_block(self, moderation_result: Dict[str, any]) -> bool:
        """
        Determine if content should be blocked.

        Args:
            moderation_result: Result from moderate_video()

        Returns:
            True if content should be blocked
        """
        # Block if any high-confidence severe flags
        severe_flags = ["nsfw", "violence", "hate_speech"]
        threshold = 0.7

        for flag in severe_flags:
            if moderation_result["categories"][flag]["detected"]:
                if moderation_result["categories"][flag]["confidence"] >= threshold:
                    return True

        # Block if multiple flags
        if len(moderation_result["flags"]) >= 2:
            return True

        return False


def create_content_moderator(**kwargs) -> ContentModerator:
    """Factory function to create ContentModerator instance."""
    return ContentModerator(**kwargs)
