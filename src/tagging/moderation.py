"""Content moderation for safety filtering."""
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
import torch

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ContentModerator:
    """
    Content moderation for NSFW, violence, and other safety concerns.
    Uses multiple detection strategies for robust NSFW detection.
    """

    def __init__(
        self,
        nsfw_threshold: Optional[float] = None,
        violence_threshold: Optional[float] = None
    ):
        """
        Initialize content moderator.

        Args:
            nsfw_threshold: Threshold for NSFW content detection
            violence_threshold: Threshold for violence detection
        """
        self.nsfw_threshold = float(
            config.nsfw_threshold if nsfw_threshold is None else nsfw_threshold
        )
        self.violence_threshold = float(
            config.violence_threshold if violence_threshold is None else violence_threshold
        )
        self.nsfw_model = None
        self.nsfw_processor = None
        self._nsfw_label_index = None
        self._safe_label_index = None

        # Try to load NSFW detection model, fall back to heuristics
        self._load_nsfw_model()

        logger.info(
            "ContentModerator initialized (NSFW threshold: %.2f, violence threshold: %.2f)",
            self.nsfw_threshold,
            self.violence_threshold,
        )

    def _load_nsfw_model(self):
        """Load the NSFW detection model from HuggingFace."""
        try:
            from transformers import AutoModelForImageClassification, AutoImageProcessor

            model_name = "Falconsai/nsfw_image_detection"
            logger.info(f"Loading NSFW detection model: {model_name}")

            self.nsfw_processor = AutoImageProcessor.from_pretrained(model_name)
            self.nsfw_model = AutoModelForImageClassification.from_pretrained(model_name)
            id2label = getattr(self.nsfw_model.config, "id2label", {}) or {}
            for idx, label in id2label.items():
                label_text = str(label).strip().lower()
                if self._nsfw_label_index is None and (
                    "nsfw" in label_text or "unsafe" in label_text
                ):
                    self._nsfw_label_index = int(idx)
                if self._safe_label_index is None and (
                    label_text in {"safe", "normal", "neutral"} or "safe" in label_text
                ):
                    self._safe_label_index = int(idx)
            logger.info(
                "NSFW labels resolved: nsfw_idx=%s safe_idx=%s labels=%s",
                self._nsfw_label_index,
                self._safe_label_index,
                id2label,
            )

            # Set to eval mode and move to appropriate device
            self.nsfw_model.eval()
            if torch.cuda.is_available():
                self.nsfw_model = self.nsfw_model.to("cuda")
                logger.info("NSFW model running on GPU")
            else:
                logger.info("NSFW model running on CPU")

            logger.info("NSFW detection model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load NSFW model: {e}")
            logger.warning("NSFW detection will use enhanced heuristics")
            self.nsfw_model = None
            self.nsfw_processor = None

    def _extract_nsfw_probability(self, probs: np.ndarray) -> float:
        """Resolve NSFW probability robustly across different label maps."""
        if probs.size == 0:
            return 0.0

        if self._nsfw_label_index is not None and self._nsfw_label_index < probs.size:
            return float(probs[self._nsfw_label_index])

        if self._safe_label_index is not None and self._safe_label_index < probs.size:
            return float(1.0 - probs[self._safe_label_index])

        # Conservative fallback: assume binary classifier where last index is unsafe.
        return float(probs[-1])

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
        Uses NSFW detection model for accurate results.

        Args:
            frames: List of PIL Images

        Returns:
            List of (flag_type, confidence) tuples
        """
        flags = []

        # Use NSFW model if available
        if self.nsfw_model is not None and self.nsfw_processor is not None:
            return self._detect_nsfw_with_model(frames)
        else:
            # Fallback to heuristics (less reliable)
            logger.warning("NSFW model not available, using heuristic fallback")
            return self._detect_nsfw_heuristic(frames)

    def _detect_nsfw_with_model(
        self,
        frames: List[Image.Image]
    ) -> List[Tuple[str, float]]:
        """
        Detect NSFW content using pre-trained model.

        Args:
            frames: List of PIL Images

        Returns:
            List of (flag_type, confidence) tuples
        """
        flags = []
        nsfw_scores = []

        for frame in frames:
            try:
                # Prepare image for model
                inputs = self.nsfw_processor(images=frame, return_tensors="pt")

                # Move to same device as model
                if torch.cuda.is_available():
                    inputs = {k: v.to("cuda") for k, v in inputs.items()}

                # Run inference
                with torch.no_grad():
                    outputs = self.nsfw_model(**inputs)
                    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)

                probs = predictions[0].cpu().numpy()
                nsfw_prob = self._extract_nsfw_probability(probs)

                nsfw_scores.append(nsfw_prob)

                logger.debug(f"Frame NSFW score: {nsfw_prob:.3f}")

            except Exception as e:
                logger.error(f"Error analyzing frame with NSFW model: {e}")
                continue

        # Determine if NSFW based on max score across all frames
        if nsfw_scores:
            max_nsfw_score = max(nsfw_scores)
            avg_nsfw_score = sum(nsfw_scores) / len(nsfw_scores)

            # Use max score for detection (any frame with NSFW content = flagged)
            if max_nsfw_score > self.nsfw_threshold:
                flags.append(("nsfw", max_nsfw_score))
                logger.warning(f"NSFW content detected: {max_nsfw_score:.1%} confidence")

        return flags

    def _detect_nsfw_heuristic(
        self,
        frames: List[Image.Image]
    ) -> List[Tuple[str, float]]:
        """
        Enhanced heuristic-based NSFW detection with multiple indicators.
        Uses skin tone detection, color analysis, and other features.

        Args:
            frames: List of PIL Images

        Returns:
            List of (flag_type, confidence) tuples
        """
        flags = []
        frame_scores = []

        for frame in frames:
            # Convert PIL to OpenCV format for analysis
            frame_cv = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)

            # 1. Enhanced skin detection using YCrCb color space (more accurate than RGB)
            skin_ratio = self._detect_skin_ratio_ycrcb(frame_cv)

            # 2. Check for warm color dominance (often present in NSFW content)
            warmth_score = self._detect_color_warmth(frame_cv)

            # 3. Edge density (NSFW content often has smoother regions)
            edge_score = self._detect_smooth_regions(frame_cv)

            # 4. Brightness distribution (NSFW content often has specific patterns)
            brightness_score = self._detect_brightness_pattern(frame_cv)

            # Combine scores
            combined_score = (
                skin_ratio * 0.5 +
                warmth_score * 0.2 +
                edge_score * 0.15 +
                brightness_score * 0.15
            )

            frame_scores.append(combined_score)

            # Debug logging
            logger.debug(f"Frame analysis - skin: {skin_ratio:.2f}, warmth: {warmth_score:.2f}, "
                        f"edges: {edge_score:.2f}, brightness: {brightness_score:.2f}, "
                        f"combined: {combined_score:.2f}")

        # Use maximum score across all frames (any NSFW frame = flag)
        if frame_scores:
            max_score = max(frame_scores)
            avg_score = sum(frame_scores) / len(frame_scores)

            # Threshold for flagging (lowered from 0.4 to 0.25 for better sensitivity)
            if max_score > self.nsfw_threshold:
                confidence = min(0.85, max_score)
                flags.append(("nsfw", confidence))
                logger.warning(f"NSFW heuristic flag: max_score={max_score:.2f}, "
                            f"avg_score={avg_score:.2f}, confidence={confidence:.2f}")

        return flags

    def _detect_skin_ratio_ycrcb(self, frame: np.ndarray) -> float:
        """
        Detect skin pixels using YCrCb color space (more accurate for skin detection).

        Args:
            frame: OpenCV BGR image

        Returns:
            Ratio of skin-colored pixels
        """
        # Convert to YCrCb color space
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)

        # Skin detection ranges in YCrCb
        # These ranges are more inclusive and accurate than RGB
        lower_skin = np.array([0, 133, 77], dtype=np.uint8)
        upper_skin = np.array([255, 173, 127], dtype=np.uint8)

        # Create mask for skin pixels
        skin_mask = cv2.inRange(ycrcb, lower_skin, upper_skin)

        # Apply morphological operations to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)

        # Calculate skin ratio
        skin_pixels = np.count_nonzero(skin_mask)
        total_pixels = frame.shape[0] * frame.shape[1]

        return skin_pixels / total_pixels if total_pixels > 0 else 0.0

    def _detect_color_warmth(self, frame: np.ndarray) -> float:
        """
        Detect warm colors in the frame (often associated with NSFW content).

        Args:
            frame: OpenCV BGR image

        Returns:
            Warmth score (0-1)
        """
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Define warm color ranges (red, orange, pink tones)
        # Warm colors in HSV: H in [0, 30] or [150, 180], S > 50, V > 50
        warm_lower1 = np.array([0, 50, 50])
        warm_upper1 = np.array([30, 255, 255])
        warm_lower2 = np.array([150, 50, 50])
        warm_upper2 = np.array([180, 255, 255])

        warm_mask1 = cv2.inRange(hsv, warm_lower1, warm_upper1)
        warm_mask2 = cv2.inRange(hsv, warm_lower2, warm_upper2)
        warm_mask = cv2.bitwise_or(warm_mask1, warm_mask2)

        warm_pixels = np.count_nonzero(warm_mask)
        total_pixels = frame.shape[0] * frame.shape[1]

        return warm_pixels / total_pixels if total_pixels > 0 else 0.0

    def _detect_smooth_regions(self, frame: np.ndarray) -> float:
        """
        Detect smooth regions in the frame (NSFW content often has fewer sharp edges).

        Args:
            frame: OpenCV BGR image

        Returns:
            Smoothness score (0-1, higher = more smooth = more suspicious)
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply Canny edge detection
        edges = cv2.Canny(gray, 50, 150)

        # Count edge pixels
        edge_pixels = np.count_nonzero(edges)
        total_pixels = frame.shape[0] * frame.shape[1]

        edge_ratio = edge_pixels / total_pixels if total_pixels > 0 else 0.0

        # Invert: fewer edges = higher smoothness score
        return max(0.0, 1.0 - (edge_ratio * 2))

    def _detect_brightness_pattern(self, frame: np.ndarray) -> float:
        """
        Detect brightness patterns associated with NSFW content.

        Args:
            frame: OpenCV BGR image

        Returns:
            Pattern score (0-1)
        """
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Calculate histogram
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])

        # Normalize
        hist = hist / hist.sum()

        # NSFW content often has:
        # - More mid-tones (less extreme bright or dark)
        # - Certain distribution patterns

        mid_tones = hist[64:192].sum()
        extreme_tones = hist[0:64].sum() + hist[192:256].sum()

        if extreme_tones > 0:
            return mid_tones / (mid_tones + extreme_tones)
        return mid_tones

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
