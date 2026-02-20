"""Video quality assessment for production value and engagement prediction."""
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import cv2
from enum import Enum

try:
    import pytorchvideo
    PYTORCHVIDEO_AVAILABLE = True
except ImportError:
    PYTORCHVIDEO_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class QualityTier(Enum):
    """Quality tier classification."""
    PROFESSIONAL = "professional"
    SEMI_PROFESSIONAL = "semi_professional"
    AMATEUR = "amateur"
    POOR = "poor"


@dataclass
class TechnicalQualityMetrics:
    """Technical video quality metrics."""
    resolution_score: float = 0.0  # 0-1
    frame_rate_score: float = 0.0  # 0-1
    bitrate_score: float = 0.0  # 0-1
    codec_quality: float = 0.0  # 0-1
    compression_score: float = 0.0  # 0-1
    stability_score: float = 0.0  # 0-1 (camera shake)
    overall_technical_quality: float = 0.0  # 0-1


@dataclass
class ProductionValueMetrics:
    """Production value assessment metrics."""
    lighting_quality: float = 0.0  # 0-1
    audio_quality: float = 0.0  # 0-1
    editing_quality: float = 0.0  # 0-1
    color_grading: float = 0.0  # 0-1
    visual_effects: float = 0.0  # 0-1
    set_design: float = 0.0  # 0-1
    overall_production_value: float = 0.0  # 0-1


@dataclass
class ContentQualityMetrics:
    """Content quality assessment metrics."""
    clarity: float = 0.0  # 0-1
    engagement_potential: float = 0.0  # 0-1
    information_density: float = 0.0  # 0-1
    narrative_quality: float = 0.0  # 0-1
    visual_interest: float = 0.0  # 0-1
    audio_interest: float = 0.0  # 0-1
    overall_content_quality: float = 0.0  # 0-1


@dataclass
class VideoQualityAssessment:
    """Complete video quality assessment."""
    video_id: str = ""
    technical_quality: TechnicalQualityMetrics = field(default_factory=TechnicalQualityMetrics)
    production_value: ProductionValueMetrics = field(default_factory=ProductionValueMetrics)
    content_quality: ContentQualityMetrics = field(default_factory=ContentQualityMetrics)
    quality_tier: QualityTier = QualityTier.AMATEUR
    overall_score: float = 0.0  # 0-1
    engagement_prediction: float = 0.5  # 0-1
    recommendations: List[str] = field(default_factory=list)
    processing_time: float = 0.0


class VideoQualityAssessor:
    """
    Video quality assessment for production value and engagement prediction.

    Provides:
    - Technical quality assessment (resolution, frame rate, bitrate, codec)
    - Production value scoring (lighting, audio, editing, color grading)
    - Content quality metrics (clarity, engagement potential, information density)
    - Engagement prediction models
    """

    def __init__(
        self,
        min_resolution: Tuple[int, int] = (1920, 1080),
        min_frame_rate: float = 30.0,
        min_bitrate: int = 5000  # kbps
    ):
        """
        Initialize video quality assessor.

        Args:
            min_resolution: Minimum resolution for high quality
            min_frame_rate: Minimum frame rate for high quality
            min_bitrate: Minimum bitrate for high quality (kbps)
        """
        self.min_resolution = min_resolution
        self.min_frame_rate = min_frame_rate
        self.min_bitrate = min_bitrate

        logger.info("VideoQualityAssessor initialized")

    def assess_video(
        self,
        video_path: str,
        video_id: str = "",
        audio_analysis: Optional[Dict[str, Any]] = None,
        visual_analysis: Optional[Dict[str, Any]] = None
    ) -> VideoQualityAssessment:
        """
        Perform complete video quality assessment.

        Args:
            video_path: Path to video file
            video_id: Optional video identifier
            audio_analysis: Optional audio analysis results
            visual_analysis: Optional visual analysis results

        Returns:
            Complete VideoQualityAssessment
        """
        import time
        start_time = time.time()

        logger.info(f"Starting video quality assessment for: {video_path}")

        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        result = VideoQualityAssessment(video_id=video_id or Path(video_path).stem)

        # Get video properties
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open video: {video_path}")
            return result

        try:
            # Extract video metadata
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0

            # 1. Technical Quality Assessment
            result.technical_quality = self._assess_technical_quality(
                video_path, width, height, fps, duration
            )

            # 2. Production Value Assessment
            result.production_value = self._assess_production_value(
                cap, audio_analysis, visual_analysis
            )

            # 3. Content Quality Assessment
            result.content_quality = self._assess_content_quality(
                cap, audio_analysis, visual_analysis, duration
            )

            # 4. Calculate overall scores
            result.overall_score = self._calculate_overall_score(result)

            # 5. Determine quality tier
            result.quality_tier = self._determine_quality_tier(result.overall_score)

            # 6. Predict engagement
            result.engagement_prediction = self._predict_engagement(result)

            # 7. Generate recommendations
            result.recommendations = self._generate_recommendations(result)

        finally:
            cap.release()

        result.processing_time = time.time() - start_time
        logger.info(f"Video quality assessment completed in {result.processing_time:.2f}s")

        return result

    def _assess_technical_quality(
        self,
        video_path: str,
        width: int,
        height: float,
        fps: float,
        duration: float
    ) -> TechnicalQualityMetrics:
        """Assess technical quality metrics."""
        result = TechnicalQualityMetrics()

        # Resolution score
        pixels = width * height
        min_pixels = self.min_resolution[0] * self.min_resolution[1]
        result.resolution_score = min(1.0, pixels / min_pixels)

        # Frame rate score
        result.frame_rate_score = min(1.0, fps / self.min_frame_rate)

        # Bitrate score (estimate from file size)
        file_size_bytes = Path(video_path).stat().st_size
        if duration > 0:
            bitrate_kbps = (file_size_bytes * 8) / (duration * 1000)
            result.bitrate_score = min(1.0, bitrate_kbps / self.min_bitrate)
        else:
            result.bitrate_score = 0.5

        # Codec quality (H.264/H.265 preferred)
        result.codec_quality = 0.8  # Default assumption

        # Compression score (inverse of artifacts)
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            # Sample a few frames
            compression_scores = []
            for i in range(5):
                frame_idx = int(i * cap.get(cv2.CAP_PROP_FRAME_COUNT) / 5)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    # Measure compression artifacts (blocking)
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    # Simple measure: high frequency content
                    edges = cv2.Canny(gray, 50, 150)
                    edge_ratio = np.count_nonzero(edges) / (gray.shape[0] * gray.shape[1])
                    compression_scores.append(edge_ratio)

            if compression_scores:
                result.compression_score = np.mean(compression_scores) * 2  # Scale to 0-1

            cap.release()

        # Stability score (camera shake detection)
        result.stability_score = self._assess_stability(video_path)

        # Overall technical quality
        result.overall_technical_quality = (
            result.resolution_score * 0.25 +
            result.frame_rate_score * 0.2 +
            result.bitrate_score * 0.2 +
            result.codec_quality * 0.15 +
            result.compression_score * 0.1 +
            result.stability_score * 0.1
        )

        return result

    def _assess_stability(self, video_path: str) -> float:
        """Assess camera stability (inverse of shake)."""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return 0.5

            prev_gray = None
            motion_scores = []

            for i in range(10):
                frame_idx = int(i * cap.get(cv2.CAP_PROP_FRAME_COUNT) / 10)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret:
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                if prev_gray is not None:
                    # Calculate optical flow or simple motion
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    motion_magnitude = np.mean(np.sqrt(flow[..., 0]**2 + flow[..., 1]**2))
                    motion_scores.append(motion_magnitude)

                prev_gray = gray

            cap.release()

            if motion_scores:
                avg_motion = np.mean(motion_scores)
                # Lower motion = more stable
                stability = max(0.0, 1.0 - avg_motion / 20)
                return stability

        except Exception as e:
            logger.debug(f"Stability assessment failed: {e}")

        return 0.5  # Default

    def _assess_production_value(
        self,
        cap: cv2.VideoCapture,
        audio_analysis: Optional[Dict[str, Any]],
        visual_analysis: Optional[Dict[str, Any]]
    ) -> ProductionValueMetrics:
        """Assess production value metrics."""
        result = ProductionValueMetrics()

        # Lighting quality
        result.lighting_quality = self._assess_lighting(cap)

        # Audio quality (from audio analysis if available)
        if audio_analysis:
            audio_quality = audio_analysis.get("audio_analysis", {}).get("quality", {})
            result.audio_quality = audio_quality.get("overall_quality", 0.5)
        else:
            result.audio_quality = 0.5

        # Editing quality
        result.editing_quality = self._assess_editing_quality(cap)

        # Color grading
        if visual_analysis:
            aesthetics = visual_analysis.get("visual_analysis", {}).get("aesthetics", {})
            color_grading_type = aesthetics.get("color_grading", "unknown")
            if color_grading_type in ["vibrant", "vintage", "moody", "high_contrast"]:
                result.color_grading = 0.8
            elif color_grading_type != "none":
                result.color_grading = 0.6
            else:
                result.color_grading = 0.4
        else:
            result.color_grading = self._assess_color_grading(cap)

        # Visual effects (simplified detection)
        result.visual_effects = self._detect_visual_effects(cap)

        # Set design (background quality)
        result.set_design = self._assess_set_design(cap)

        # Overall production value
        result.overall_production_value = (
            result.lighting_quality * 0.2 +
            result.audio_quality * 0.2 +
            result.editing_quality * 0.2 +
            result.color_grading * 0.15 +
            result.visual_effects * 0.1 +
            result.set_design * 0.15
        )

        return result

    def _assess_lighting(self, cap: cv2.VideoCapture) -> float:
        """Assess lighting quality."""
        try:
            frame_idx = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                return 0.5

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Good lighting: appropriate brightness, low noise
            brightness = np.mean(gray) / 255.0
            # Ideal brightness around 0.4-0.7
            brightness_score = 1.0 - abs(brightness - 0.55) / 0.55

            # Check for hot spots or overexposure
            _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY)
            overexposed_ratio = np.count_nonzero(binary) / (gray.shape[0] * gray.shape[1])
            exposure_score = max(0.0, 1.0 - overexposed_ratio * 10)

            return (brightness_score + exposure_score) / 2

        except Exception:
            return 0.5

    def _assess_editing_quality(self, cap: cv2.VideoCapture) -> float:
        """Assess editing quality."""
        # Sample frames to check for consistent quality
        scores = []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        for i in range(5):
            frame_idx = int(i * total_frames / 5)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                # Check sharpness consistency
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
                scores.append(min(1.0, sharpness / 500))

        if scores:
            return np.mean(scores)
        return 0.5

    def _assess_color_grading(self, cap: cv2.VideoCapture) -> float:
        """Assess color grading quality."""
        try:
            frame_idx = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                return 0.5

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            # Good color grading: appropriate saturation, balanced colors
            saturation = np.mean(hsv[:, :, 1]) / 255.0
            saturation_score = min(1.0, saturation / 0.6)

            # Check color balance
            mean_hue = np.mean(hsv[:, :, 0])
            # Well-distributed colors
            hue_score = 0.7  # Default

            return (saturation_score + hue_score) / 2

        except Exception:
            return 0.5

    def _detect_visual_effects(self, cap: cv2.VideoCapture) -> float:
        """Detect presence and quality of visual effects."""
        # Simplified detection - in production would use ML
        return 0.3  # Default low score

    def _assess_set_design(self, cap: cv2.VideoCapture) -> float:
        """Assess set/background quality."""
        try:
            frame_idx = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / 2)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                return 0.5

            # Check for clean, intentional background
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Edge density indicates complexity
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.count_nonzero(edges) / (gray.shape[0] * gray.shape[1])

            # Medium edge density is good
            if 0.05 < edge_density < 0.2:
                return 0.8
            elif 0.02 < edge_density < 0.3:
                return 0.6
            else:
                return 0.4

        except Exception:
            return 0.5

    def _assess_content_quality(
        self,
        cap: cv2.VideoCapture,
        audio_analysis: Optional[Dict[str, Any]],
        visual_analysis: Optional[Dict[str, Any]],
        duration: float
    ) -> ContentQualityMetrics:
        """Assess content quality metrics."""
        result = ContentQualityMetrics()

        # Clarity
        result.clarity = self._assess_clarity(visual_analysis)

        # Engagement potential
        result.engagement_potential = self._assess_engagement_potential(
            visual_analysis, audio_analysis, duration
        )

        # Information density
        result.information_density = self._assess_information_density(
            audio_analysis, duration
        )

        # Narrative quality
        result.narrative_quality = self._assess_narrative_quality(visual_analysis)

        # Visual interest
        result.visual_interest = self._assess_visual_interest(visual_analysis)

        # Audio interest
        result.audio_interest = self._assess_audio_interest(audio_analysis)

        # Overall content quality
        result.overall_content_quality = (
            result.clarity * 0.15 +
            result.engagement_potential * 0.25 +
            result.information_density * 0.15 +
            result.narrative_quality * 0.15 +
            result.visual_interest * 0.15 +
            result.audio_interest * 0.15
        )

        return result

    def _assess_clarity(self, visual_analysis: Optional[Dict[str, Any]]) -> float:
        """Assess content clarity."""
        if visual_analysis:
            quality = visual_analysis.get("quality_metrics", {})
            return quality.get("overall_quality", 0.5)
        return 0.5

    def _assess_engagement_potential(
        self,
        visual_analysis: Optional[Dict[str, Any]],
        audio_analysis: Optional[Dict[str, Any]],
        duration: float
    ) -> float:
        """Assess engagement potential."""
        score = 0.5

        # Check for engaging visual elements
        if visual_analysis:
            visual = visual_analysis.get("visual_analysis", {})
            pace = visual.get("pace", {})
            energy = pace.get("energy_level", 0.5)
            score += energy * 0.2

            faces = visual.get("faces", {})
            if faces.get("faces_present"):
                score += 0.1

        # Check for engaging audio elements
        if audio_analysis:
            audio = audio_analysis.get("audio_analysis", {})
            music = audio.get("music", {})
            if music.get("has_music"):
                score += 0.1

            voice = audio.get("voice", {})
            if voice.get("has_speech"):
                score += 0.1

        return min(1.0, score)

    def _assess_information_density(
        self,
        audio_analysis: Optional[Dict[str, Any]],
        duration: float
    ) -> float:
        """Assess information density."""
        if audio_analysis:
            audio = audio_analysis.get("audio_analysis", {})
            voice = audio.get("voice", {})

            # Speech rate indicates information density
            speaking_rate = voice.get("speaking_rate", 0)
            if speaking_rate > 150:  # Fast speech = high density
                return 0.8
            elif speaking_rate > 100:
                return 0.6
            else:
                return 0.4

        return 0.5

    def _assess_narrative_quality(self, visual_analysis: Optional[Dict[str, Any]]) -> float:
        """Assess narrative quality."""
        if visual_analysis:
            content = visual_analysis.get("content_understanding", {})
            narrative = content.get("narrative_structure", {})

            has_structure = (
                narrative.get("has_intro", False) and
                narrative.get("has_body", False) and
                narrative.get("has_outro", False)
            )

            if has_structure:
                return 0.8
            elif narrative.get("has_hook", False):
                return 0.6

        return 0.5

    def _assess_visual_interest(self, visual_analysis: Optional[Dict[str, Any]]) -> float:
        """Assess visual interest."""
        if visual_analysis:
            visual = visual_analysis.get("visual_analysis", {})
            aesthetics = visual.get("aesthetics", {})

            # Interesting aesthetics
            style = aesthetics.get("visual_style", "unknown")
            if style == "cinematic":
                return 0.9
            elif style in ["vlog", "documentary"]:
                return 0.7
            else:
                return 0.5

        return 0.5

    def _assess_audio_interest(self, audio_analysis: Optional[Dict[str, Any]]) -> float:
        """Assess audio interest."""
        if audio_analysis:
            audio = audio_analysis.get("audio_analysis", {})
            music = audio.get("music", {})
            voice = audio.get("voice", {})

            # Has both music and speech = more interesting
            has_music = music.get("has_music", False)
            has_speech = voice.get("has_speech", False)

            if has_music and has_speech:
                return 0.9
            elif has_music or has_speech:
                return 0.6
            else:
                return 0.3

        return 0.5

    def _calculate_overall_score(self, result: VideoQualityAssessment) -> float:
        """Calculate overall quality score."""
        return (
            result.technical_quality.overall_technical_quality * 0.3 +
            result.production_value.overall_production_value * 0.35 +
            result.content_quality.overall_content_quality * 0.35
        )

    def _determine_quality_tier(self, overall_score: float) -> QualityTier:
        """Determine quality tier from overall score."""
        if overall_score >= 0.8:
            return QualityTier.PROFESSIONAL
        elif overall_score >= 0.6:
            return QualityTier.SEMI_PROFESSIONAL
        elif overall_score >= 0.4:
            return QualityTier.AMATEUR
        else:
            return QualityTier.POOR

    def _predict_engagement(self, result: VideoQualityAssessment) -> float:
        """Predict user engagement based on quality assessment."""
        # Weighted combination of factors known to correlate with engagement
        return (
            result.technical_quality.overall_technical_quality * 0.2 +
            result.production_value.overall_production_value * 0.3 +
            result.content_quality.engagement_potential * 0.5
        )

    def _generate_recommendations(self, result: VideoQualityAssessment) -> List[str]:
        """Generate improvement recommendations."""
        recommendations = []

        if result.technical_quality.resolution_score < 0.5:
            recommendations.append("Increase video resolution for better quality")

        if result.technical_quality.frame_rate_score < 0.5:
            recommendations.append("Use higher frame rate for smoother motion")

        if result.production_value.lighting_quality < 0.5:
            recommendations.append("Improve lighting for better visual quality")

        if result.production_value.audio_quality < 0.5:
            recommendations.append("Enhance audio quality for better viewer experience")

        if result.content_quality.engagement_potential < 0.5:
            recommendations.append("Add more engaging elements to capture viewer attention")

        if result.content_quality.narrative_quality < 0.5:
            recommendations.append("Improve narrative structure with clear intro and outro")

        if not recommendations:
            recommendations.append("Video quality is good, maintain current standards")

        return recommendations

    def to_dict(self, assessment: VideoQualityAssessment) -> Dict[str, Any]:
        """Convert assessment to dictionary for JSON serialization."""
        return {
            "video_id": assessment.video_id,
            "quality_metrics": {
                "technical_quality": {
                    "resolution_score": assessment.technical_quality.resolution_score,
                    "frame_rate_score": assessment.technical_quality.frame_rate_score,
                    "bitrate_score": assessment.technical_quality.bitrate_score,
                    "codec_quality": assessment.technical_quality.codec_quality,
                    "compression_score": assessment.technical_quality.compression_score,
                    "stability_score": assessment.technical_quality.stability_score,
                    "overall_technical_quality": assessment.technical_quality.overall_technical_quality
                },
                "production_value": {
                    "lighting_quality": assessment.production_value.lighting_quality,
                    "audio_quality": assessment.production_value.audio_quality,
                    "editing_quality": assessment.production_value.editing_quality,
                    "color_grading": assessment.production_value.color_grading,
                    "visual_effects": assessment.production_value.visual_effects,
                    "set_design": assessment.production_value.set_design,
                    "overall_production_value": assessment.production_value.overall_production_value
                },
                "content_quality": {
                    "clarity": assessment.content_quality.clarity,
                    "engagement_potential": assessment.content_quality.engagement_potential,
                    "information_density": assessment.content_quality.information_density,
                    "narrative_quality": assessment.content_quality.narrative_quality,
                    "visual_interest": assessment.content_quality.visual_interest,
                    "audio_interest": assessment.content_quality.audio_interest,
                    "overall_content_quality": assessment.content_quality.overall_content_quality
                }
            },
            "quality_tier": assessment.quality_tier.value,
            "overall_score": assessment.overall_score,
            "engagement_prediction": assessment.engagement_prediction,
            "recommendations": assessment.recommendations,
            "processing_time": assessment.processing_time
        }


def create_video_quality_assessor(**kwargs) -> VideoQualityAssessor:
    """Factory function to create VideoQualityAssessor instance."""
    return VideoQualityAssessor(**kwargs)
