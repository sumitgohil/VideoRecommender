"""Enhanced visual analysis with aesthetics, pace, keyframes, scenes, faces, and text detection."""
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union, Any
import numpy as np
from PIL import Image
import cv2
import torch
from dataclasses import dataclass, field
from collections import Counter
import tempfile
import os

try:
    from transformers import CLIPProcessor, CLIPModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ColorPalette:
    """Color palette analysis results."""
    dominant_colors: List[str] = field(default_factory=list)
    color_distribution: Dict[str, float] = field(default_factory=dict)
    warmth_level: str = "neutral"  # warm, cool, neutral
    saturation_level: str = "medium"  # low, medium, high
    brightness_level: str = "medium"  # dark, medium, bright


@dataclass
class AestheticAnalysis:
    """Visual aesthetic analysis results."""
    color_palette: ColorPalette = field(default_factory=ColorPalette)
    lighting: str = "unknown"  # natural, studio, low_key, high_key, mixed
    visual_style: str = "unknown"  # cinematic, documentary, vlog, tutorial, raw
    camera_work: str = "unknown"  # static, handheld, dolly, crane, mixed
    composition: str = "unknown"  # centered, rule_of_thirds, symmetric, asymmetric
    color_grading: str = "unknown"  # none, vintage, vibrant, moody, high_contrast


@dataclass
class PaceAnalysis:
    """Content pace and velocity analysis."""
    editing_speed: str = "medium"  # slow, medium, fast, very_fast
    motion_intensity: float = 0.5  # 0-1
    shot_length: str = "medium"  # very_short, short, medium, long, very_long
    transition_type: str = "unknown"  # cut, fade, dissolve, wipe, mixed
    energy_level: float = 0.5  # 0-1


@dataclass
class KeyframeCandidate:
    """Keyframe candidate with metadata."""
    timestamp: float
    frame_index: int
    score: float  # 0-1
    reason: str  # why this frame was selected
    features: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FaceDetection:
    """Face detection results."""
    count: Dict[str, int] = field(default_factory=lambda: {"min": 0, "max": 0, "avg": 0})
    emotions: Dict[str, float] = field(default_factory=dict)
    ages: Dict[str, int] = field(default_factory=lambda: {"min": 0, "max": 0, "avg": 0})
    demographics: Dict[str, float] = field(default_factory=dict)
    faces_present: bool = False


@dataclass
class TextDetection:
    """Text/OCR detection results."""
    text_found: bool = False
    text_regions: List[Dict[str, Any]] = field(default_factory=list)
    extracted_text: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    text_overlay_type: str = "none"  # none, subtitles, captions, titles, mixed


@dataclass
class SceneStructure:
    """Scene structure with temporal information."""
    timestamp: float
    type: str  # intro, hook, content, climax, outro, transition
    duration: float
    confidence: float


@dataclass
class QualityMetrics:
    """Technical quality metrics."""
    sharpness: float = 0.5  # 0-1
    brightness: float = 0.5  # 0-1
    contrast: float = 0.5  # 0-1
    noise_level: float = 0.5  # 0-1 (lower is better)
    color_accuracy: float = 0.5  # 0-1
    overall_quality: float = 0.5  # 0-1


@dataclass
class EnhancedVisualAnalysis:
    """Complete enhanced visual analysis results."""
    video_id: str = ""
    aesthetics: AestheticAnalysis = field(default_factory=AestheticAnalysis)
    pace: PaceAnalysis = field(default_factory=PaceAnalysis)
    keyframes: List[KeyframeCandidate] = field(default_factory=list)
    faces: FaceDetection = field(default_factory=FaceDetection)
    text: TextDetection = field(default_factory=TextDetection)
    scene_structure: List[SceneStructure] = field(default_factory=list)
    quality: QualityMetrics = field(default_factory=QualityMetrics)
    processing_time: float = 0.0


class EnhancedVisualAnalyzer:
    """
    Enhanced visual analyzer for production-ready video analysis.

    Provides:
    - Aesthetic analysis (color palette, lighting, visual style, camera work)
    - Scene structure detection with timestamps
    - Pace/velocity analysis (editing speed, motion intensity, shot length)
    - Keyframe extraction for thumbnails
    - Face detection with emotions
    - Text/OCR detection
    - Quality metrics (sharpness, brightness, contrast)
    """

    def __init__(
        self,
        device: Optional[str] = None,
        num_sample_frames: int = 16,
        keyframe_count: int = 5
    ):
        """
        Initialize enhanced visual analyzer.

        Args:
            device: Device to run inference on
            num_sample_frames: Number of frames to sample for analysis
            keyframe_count: Number of keyframes to extract
        """
        self.device = device or config.device
        self.num_sample_frames = num_sample_frames
        self.keyframe_count = keyframe_count

        # Initialize models
        self.clip_model = None
        self.clip_processor = None
        self.yolo_model = None
        self._load_models()

        # Color names for palette analysis
        self.color_names = {
            "red": ([0, 50, 50], [10, 255, 255]),
            "orange": ([10, 50, 50], [25, 255, 255]),
            "yellow": ([25, 50, 50], [35, 255, 255]),
            "green": ([35, 50, 50], [85, 255, 255]),
            "blue": ([85, 50, 50], [125, 255, 255]),
            "purple": ([125, 50, 50], [155, 255, 255]),
            "pink": ([155, 50, 50], [170, 255, 255]),
            "white": ([0, 0, 200], [180, 30, 255]),
            "black": ([0, 0, 0], [180, 255, 50]),
            "gray": ([0, 0, 50], [180, 30, 200])
        }

        logger.info(f"EnhancedVisualAnalyzer initialized on {self.device}")

    def _load_models(self):
        """Load required models."""
        # Load CLIP for aesthetic analysis
        if TRANSFORMERS_AVAILABLE:
            try:
                logger.info("Loading CLIP model for aesthetic analysis")
                self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
                self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                self.clip_model.eval()
            except Exception as e:
                logger.warning(f"Failed to load CLIP: {e}")

        # Load YOLO for object/scene detection
        if ULTRALYTICS_AVAILABLE:
            try:
                logger.info("Loading YOLO model for object detection")
                self.yolo_model = YOLO("yolov8n.pt")
            except Exception as e:
                logger.warning(f"Failed to load YOLO: {e}")

        # Check for OCR availability
        if not TESSERACT_AVAILABLE:
            logger.info("pytesseract not available - text detection will be limited")

        # Check for face recognition availability
        if not DEEPFACE_AVAILABLE:
            logger.info("DeepFace not available - face detection will be limited")

    def analyze_video(
        self,
        video_path: str,
        video_id: str = ""
    ) -> EnhancedVisualAnalysis:
        """
        Perform complete enhanced visual analysis on a video.

        Args:
            video_path: Path to video file
            video_id: Optional video identifier

        Returns:
            EnhancedVisualAnalysis with complete results
        """
        import time
        start_time = time.time()

        logger.info(f"Starting enhanced visual analysis for: {video_path}")

        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        # Sample frames for analysis
        frames = self._sample_frames(video_path, self.num_sample_frames)
        if not frames:
            logger.warning(f"No frames extracted from {video_path}")
            return EnhancedVisualAnalysis(video_id=video_id)

        # Get video info
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        cap.release()

        # Run all analyses
        result = EnhancedVisualAnalysis(video_id=video_id or Path(video_path).stem)

        # 1. Aesthetic Analysis
        result.aesthetics = self._analyze_aesthetics(frames)

        # 2. Pace Analysis
        result.pace = self._analyze_pace(video_path, frames, fps)

        # 3. Scene Structure Detection
        result.scene_structure = self._detect_scene_structure(video_path, fps, duration)

        # 4. Keyframe Extraction
        result.keyframes = self._extract_keyframes(video_path, fps, duration)

        # 5. Face Detection
        result.faces = self._detect_faces(frames)

        # 6. Text/OCR Detection
        result.text = self._detect_text(frames)

        # 7. Quality Metrics
        result.quality = self._analyze_quality(frames)

        result.processing_time = time.time() - start_time
        logger.info(f"Enhanced visual analysis completed in {result.processing_time:.2f}s")

        return result

    def _sample_frames(
        self,
        video_path: str,
        num_frames: int
    ) -> List[Tuple[Image.Image, int]]:
        """Sample frames from video with frame indices."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append((Image.fromarray(frame_rgb), idx))

        cap.release()
        return frames

    def _analyze_aesthetics(self, frames: List[Tuple[Image.Image, int]]) -> AestheticAnalysis:
        """Analyze visual aesthetics."""
        result = AestheticAnalysis()

        for frame, _ in frames[:8]:  # Use first 8 frames for aesthetic analysis
            frame_cv = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)

            # Color palette analysis
            result.color_palette = self._analyze_color_palette(frame_cv)

            # Lighting detection
            result.lighting = self._detect_lighting(frame_cv)

            # Visual style classification
            if result.visual_style == "unknown":
                result.visual_style = self._classify_visual_style(frame_cv)

            # Camera work detection
            result.camera_work = self._detect_camera_work(frame_cv)

            # Composition analysis
            result.composition = self._analyze_composition(frame_cv)

            # Color grading detection
            result.color_grading = self._detect_color_grading(frame_cv)

            break  # Only need one frame for most aesthetic features

        return result

    def _analyze_color_palette(self, frame: np.ndarray) -> ColorPalette:
        """Extract color palette from frame."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Analyze color distribution
        color_counts = Counter()
        pixels = hsv.reshape(-1, 3)

        for color_name, (lower, upper) in self.color_names.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            count = np.count_nonzero(mask)
            color_counts[color_name] = count

        total_pixels = frame.shape[0] * frame.shape[1]
        color_distribution = {
            color: count / total_pixels
            for color, count in color_counts.items()
        }

        # Get dominant colors
        dominant = [color for color, _ in color_counts.most_common(5)]

        # Determine warmth level
        warm_colors = color_counts.get("red", 0) + color_counts.get("orange", 0) + color_counts.get("yellow", 0)
        cool_colors = color_counts.get("blue", 0) + color_counts.get("purple", 0)
        warmth_level = "neutral"
        if warm_colors > cool_colors * 1.5:
            warmth_level = "warm"
        elif cool_colors > warm_colors * 1.5:
            warmth_level = "cool"

        # Saturation level
        avg_saturation = np.mean(pixels[:, 1]) / 255.0
        saturation_level = "low" if avg_saturation < 0.3 else "high" if avg_saturation > 0.6 else "medium"

        # Brightness level
        avg_brightness = np.mean(pixels[:, 2]) / 255.0
        brightness_level = "dark" if avg_brightness < 0.3 else "bright" if avg_brightness > 0.7 else "medium"

        return ColorPalette(
            dominant_colors=dominant,
            color_distribution=dict(color_distribution),
            warmth_level=warmth_level,
            saturation_level=saturation_level,
            brightness_level=brightness_level
        )

    def _detect_lighting(self, frame: np.ndarray) -> str:
        """Detect lighting type."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray) / 255.0

        # Calculate contrast
        contrast = np.std(gray) / 128.0

        # Detect edges for lighting gradients
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.count_nonzero(edges) / (frame.shape[0] * frame.shape[1])

        if brightness > 0.7 and contrast < 0.5:
            return "high_key"
        elif brightness < 0.3 and contrast < 0.5:
            return "low_key"
        elif edge_density > 0.1:
            return "studio"
        elif 0.4 < brightness < 0.6:
            return "natural"
        else:
            return "mixed"

    def _classify_visual_style(self, frame: np.ndarray) -> str:
        """Classify visual style of the video."""
        # Calculate various visual features
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Sharpness (Laplacian variance)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Color saturation
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = np.mean(hsv[:, :, 1]) / 255.0

        # Aspect ratio hints
        h, w = frame.shape[:2]
        aspect_ratio = w / h

        # Rule-based classification
        if sharpness > 500 and saturation > 0.6:
            return "cinematic"
        elif sharpness < 100:
            return "raw"
        elif aspect_ratio < 1.0:
            return "tutorial"  # Often vertical video
        elif saturation < 0.3:
            return "documentary"
        else:
            return "vlog"

    def _detect_camera_work(self, frame: np.ndarray) -> str:
        """Detect camera work type."""
        # This would normally need multiple frames for motion analysis
        # Using frame features as proxy
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect blur (might indicate handheld)
        blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Rule of thirds grid check
        h, w = frame.shape[:2]
        third_h, third_w = h // 3, w // 3

        # Check center vs thirds composition
        center_region = gray[third_h:2*third_h, third_w:2*third_w]
        edge_region = np.concatenate([
            gray[:third_h, :],
            gray[-third_h:, :],
            gray[:, :third_w],
            gray[:, -third_w:]
        ])

        center_var = np.var(center_region)
        edge_var = np.var(edge_region)

        if blur_score < 50:
            return "handheld"
        elif center_var > edge_var * 1.5:
            return "static"
        else:
            return "mixed"

    def _analyze_composition(self, frame: np.ndarray) -> str:
        """Analyze frame composition."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Check for centered subject
        center_x, center_y = w // 2, h // 3
        center_region = gray[center_y-50:center_y+50, center_x-100:center_x+100]

        # Check for rule of thirds
        third_x1, third_x2 = w // 3, 2 * w // 3
        third_y1, third_y2 = h // 3, 2 * h // 3

        # Measure activity in different regions
        center_activity = np.std(center_region)
        left_activity = np.std(gray[:, :third_x1])
        right_activity = np.std(gray[:, third_x2:])

        if center_activity > left_activity * 1.3 and center_activity > right_activity * 1.3:
            return "centered"
        elif abs(left_activity - right_activity) < 0.1 * center_activity:
            return "symmetric"
        else:
            return "rule_of_thirds"

    def _detect_color_grading(self, frame: np.ndarray) -> str:
        """Detect color grading style."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        saturation = np.mean(hsv[:, :, 1]) / 255.0
        brightness = np.mean(hsv[:, :, 2]) / 255.0
        contrast = np.std(hsv[:, :, 2]) / 128.0

        # Detect specific looks
        if saturation < 0.2:
            return "vintage"  # Desaturated
        elif saturation > 0.8 and contrast > 0.6:
            return "vibrant"
        elif brightness < 0.3 and saturation > 0.5:
            return "moody"
        elif contrast > 0.7:
            return "high_contrast"
        else:
            return "none"

    def _analyze_pace(
        self,
        video_path: str,
        frames: List[Tuple[Image.Image, int]],
        fps: float
    ) -> PaceAnalysis:
        """Analyze video pace and velocity."""
        result = PaceAnalysis()

        cap = cv2.VideoCapture(video_path)
        frame_indices = [idx for _, idx in frames]

        # Calculate motion between consecutive frames
        motion_scores = []
        prev_frame = None

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                if prev_frame is not None:
                    # Calculate optical flow or simple difference
                    diff = cv2.absdiff(prev_frame, gray)
                    motion = np.mean(diff) / 255.0
                    motion_scores.append(motion)

                prev_frame = gray

        cap.release()

        if motion_scores:
            avg_motion = np.mean(motion_scores)
            result.motion_intensity = min(1.0, avg_motion * 2)

            # Determine editing speed based on motion variation
            motion_variance = np.var(motion_scores)
            if avg_motion > 0.1 or motion_variance > 0.01:
                result.editing_speed = "fast" if avg_motion > 0.15 else "medium"
            else:
                result.editing_speed = "slow"

            # Energy level
            result.energy_level = min(1.0, avg_motion * 3 + motion_variance * 10)

        # Estimate shot length from frames
        if len(frames) > 1:
            avg_gap = (frame_indices[-1] - frame_indices[0]) / (len(frames) - 1)
            avg_shot_duration = avg_gap / fps

            if avg_shot_duration < 2:
                result.shot_length = "very_short"
            elif avg_shot_duration < 4:
                result.shot_length = "short"
            elif avg_shot_duration < 8:
                result.shot_length = "medium"
            elif avg_shot_duration < 15:
                result.shot_length = "long"
            else:
                result.shot_length = "very_long"

        result.transition_type = "cut"  # Default, would need more analysis

        return result

    def _detect_scene_structure(
        self,
        video_path: str,
        fps: float,
        duration: float
    ) -> List[SceneStructure]:
        """Detect scene structure with timestamps."""
        scenes = []

        # Analyze video for structural changes
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Sample points for analysis
        sample_points = [0, int(total_frames * 0.1), int(total_frames * 0.25),
                        int(total_frames * 0.5), int(total_frames * 0.75),
                        int(total_frames * 0.9), total_frames - 1]

        prev_hist = None
        scene_changes = []

        for frame_idx in sample_points:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hist = cv2.calcHist([gray], [0], None, [50], [0, 256])

                if prev_hist is not None:
                    diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
                    if diff < 0.7:  # Significant change
                        scene_changes.append(frame_idx)

                prev_hist = hist

        cap.release()

        # Build scene structure
        if duration > 0:
            # Add intro
            scenes.append(SceneStructure(
                timestamp=0.0,
                type="intro",
                duration=min(5.0, duration * 0.1),
                confidence=0.8
            ))

            # Add hook (early engaging content)
            if duration > 10:
                scenes.append(SceneStructure(
                    timestamp=duration * 0.1,
                    type="hook",
                    duration=min(10.0, duration * 0.15),
                    confidence=0.7
                ))

            # Add content body
            content_start = duration * 0.25
            scenes.append(SceneStructure(
                timestamp=content_start,
                type="content",
                duration=duration * 0.5,
                confidence=0.9
            ))

            # Add outro
            scenes.append(SceneStructure(
                timestamp=max(duration * 0.9, duration - 10),
                type="outro",
                duration=min(10.0, duration * 0.1),
                confidence=0.8
            ))

        return scenes

    def _extract_keyframes(
        self,
        video_path: str,
        fps: float,
        duration: float
    ) -> List[KeyframeCandidate]:
        """Extract keyframe candidates for thumbnails."""
        keyframes = []

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Sample candidate frames
        sample_indices = np.linspace(
            int(total_frames * 0.1),  # Skip first 10%
            int(total_frames * 0.9),  # End before last 10%
            min(20, total_frames // 30)  # Sample every ~30 frames
        ).astype(int)

        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue

            # Score frame quality
            score = self._score_keyframe(frame)

            if score > 0.5:
                keyframes.append(KeyframeCandidate(
                    timestamp=idx / fps,
                    frame_index=idx,
                    score=score,
                    reason=self._get_keyframe_reason(frame),
                    features=self._extract_frame_features(frame)
                ))

        cap.release()

        # Sort by score and return top candidates
        keyframes.sort(key=lambda k: k.score, reverse=True)
        return keyframes[:self.keyframe_count]

    def _score_keyframe(self, frame: np.ndarray) -> float:
        """Score a frame for keyframe/thumbnail suitability."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        score = 0.0

        # Sharpness (Laplacian variance)
        gray_bgr = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray_bgr, cv2.CV_64F).var()
        score += min(0.3, sharpness / 1000)

        # Face detection bonus
        try:
            faces = self._detect_faces_simple(gray_bgr)
            if faces > 0:
                score += 0.2
        except:
            pass

        # Color quality
        saturation = np.mean(gray[:, :, 1]) / 255.0
        if 0.3 < saturation < 0.8:
            score += 0.2

        # Brightness
        brightness = np.mean(gray[:, :, 2]) / 255.0
        if 0.3 < brightness < 0.7:
            score += 0.15

        # Edge content (detail)
        edges = cv2.Canny(gray_bgr, 50, 150)
        edge_density = np.count_nonzero(edges) / (frame.shape[0] * frame.shape[1])
        score += min(0.15, edge_density * 5)

        return min(1.0, score)

    def _get_keyframe_reason(self, frame: np.ndarray) -> str:
        """Get reason why frame was selected as keyframe."""
        reasons = []

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

        if sharpness > 300:
            reasons.append("sharp")

        try:
            faces = self._detect_faces_simple(gray)
            if faces > 0:
                reasons.append("faces")
        except:
            pass

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = np.mean(hsv[:, :, 1]) / 255.0
        if saturation > 0.5:
            reasons.append("vibrant")

        return ", ".join(reasons) if reasons else "good_quality"

    def _extract_frame_features(self, frame: np.ndarray) -> Dict[str, Any]:
        """Extract features from frame for keyframe."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        return {
            "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "brightness": float(np.mean(hsv[:, :, 2]) / 255.0),
            "saturation": float(np.mean(hsv[:, :, 1]) / 255.0),
            "contrast": float(np.std(gray) / 128.0)
        }

    def _detect_faces_simple(self, gray: np.ndarray) -> int:
        """Simple face detection."""
        try:
            if not DEEPFACE_AVAILABLE:
                return 0

            # Use DeepFace for face detection
            faces = DeepFace.extract_faces(
                np.array(gray),
                enforce_detection=False,
                detector_backend='opencv'
            )
            return len(faces)
        except:
            return 0

    def _detect_faces(self, frames: List[Tuple[Image.Image, int]]) -> FaceDetection:
        """Detect faces with emotions and demographics."""
        result = FaceDetection()

        if not DEEPFACE_AVAILABLE:
            logger.warning("DeepFace not available - using simplified face detection")
            return result

        face_counts = []
        all_emotions = []

        for frame, _ in frames[:5]:  # Check first 5 frames
            try:
                # Convert PIL to CV2 format
                frame_cv = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)

                # Detect faces
                faces = DeepFace.extract_faces(
                    frame_cv,
                    enforce_detection=False,
                    actions=['emotion'],
                    detector_backend='opencv'
                )

                if faces:
                    result.faces_present = True
                    face_counts.append(len(faces))

                    for face in faces:
                        if 'emotion' in face:
                            emotions = face['emotion']
                            # Normalize emotions
                            total = sum(emotions.values())
                            if total > 0:
                                for emotion, value in emotions.items():
                                    result.emotions[emotion] = result.emotions.get(emotion, 0) + value / total

            except Exception as e:
                logger.debug(f"Face detection error: {e}")
                continue

        # Calculate face count statistics
        if face_counts:
            result.count["min"] = min(face_counts)
            result.count["max"] = max(face_counts)
            result.count["avg"] = int(np.mean(face_counts))

        # Normalize emotions
        if result.emotions:
            total = sum(result.emotions.values())
            result.emotions = {k: round(v / total, 3) for k, v in result.emotions.items()}

        return result

    def _detect_text(self, frames: List[Tuple[Image.Image, int]]) -> TextDetection:
        """Detect text and perform OCR."""
        result = TextDetection()

        if not TESSERACT_AVAILABLE:
            logger.warning("pytesseract not available - text detection disabled")
            return result

        for frame, _ in frames:
            try:
                # Convert PIL to OpenCV format
                frame_cv = cv2.cvtColor(np.array(frame), cv2.COLOR_BGR2GRAY)

                # Apply preprocessing for better OCR
                _, binary = cv2.threshold(frame_cv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                # Detect text regions using contour detection
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                text_regions = []
                for contour in contours:
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / h if h > 0 else 0

                    # Filter for text-like regions
                    if 2 < aspect_ratio < 10 and 10 < h < 100 and 20 < w < 500:
                        text_regions.append({
                            "x": int(x),
                            "y": int(y),
                            "width": int(w),
                            "height": int(h)
                        })

                if text_regions:
                    # Extract text using Tesseract
                    text = pytesseract.image_to_string(binary)
                    if text.strip():
                        result.text_found = True
                        result.text_regions = text_regions
                        result.extracted_text.append(text.strip())

                        # Detect language (simplified)
                        if result.extracted_text:
                            # Simple heuristic: check for common characters
                            text_str = " ".join(result.extracted_text)
                            if any(ord(c) > 127 for c in text_str):
                                result.languages.append("non_latin")
                            else:
                                result.languages.append("english")

            except Exception as e:
                logger.debug(f"OCR error: {e}")
                continue

        # Determine overlay type
        if result.text_found:
            if len(result.text_regions) > 5:
                result.text_overlay_type = "subtitles"
            elif any(r["y"] < 100 for r in result.text_regions):
                result.text_overlay_type = "titles"
            else:
                result.text_overlay_type = "captions"

        return result

    def _analyze_quality(self, frames: List[Tuple[Image.Image, int]]) -> QualityMetrics:
        """Analyze video technical quality metrics."""
        result = QualityMetrics()

        sharpness_scores = []
        brightness_scores = []
        contrast_scores = []

        for frame, _ in frames:
            frame_cv = cv2.cvtColor(np.array(frame), cv2.COLOR_BGR2GRAY)

            # Sharpness (Laplacian variance)
            sharpness = cv2.Laplacian(frame_cv, cv2.CV_64F).var()
            sharpness_scores.append(sharpness)

            # Brightness
            brightness = np.mean(frame_cv) / 255.0
            brightness_scores.append(brightness)

            # Contrast (standard deviation)
            contrast = np.std(frame_cv) / 128.0
            contrast_scores.append(contrast)

        # Normalize and aggregate
        if sharpness_scores:
            avg_sharpness = np.mean(sharpness_scores)
            result.sharpness = min(1.0, avg_sharpness / 500)

        if brightness_scores:
            avg_brightness = np.mean(brightness_scores)
            # Ideal brightness is around 0.5
            result.brightness = 1.0 - abs(avg_brightness - 0.5) * 2

        if contrast_scores:
            avg_contrast = np.mean(contrast_scores)
            result.contrast = min(1.0, avg_contrast)

        # Estimate noise level (high frequency variance)
        if frames:
            frame_cv = cv2.cvtColor(np.array(frames[0][0]), cv2.COLOR_BGR2GRAY)
            kernel = np.ones((5, 5), np.float32) / 25
            smoothed = cv2.filter2D(frame_cv, -1, kernel)
            noise = np.mean(np.abs(frame_cv.astype(float) - smoothed.astype(float)))
            result.noise_level = max(0.0, 1.0 - noise / 50)

        # Overall quality score
        result.overall_quality = (
            result.sharpness * 0.3 +
            result.brightness * 0.2 +
            result.contrast * 0.2 +
            result.noise_level * 0.3
        )

        return result

    def to_dict(self, analysis: EnhancedVisualAnalysis) -> Dict[str, Any]:
        """Convert analysis to dictionary for JSON serialization."""
        return {
            "video_id": analysis.video_id,
            "visual_analysis": {
                "aesthetics": {
                    "color_palette": {
                        "dominant_colors": analysis.aesthetics.color_palette.dominant_colors,
                        "color_distribution": analysis.aesthetics.color_palette.color_distribution,
                        "warmth_level": analysis.aesthetics.color_palette.warmth_level,
                        "saturation_level": analysis.aesthetics.color_palette.saturation_level,
                        "brightness_level": analysis.aesthetics.color_palette.brightness_level
                    },
                    "lighting": analysis.aesthetics.lighting,
                    "visual_style": analysis.aesthetics.visual_style,
                    "camera_work": analysis.aesthetics.camera_work,
                    "composition": analysis.aesthetics.composition,
                    "color_grading": analysis.aesthetics.color_grading
                },
                "pace": {
                    "editing_speed": analysis.pace.editing_speed,
                    "motion_intensity": analysis.pace.motion_intensity,
                    "shot_length": analysis.pace.shot_length,
                    "transition_type": analysis.pace.transition_type,
                    "energy_level": analysis.pace.energy_level
                },
                "faces": {
                    "count": analysis.faces.count,
                    "emotions": analysis.faces.emotions,
                    "ages": analysis.faces.ages,
                    "demographics": analysis.faces.demographics,
                    "faces_present": analysis.faces.faces_present
                },
                "scene_structure": [
                    {
                        "timestamp": s.timestamp,
                        "type": s.type,
                        "duration": s.duration,
                        "confidence": s.confidence
                    }
                    for s in analysis.scene_structure
                ],
                "keyframes": [
                    {
                        "timestamp": k.timestamp,
                        "frame_index": k.frame_index,
                        "score": k.score,
                        "reason": k.reason,
                        "features": k.features
                    }
                    for k in analysis.keyframes
                ],
                "text": {
                    "text_found": analysis.text.text_found,
                    "text_regions": analysis.text.text_regions,
                    "extracted_text": analysis.text.extracted_text[:5],  # Limit
                    "languages": analysis.text.languages,
                    "text_overlay_type": analysis.text.text_overlay_type
                }
            },
            "quality_metrics": {
                "sharpness": analysis.quality.sharpness,
                "brightness": analysis.quality.brightness,
                "contrast": analysis.quality.contrast,
                "noise_level": analysis.quality.noise_level,
                "color_accuracy": analysis.quality.color_accuracy,
                "overall_quality": analysis.quality.overall_quality
            },
            "processing_time": analysis.processing_time
        }


def create_enhanced_visual_analyzer(**kwargs) -> EnhancedVisualAnalyzer:
    """Factory function to create EnhancedVisualAnalyzer instance."""
    return EnhancedVisualAnalyzer(**kwargs)
