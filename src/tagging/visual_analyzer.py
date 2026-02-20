"""Visual analysis using CLIP for video tagging."""
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union, Any
import numpy as np
from PIL import Image
import cv2
import torch

try:
    from transformers import CLIPProcessor, CLIPModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class VisualTagger:
    """
    Analyze video frames using CLIP for genre and mood classification.
    """

    _clip_cache: Dict[Tuple[str, str], Tuple[Optional[Any], Optional[Any]]] = {}
    _detector_cache: Dict[Tuple[str, str, float], Optional["ObjectDetector"]] = {}

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: Optional[str] = None,
        enable_object_detection: bool = True,
        yolo_model_size: str = "nano"
    ):
        """
        Initialize visual tagger with CLIP model.

        Args:
            model_name: HuggingFace model name
            device: Device to run inference on
            enable_object_detection: Whether to enable YOLO object detection
            yolo_model_size: YOLO model size (nano, small, medium)
        """
        self.device = device or config.device
        self.enable_object_detection = enable_object_detection

        if not TRANSFORMERS_AVAILABLE:
            logger.warning("transformers not installed. Visual tagging will be limited.")
            self.model = None
            self.processor = None
        else:
            cache_key = (model_name, self.device)
            cached = self._clip_cache.get(cache_key)
            if cached:
                self.model, self.processor = cached
            else:
                try:
                    logger.info(f"Loading CLIP model: {model_name}")
                    self.model = CLIPModel.from_pretrained(model_name).to(self.device)
                    self.processor = CLIPProcessor.from_pretrained(model_name)
                    self.model.eval()
                    self._clip_cache[cache_key] = (self.model, self.processor)
                    logger.info("CLIP model loaded successfully")
                except Exception as e:
                    logger.error(f"Failed to load CLIP model: {e}")
                    self.model = None
                    self.processor = None

        # Prompts for classification
        self.genre_prompts = config.genre_prompts
        self.mood_prompts = config.mood_prompts

        # Initialize object detector
        self.object_detector = None
        if enable_object_detection:
            detector_key = (yolo_model_size, self.device, float(config.yolo_confidence_threshold))
            cached_detector = self._detector_cache.get(detector_key)
            if detector_key in self._detector_cache:
                self.object_detector = cached_detector
            else:
                try:
                    self.object_detector = ObjectDetector(
                        model_size=yolo_model_size,
                        confidence_threshold=float(config.yolo_confidence_threshold),
                        device=self.device
                    )
                    self._detector_cache[detector_key] = self.object_detector
                    logger.info("Object detection enabled")
                except Exception as e:
                    logger.warning(f"Object detection not available: {e}")
                    self._detector_cache[detector_key] = None

    def sample_frames(
        self,
        video_path: str,
        num_frames: int = 8,
        mode: str = "uniform"
    ) -> List[Image.Image]:
        """
        Sample frames from video for analysis.

        Args:
            video_path: Path to video file
            num_frames: Number of frames to extract
            mode: Sampling strategy ('uniform', 'keyframe', 'adaptive')

        Returns:
            List of PIL Images
        """
        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        try:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)

            if total_frames == 0:
                logger.warning(f"Video has no frames: {video_path}")
                return []

            # Sample frame indices
            if mode == "uniform":
                indices = self._uniform_indices(total_frames, num_frames)
            elif mode == "keyframe":
                indices = self._keyframe_indices(cap, num_frames)
            elif mode == "adaptive":
                indices = self._adaptive_indices(cap, num_frames)
            else:
                indices = self._uniform_indices(total_frames, num_frames)

            frames = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(Image.fromarray(frame_rgb))

            logger.debug(f"Sampled {len(frames)} frames from {video_path}")
            return frames

        finally:
            cap.release()

    def _uniform_indices(self, total_frames: int, num_frames: int) -> np.ndarray:
        """Uniformly distributed frame indices."""
        if total_frames <= num_frames:
            return np.arange(total_frames)
        return np.linspace(0, total_frames - 1, num_frames, dtype=int)

    def _keyframe_indices(
        self,
        cap: cv2.VideoCapture,
        num_frames: int
    ) -> np.ndarray:
        """Extract keyframes based on scene changes."""
        # Simple scene detection using frame differences
        frames = []
        prev_frame = None
        threshold = 30.0

        while len(frames) < num_frames:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if prev_frame is not None:
                diff = cv2.absdiff(prev_frame, gray)
                mean_diff = np.mean(diff)

                if mean_diff > threshold:
                    frames.append(int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)

            prev_frame = gray

        if not frames:
            return self._uniform_indices(
                int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                num_frames
            )

        return np.array(frames[:num_frames])

    def _adaptive_indices(
        self,
        cap: cv2.VideoCapture,
        num_frames: int
    ) -> np.ndarray:
        """Adaptive sampling combining keyframes and uniform."""
        try:
            keyframes = self._keyframe_indices(cap, num_frames // 2)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            if len(keyframes) >= num_frames:
                return keyframes[:num_frames]

            # Add uniform frames to fill
            remaining = num_frames - len(keyframes)
            uniform_frames = self._uniform_indices(total_frames, remaining)

            combined = np.concatenate([keyframes, uniform_frames])
            np.random.shuffle(combined)

            return combined[:num_frames]
        except Exception:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            return self._uniform_indices(total_frames, num_frames)

    def classify_frames(
        self,
        frames: List[Image.Image]
    ) -> Dict[str, Dict[str, float]]:
        """
        Classify frames using CLIP zero-shot classification.

        Args:
            frames: List of PIL Images

        Returns:
            Dictionary with 'genres' and 'moods' keys
        """
        if not frames:
            return {"genres": {}, "moods": {}}

        if self.model is None or self.processor is None:
            logger.warning("CLIP model not available, returning random scores")
            return self._dummy_classification()

        results = {"genres": {}, "moods": {}}

        try:
            for category, prompts in [
                ("genres", self.genre_prompts),
                ("moods", self.mood_prompts)
            ]:
                inputs = self.processor(
                    text=prompts,
                    images=frames,
                    return_tensors="pt",
                    padding=True
                ).to(self.device)

                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits_per_image = outputs.logits_per_image
                    probs = logits_per_image.softmax(dim=-1)

                # Average probabilities across frames
                avg_probs = probs.mean(dim=0).cpu().numpy()

                for prompt, prob in zip(prompts, avg_probs):
                    # Remove " video" suffix for cleaner tags
                    tag = prompt.replace(" video", "").replace(" ", "_")
                    results[category][tag] = float(prob)

            logger.debug(f"Classified frames: {len(results['genres'])} genres, "
                        f"{len(results['moods'])} moods")

        except Exception as e:
            logger.error(f"Classification failed: {e}")
            return self._dummy_classification()

        return results

    def get_embedding(
        self,
        video_path: str,
        num_frames: int = 4
    ) -> np.ndarray:
        """
        Get video embedding for similarity search.

        Args:
            video_path: Path to video file
            num_frames: Number of frames to use for embedding

        Returns:
            Embedding vector (512D for CLIP ViT-B/32)
        """
        frames = self.sample_frames(video_path, num_frames=num_frames)

        if not frames or self.model is None:
            # Return random embedding
            return np.random.randn(512)

        try:
            inputs = self.processor(
                images=frames,
                return_tensors="pt",
                padding=True
            ).to(self.device)

            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                # transformers version differences: sometimes we receive a tensor,
                # sometimes an output object carrying `image_embeds`.
                if not isinstance(image_features, torch.Tensor):
                    if hasattr(image_features, "image_embeds"):
                        image_features = image_features.image_embeds
                    elif hasattr(image_features, "last_hidden_state"):
                        image_features = image_features.last_hidden_state

            # Average across frames and normalize
            embedding = image_features.mean(dim=0).cpu().numpy()
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            return embedding

        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            return np.random.randn(512)

    def _dummy_classification(self) -> Dict[str, Dict[str, float]]:
        """Return dummy classification when model is unavailable."""
        return {
            "genres": {g: np.random.rand() for g in ["entertainment", "comedy", "music"]},
            "moods": {m: np.random.rand() for m in ["happy", "funny", "exciting"]}
        }

    def detect_scenes(self, video_path: str, threshold: float = 30.0) -> List[int]:
        """
        Detect scene changes in video.

        Args:
            video_path: Path to video file
            threshold: Difference threshold for scene change

        Returns:
            List of frame indices where scenes change
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return []

        scene_changes = []
        prev_frame = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)

            if prev_frame is not None:
                diff = cv2.absdiff(prev_frame, gray)
                mean_diff = np.mean(diff)

                if mean_diff > threshold:
                    frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                    scene_changes.append(frame_idx)

            prev_frame = gray

        cap.release()
        return scene_changes

    def extract_objects(
        self,
        frames: List[Image.Image],
        return_details: bool = False
    ) -> Union[List[str], Dict[str, any]]:
        """
        Extract common objects from frames using YOLO.

        Args:
            frames: List of PIL Images
            return_details: If True, return detailed dict

        Returns:
            List of object labels or detailed dict
        """
        if self.object_detector is None:
            return [] if not return_details else {}

        try:
            result = self.object_detector.detect_frames(frames)
            return result if return_details else result["objects"]
        except Exception as e:
            logger.error(f"Object detection failed: {e}")
            return [] if not return_details else {}

    def get_video_duration(self, video_path: str) -> float:
        """Get video duration in seconds."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0.0

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        if fps > 0:
            return frame_count / fps
        return 0.0

    def get_frame_rate(self, video_path: str) -> float:
        """Get video frame rate."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return 0.0

        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        return fps

    def get_video_info(self, video_path: str) -> Dict[str, any]:
        """Get comprehensive video information."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {}

        info = {
            "path": video_path,
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "duration": 0.0
        }

        if info["fps"] > 0:
            info["duration"] = info["frame_count"] / info["fps"]

        cap.release()
        return info


class ObjectDetector:
    """Object detection using YOLOv8 for video content analysis."""

    def __init__(
        self,
        model_size: str = "yolov8n.pt",
        confidence_threshold: float = 0.3,
        device: Optional[str] = None
    ):
        """
        Initialize YOLO object detector.

        Args:
            model_size: yolov8n.pt (nano), yolov8s.pt (small), yolov8m.pt (medium)
            confidence_threshold: Minimum confidence for detections
            device: Device to run on ('cpu', 'cuda', 'mps')
        """
        self.confidence_threshold = confidence_threshold
        self.device = device or config.device

        self.model_sizes = {
            'nano': 'yolov8n.pt',
            'small': 'yolov8s.pt',
            'medium': 'yolov8m.pt',
            'large': 'yolov8l.pt',
            'xlarge': 'yolov8x.pt'
        }

        self.coco_classes = {
            0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane',
            5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light',
            10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench',
            14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow',
            20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack',
            25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee',
            30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat',
            35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket',
            39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife',
            44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich',
            49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza',
            54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant',
            59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop',
            64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave',
            69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book',
            74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier',
            79: 'toothbrush'
        }

        self.model = None
        self._load_model(model_size)

    def _load_model(self, model_size: str):
        """Load YOLO model, downloading if necessary."""
        try:
            from ultralytics import YOLO

            if model_size in self.model_sizes:
                model_path = self.model_sizes[model_size]
            else:
                model_path = model_size

            logger.info(f"Loading YOLO model: {model_path}")
            self.model = YOLO(model_path)
            logger.info("YOLO model loaded successfully")

        except ImportError:
            logger.error("ultralytics not installed. Run: pip install ultralytics")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")

    def detect_frames(
        self,
        frames: List[Image.Image]
    ) -> Dict[str, any]:
        """
        Detect objects in frames.

        Args:
            frames: List of PIL Images

        Returns:
            Dict with object labels, counts, and details
        """
        if self.model is None:
            return {"objects": [], "object_counts": {}, "total_detections": 0}

        all_detections = []
        object_counts = {}

        for frame in frames:
            results = self.model(
                frame,
                conf=self.confidence_threshold,
                verbose=False
            )

            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        cls_id = int(box.cls[0])
                        conf = float(box.conf[0])
                        label = self.coco_classes.get(cls_id, f"class_{cls_id}")

                        object_counts[label] = object_counts.get(label, 0) + 1
                        all_detections.append({
                            "label": label,
                            "confidence": conf
                        })

        return {
            "objects": list(object_counts.keys()),
            "object_counts": object_counts,
            "total_detections": len(all_detections)
        }


def create_visual_tagger(**kwargs) -> VisualTagger:
    """Factory function to create VisualTagger instance."""
    return VisualTagger(**kwargs)
