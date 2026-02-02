"""Visual analysis using CLIP for video tagging."""
from pathlib import Path
from typing import List, Dict, Tuple, Optional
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

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: Optional[str] = None
    ):
        """
        Initialize visual tagger with CLIP model.

        Args:
            model_name: HuggingFace model name
            device: Device to run inference on
        """
        self.device = device or config.device

        if not TRANSFORMERS_AVAILABLE:
            logger.warning("transformers not installed. Visual tagging will be limited.")
            self.model = None
            self.processor = None
        else:
            try:
                logger.info(f"Loading CLIP model: {model_name}")
                self.model = CLIPModel.from_pretrained(model_name).to(self.device)
                self.processor = CLIPProcessor.from_pretrained(model_name)
                self.model.eval()
                logger.info("CLIP model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load CLIP model: {e}")
                self.model = None
                self.processor = None

        # Prompts for classification
        self.genre_prompts = config.genre_prompts
        self.mood_prompts = config.mood_prompts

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

            # Average across frames and normalize
            embedding = image_features.mean(dim=0).cpu().numpy()
            embedding = embedding / np.linalg.norm(embedding)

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

    def extract_objects(self, frames: List[Image.Image]) -> List[str]:
        """
        Extract common objects from frames (placeholder for object detection).

        Args:
            frames: List of PIL Images

        Returns:
            List of detected object labels
        """
        # TODO: Integrate YOLO or similar object detection
        # For now, return empty list
        return []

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


def create_visual_tagger(**kwargs) -> VisualTagger:
    """Factory function to create VisualTagger instance."""
    return VisualTagger(**kwargs)
