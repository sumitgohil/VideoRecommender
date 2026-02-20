"""Tests for object detection functionality."""
import pytest
import numpy as np
from PIL import Image
from src.tagging.visual_analyzer import VisualTagger, ObjectDetector


def test_object_detector_init():
    """Test YOLO detector initialization."""
    detector = ObjectDetector(model_size="nano")
    # Model may not be available if ultralytics is not installed
    assert detector is not None
    assert detector.coco_classes is not None
    assert len(detector.coco_classes) == 80


def test_extract_objects_from_frames():
    """Test extracting objects from frame list."""
    tagger = VisualTagger(enable_object_detection=True)
    frames = [
        Image.fromarray(np.random.randint(0, 255, (640, 480, 3), dtype=np.uint8))
        for _ in range(2)
    ]
    objects = tagger.extract_objects(frames)
    assert isinstance(objects, list)


def test_extract_objects_return_details():
    """Test object detection with detailed results."""
    tagger = VisualTagger(enable_object_detection=True)
    frames = [
        Image.fromarray(np.random.randint(0, 255, (640, 480, 3), dtype=np.uint8))
    ]
    result = tagger.extract_objects(frames, return_details=True)
    assert isinstance(result, dict)
    assert "objects" in result
    assert "object_counts" in result
    assert "total_detections" in result


def test_object_detection_disabled():
    """Test behavior when object detection is disabled."""
    tagger = VisualTagger(enable_object_detection=False)
    frames = [Image.new('RGB', (100, 100))]
    objects = tagger.extract_objects(frames)
    assert objects == []


def test_object_detector_model_sizes():
    """Test different model size configurations."""
    for size in ['nano', 'small', 'medium']:
        detector = ObjectDetector(model_size=size)
        assert detector is not None
        assert detector.model_sizes is not None


def test_object_detector_confidence_threshold():
    """Test confidence threshold configuration."""
    detector = ObjectDetector(confidence_threshold=0.5)
    assert detector.confidence_threshold == 0.5


def test_detect_empty_frames():
    """Test object detection with empty frame list."""
    tagger = VisualTagger(enable_object_detection=True)
    result = tagger.extract_objects([], return_details=True)
    assert isinstance(result, dict)
    assert result.get("total_detections", 0) == 0
