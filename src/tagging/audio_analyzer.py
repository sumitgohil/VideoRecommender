"""Audio analysis for speech-to-text and audio classification."""
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import tempfile
import subprocess
import os

try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class AudioTagger:
    """
    Analyze audio for speech-to-text, music detection, and mood classification.
    """

    def __init__(
        self,
        whisper_model_size: str = "base",
        device: Optional[str] = None
    ):
        """
        Initialize audio tagger.

        Args:
            whisper_model_size: Whisper model size (tiny, base, small, medium, large)
            device: Device to run inference on
        """
        self.device = device or config.device
        self.whisper_model_size = whisper_model_size
        self.whisper_model = None

        if WHISPER_AVAILABLE:
            try:
                logger.info(f"Loading Whisper model: {whisper_model_size}")
                self.whisper_model = whisper.load_model(whisper_model_size)
                logger.info("Whisper model loaded successfully")
            except Exception as e:
                logger.error(f"Failed to load Whisper model: {e}")
        else:
            logger.warning("Whisper not installed. Speech-to-text will be unavailable.")

    def extract_audio(self, video_path: str) -> Optional[str]:
        """
        Extract audio from video file.

        Args:
            video_path: Path to video file

        Returns:
            Path to extracted audio file (temp file)
        """
        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        temp_dir = tempfile.gettempdir()
        audio_path = os.path.join(temp_dir, f"audio_{os.path.basename(video_path)}.wav")

        try:
            # Use ffmpeg to extract audio
            cmd = [
                "ffmpeg", "-i", video_path,
                "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1",
                "-y", audio_path
            ]

            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60
            )

            if result.returncode == 0 and Path(audio_path).exists():
                logger.debug(f"Extracted audio to: {audio_path}")
                return audio_path
            else:
                logger.error(f"ffmpeg failed: {result.stderr.decode()}")
                return None

        except subprocess.TimeoutExpired:
            logger.error("Audio extraction timed out")
            return None
        except FileNotFoundError:
            logger.warning("ffmpeg not found. Audio extraction unavailable.")
            return None
        except Exception as e:
            logger.error(f"Audio extraction failed: {e}")
            return None

    def transcribe(
        self,
        video_path: str,
        language: Optional[str] = None
    ) -> Dict[str, any]:
        """
        Transcribe speech in video using Whisper.

        Args:
            video_path: Path to video file
            language: Language code (e.g., 'en', 'es'). None for auto-detect.

        Returns:
            Dictionary with transcript and metadata
        """
        if self.whisper_model is None:
            return {
                "text": "",
                "language": "unknown",
                "segments": [],
                "duration": 0.0
            }

        audio_path = self.extract_audio(video_path)
        if audio_path is None:
            return {
                "text": "",
                "language": "unknown",
                "segments": [],
                "duration": 0.0
            }

        try:
            options = {
                "task": "transcribe",
                "fp16": False
            }

            if language:
                options["language"] = language

            result = self.whisper_model.transcribe(audio_path, **options)

            # Clean up temp file
            try:
                os.remove(audio_path)
            except:
                pass

            return {
                "text": result.get("text", ""),
                "language": result.get("language", "unknown"),
                "segments": result.get("segments", []),
                "duration": result.get("segments", [{}])[-1].get("end", 0.0) if result.get("segments") else 0.0
            }

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return {
                "text": "",
                "language": "unknown",
                "segments": [],
                "duration": 0.0
            }

    def analyze_audio_features(self, video_path: str) -> Dict[str, float]:
        """
        Analyze audio features using librosa.

        Args:
            video_path: Path to video file

        Returns:
            Dictionary of audio features
        """
        if not LIBROSA_AVAILABLE:
            return self._dummy_audio_features()

        audio_path = self.extract_audio(video_path)
        if audio_path is None:
            return self._dummy_audio_features()

        try:
            # Load audio
            y, sr = librosa.load(audio_path, sr=22050)

            features = {
                "tempo": librosa.beat.tempo(y=y, sr=sr)[0],
                "spectral_centroid": float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))),
                "spectral_rolloff": float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))),
                "zero_crossing_rate": float(np.mean(librosa.feature.zero_crossing_rate(y))),
                "energy": float(np.mean(y**2)),
                "mfcc_mean": float(np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13))),
                "duration": len(y) / sr
            }

            # Clean up
            try:
                os.remove(audio_path)
            except:
                pass

            return features

        except Exception as e:
            logger.error(f"Audio feature extraction failed: {e}")
            return self._dummy_audio_features()

    def classify_audio_type(self, video_path: str) -> Dict[str, any]:
        """
        Classify audio type (speech, music, noise, etc.).

        Args:
            video_path: Path to video file

        Returns:
            Dictionary with audio type classification
        """
        features = self.analyze_audio_features(video_path)

        # Simple heuristic classification
        result = {
            "type": "unknown",
            "confidence": 0.0,
            "features": features
        }

        # High zero crossing rate and energy = speech
        if features["zero_crossing_rate"] > 0.1 and features["energy"] > 0.001:
            result["type"] = "speech"
            result["confidence"] = 0.7

        # High spectral centroid and rhythmic = music
        elif features["spectral_centroid"] > 2000 and features["tempo"] > 60:
            result["type"] = "music"
            result["confidence"] = 0.7

        # Low energy = ambient/quiet
        elif features["energy"] < 0.0001:
            result["type"] = "quiet"
            result["confidence"] = 0.6

        else:
            result["type"] = "mixed"
            result["confidence"] = 0.5

        return result

    def detect_mood_from_audio(self, video_path: str) -> Dict[str, float]:
        """
        Detect mood from audio features.

        Args:
            video_path: Path to video file

        Returns:
            Dictionary with mood scores
        """
        features = self.analyze_audio_features(video_path)

        moods = {
            "energetic": 0.0,
            "calm": 0.0,
            "happy": 0.0,
            "emotional": 0.0,
            "dramatic": 0.0
        }

        # Energy-based mood classification
        if features["energy"] > 0.01:
            moods["energetic"] = min(1.0, features["energy"] * 50)
            moods["happy"] = min(1.0, features["energy"] * 30)
        else:
            moods["calm"] = 0.7
            moods["emotional"] = 0.5

        # Tempo-based
        if features["tempo"] > 120:
            moods["energetic"] = max(moods["energetic"], 0.8)
        elif features["tempo"] < 80:
            moods["calm"] = max(moods["calm"], 0.8)

        # Spectral features
        if features["spectral_centroid"] > 3000:
            moods["happy"] = max(moods["happy"], 0.7)

        return moods

    def analyze(self, video_path: str) -> Dict[str, any]:
        """
        Full audio analysis pipeline.

        Args:
            video_path: Path to video file

        Returns:
            Complete audio analysis results
        """
        result = {
            "transcript": "",
            "language": "unknown",
            "audio_type": "unknown",
            "audio_moods": {},
            "features": {}
        }

        # Transcribe
        transcript_data = self.transcribe(video_path)
        result["transcript"] = transcript_data["text"]
        result["language"] = transcript_data["language"]

        # Audio type classification
        audio_type = self.classify_audio_type(video_path)
        result["audio_type"] = audio_type["type"]

        # Mood detection
        result["audio_moods"] = self.detect_mood_from_audio(video_path)

        # Audio features
        result["features"] = audio_type["features"]

        return result

    def _dummy_audio_features(self) -> Dict[str, float]:
        """Return dummy audio features when analysis fails."""
        return {
            "tempo": 120.0,
            "spectral_centroid": 2000.0,
            "spectral_rolloff": 4000.0,
            "zero_crossing_rate": 0.1,
            "energy": 0.001,
            "mfcc_mean": -10.0,
            "duration": 10.0
        }

    def extract_keywords(self, transcript: str, max_keywords: int = 10) -> List[str]:
        """
        Extract keywords from transcript (simple frequency-based).

        Args:
            transcript: Text transcript
            max_keywords: Maximum number of keywords to return

        Returns:
            List of keywords
        """
        # Simple word frequency extraction
        # TODO: Use NLP library for better keyword extraction
        import re
        from collections import Counter

        # Clean and tokenize
        words = re.findall(r'\b[a-z]{3,}\b', transcript.lower())

        # Remove common words
        stopwords = {
            'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can',
            'had', 'her', 'was', 'one', 'our', 'out', 'has', 'have', 'been'
        }

        words = [w for w in words if w not in stopwords]

        # Count and return top
        counter = Counter(words)
        return [w for w, _ in counter.most_common(max_keywords)]


def create_audio_tagger(**kwargs) -> AudioTagger:
    """Factory function to create AudioTagger instance."""
    return AudioTagger(**kwargs)
