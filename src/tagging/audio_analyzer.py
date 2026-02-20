"""Audio analysis for speech-to-text and audio classification."""
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import tempfile
import subprocess
import os
from time import perf_counter

try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

try:
    from faster_whisper import WhisperModel
    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    FASTER_WHISPER_AVAILABLE = False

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
    _whisper_cache: Dict[Tuple[str, str], Optional[Any]] = {}
    _faster_whisper_cache: Dict[Tuple[str, str, str, int], Optional[Any]] = {}


    def __init__(
        self,
        whisper_model_size: str = "base",
        device: Optional[str] = None,
        transcription_backend: Optional[str] = None,
        faster_whisper_model_size: Optional[str] = None,
        faster_whisper_compute_type: Optional[str] = None,
        faster_whisper_cpu_threads: Optional[int] = None,
    ):
        """
        Initialize audio tagger.

        Args:
            whisper_model_size: Whisper model size (tiny, base, small, medium, large)
            device: Device to run inference on
        """
        self.device = device or config.device
        self.whisper_model_size = whisper_model_size or config.whisper_model_size
        self.faster_whisper_model_size = (
            faster_whisper_model_size or config.faster_whisper_model_size or self.whisper_model_size
        )
        self.whisper_model = None
        self.faster_whisper_model = None
        self.transcription_backend = (
            transcription_backend or config.transcription_backend or "auto"
        ).strip().lower()
        self.faster_whisper_compute_type = (
            faster_whisper_compute_type or config.faster_whisper_compute_type
        )
        self.faster_whisper_cpu_threads = (
            faster_whisper_cpu_threads or config.faster_whisper_cpu_threads
        )
        self._resolved_transcription_backend = "none"
        self._spacy_nlp = None
        self._spacy_load_attempted = False
        self._groq_keyword_analyzer = None
        self.audio_feature_max_duration_seconds = max(
            0, int(getattr(config, "audio_feature_max_duration_seconds", 20))
        )

        self._init_transcription_model()

    def _init_transcription_model(self) -> None:
        """Initialize transcription model with fast backend preference."""
        use_faster = self.transcription_backend in {"auto", "faster-whisper", "faster_whisper"}
        use_whisper = self.transcription_backend in {"auto", "whisper"}

        if use_faster and FASTER_WHISPER_AVAILABLE:
            device = "cuda" if str(self.device).startswith("cuda") else "cpu"
            cache_key = (
                self.faster_whisper_model_size,
                device,
                self.faster_whisper_compute_type,
                int(self.faster_whisper_cpu_threads),
            )
            if cache_key in self._faster_whisper_cache:
                self.faster_whisper_model = self._faster_whisper_cache[cache_key]
            else:
                try:
                    logger.info(
                        "Loading faster-whisper model: %s (device=%s, compute_type=%s)",
                        self.faster_whisper_model_size,
                        device,
                        self.faster_whisper_compute_type,
                    )
                    self.faster_whisper_model = WhisperModel(
                        self.faster_whisper_model_size,
                        device=device,
                        compute_type=self.faster_whisper_compute_type,
                        cpu_threads=int(self.faster_whisper_cpu_threads),
                    )
                    self._faster_whisper_cache[cache_key] = self.faster_whisper_model
                    self._resolved_transcription_backend = "faster-whisper"
                    logger.info("faster-whisper model loaded successfully")
                except Exception as e:
                    logger.warning(f"Failed to load faster-whisper model: {e}")
                    self._faster_whisper_cache[cache_key] = None
        elif self.transcription_backend in {"faster-whisper", "faster_whisper"}:
            logger.warning("faster-whisper requested but package is unavailable")

        if self.faster_whisper_model is not None:
            self._resolved_transcription_backend = "faster-whisper"

        if self.faster_whisper_model is None and use_whisper and WHISPER_AVAILABLE:
            cache_key = (self.whisper_model_size, self.device)
            if cache_key in self._whisper_cache:
                self.whisper_model = self._whisper_cache[cache_key]
            else:
                try:
                    logger.info(f"Loading Whisper model: {self.whisper_model_size}")
                    self.whisper_model = whisper.load_model(self.whisper_model_size)
                    self._whisper_cache[cache_key] = self.whisper_model
                    logger.info("Whisper model loaded successfully")
                except Exception as e:
                    logger.error(f"Failed to load Whisper model: {e}")
                    self._whisper_cache[cache_key] = None

        if self.whisper_model is not None and self._resolved_transcription_backend == "none":
            self._resolved_transcription_backend = "whisper"

        if self.faster_whisper_model is None and self.whisper_model is None:
            logger.warning(
                "No transcription backend available (faster-whisper=%s, whisper=%s).",
                FASTER_WHISPER_AVAILABLE,
                WHISPER_AVAILABLE,
            )

    @staticmethod
    def _empty_transcript() -> Dict[str, Any]:
        """Return an empty transcript payload."""
        return {
            "text": "",
            "language": "unknown",
            "segments": [],
            "duration": 0.0,
        }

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
            ]
            if config.audio_max_duration_seconds > 0:
                cmd.extend(["-t", str(config.audio_max_duration_seconds)])
            cmd.extend(["-y", audio_path])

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

    def _transcribe_audio_file(
        self,
        audio_path: str,
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """Transcribe an already extracted audio file."""
        if self.faster_whisper_model is not None:
            result = self._transcribe_audio_file_faster(audio_path, language=language)
            if result["text"] or self.whisper_model is None:
                return result

        if self.whisper_model is not None:
            return self._transcribe_audio_file_whisper(audio_path, language=language)

        return self._empty_transcript()

    def _transcribe_audio_file_whisper(
        self,
        audio_path: str,
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """Transcribe with openai-whisper."""
        if self.whisper_model is None:
            return self._empty_transcript()

        try:
            options = {
                "task": "transcribe",
                "fp16": False,
                "temperature": 0.0,
                "best_of": 1,
                "beam_size": 1,
            }
            if language:
                options["language"] = language

            result = self.whisper_model.transcribe(audio_path, **options)
            segments = result.get("segments") or []
            return {
                "text": result.get("text", ""),
                "language": result.get("language", "unknown"),
                "segments": segments,
                "duration": segments[-1].get("end", 0.0) if segments else 0.0
            }
        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}")
            return self._empty_transcript()

    def _transcribe_audio_file_faster(
        self,
        audio_path: str,
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """Transcribe with faster-whisper."""
        if self.faster_whisper_model is None:
            return self._empty_transcript()

        try:
            segments_iter, info = self.faster_whisper_model.transcribe(
                audio_path,
                language=language,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            segments_raw = list(segments_iter)
            segments = [
                {
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": seg.text.strip(),
                }
                for seg in segments_raw
            ]
            text = " ".join(seg["text"] for seg in segments if seg["text"]).strip()
            language_code = language or getattr(info, "language", "unknown")
            duration = float(segments[-1]["end"]) if segments else 0.0
            return {
                "text": text,
                "language": language_code or "unknown",
                "segments": segments,
                "duration": duration,
            }
        except Exception as e:
            logger.error(f"faster-whisper transcription failed: {e}")
            return self._empty_transcript()

    def transcribe(
        self,
        video_path: str,
        language: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Transcribe speech in video using Whisper.

        Args:
            video_path: Path to video file
            language: Language code (e.g., 'en', 'es'). None for auto-detect.

        Returns:
            Dictionary with transcript and metadata
        """
        if self.whisper_model is None and self.faster_whisper_model is None:
            return self._empty_transcript()

        audio_path = self.extract_audio(video_path)
        if audio_path is None:
            return self._empty_transcript()

        try:
            return self._transcribe_audio_file(audio_path, language=language)
        finally:
            # Clean up temp file
            try:
                os.remove(audio_path)
            except Exception:
                pass

    def analyze_audio_features(
        self,
        video_path: str,
        audio_path: Optional[str] = None
    ) -> Dict[str, float]:
        """
        Analyze audio features using librosa.

        Args:
            video_path: Path to video file

        Returns:
            Dictionary of audio features
        """
        if not LIBROSA_AVAILABLE:
            return self._dummy_audio_features()

        cleanup_audio = False
        if audio_path is None:
            audio_path = self.extract_audio(video_path)
            cleanup_audio = True
        if audio_path is None:
            return self._dummy_audio_features()

        try:
            # Load audio
            duration = None
            if self.audio_feature_max_duration_seconds > 0:
                duration = float(self.audio_feature_max_duration_seconds)
            y, sr = librosa.load(audio_path, sr=16000, duration=duration)
            if y.size == 0:
                return self._dummy_audio_features()

            # Fast, numpy-only features to avoid first-run librosa JIT overhead.
            sample = y[: min(y.shape[0], 65536)]
            signal_energy = float(np.mean(np.square(sample)))
            zero_crossings = np.count_nonzero(np.diff(np.signbit(sample)))
            zero_crossing_rate = float(zero_crossings / max(1, sample.shape[0] - 1))

            spectrum = np.abs(np.fft.rfft(sample))
            freqs = np.fft.rfftfreq(sample.shape[0], d=1.0 / sr)
            spectral_sum = float(np.sum(spectrum))
            if spectral_sum > 0:
                spectral_centroid = float(np.sum(freqs * spectrum) / spectral_sum)
                cumulative = np.cumsum(spectrum)
                rolloff_idx = int(np.searchsorted(cumulative, 0.85 * cumulative[-1]))
                rolloff_idx = min(rolloff_idx, freqs.shape[0] - 1)
                spectral_rolloff = float(freqs[rolloff_idx])
            else:
                spectral_centroid = 2000.0
                spectral_rolloff = 4000.0

            tempo = 120.0
            if getattr(config, "enable_audio_tempo_estimation", False):
                tempo = float(min(180.0, max(60.0, zero_crossing_rate * sr * 0.6)))

            features = {
                "tempo": tempo,
                "spectral_centroid": spectral_centroid,
                "spectral_rolloff": spectral_rolloff,
                "zero_crossing_rate": zero_crossing_rate,
                "energy": signal_energy,
                "mfcc_mean": float(np.mean(sample)),
                "duration": len(y) / sr
            }

            if cleanup_audio:
                # Clean up only files created in this method.
                try:
                    os.remove(audio_path)
                except Exception:
                    pass

            return features

        except Exception as e:
            logger.error(f"Audio feature extraction failed: {e}")
            return self._dummy_audio_features()

    def classify_audio_type(
        self,
        video_path: str,
        features: Optional[Dict[str, float]] = None
    ) -> Dict[str, any]:
        """
        Classify audio type (speech, music, noise, etc.).

        Args:
            video_path: Path to video file

        Returns:
            Dictionary with audio type classification
        """
        features = features or self.analyze_audio_features(video_path)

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

    def detect_mood_from_audio(
        self,
        video_path: str,
        features: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        """
        Detect mood from audio features.

        Args:
            video_path: Path to video file

        Returns:
            Dictionary with mood scores
        """
        features = features or self.analyze_audio_features(video_path)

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
            "features": {},
            "timings": {
                "extract_s": 0.0,
                "transcribe_s": 0.0,
                "features_s": 0.0,
                "classify_s": 0.0
            }
        }

        extract_started = perf_counter()
        audio_path = self.extract_audio(video_path)
        result["timings"]["extract_s"] = round(perf_counter() - extract_started, 3)
        if audio_path is None:
            result["features"] = self._dummy_audio_features()
            classify_started = perf_counter()
            audio_type = self.classify_audio_type(video_path, features=result["features"])
            result["audio_type"] = audio_type["type"]
            result["audio_moods"] = self.detect_mood_from_audio(video_path, features=result["features"])
            result["timings"]["classify_s"] = round(perf_counter() - classify_started, 3)
            return result

        try:
            transcribe_started = perf_counter()
            transcript_data = self._transcribe_audio_file(audio_path)
            result["timings"]["transcribe_s"] = round(perf_counter() - transcribe_started, 3)
            result["transcript"] = transcript_data["text"]
            result["language"] = transcript_data["language"]

            features_started = perf_counter()
            features = self.analyze_audio_features(video_path, audio_path=audio_path)
            result["timings"]["features_s"] = round(perf_counter() - features_started, 3)
            result["features"] = features

            classify_started = perf_counter()
            audio_type = self.classify_audio_type(video_path, features=features)
            result["audio_type"] = audio_type["type"]
            result["audio_moods"] = self.detect_mood_from_audio(video_path, features=features)
            result["timings"]["classify_s"] = round(perf_counter() - classify_started, 3)
        finally:
            try:
                os.remove(audio_path)
            except Exception:
                pass

        return result

    def _get_spacy_nlp(self):
        """Load spaCy model once and reuse it across videos."""
        if self._spacy_nlp is not None:
            return self._spacy_nlp

        if self._spacy_load_attempted:
            return None

        self._spacy_load_attempted = True

        try:
            import spacy
        except ImportError:
            return None

        try:
            self._spacy_nlp = spacy.load("en_core_web_sm")
            return self._spacy_nlp
        except OSError:
            logger.info("Downloading spaCy model: en_core_web_sm")
            try:
                spacy.cli.download("en_core_web_sm", False)
                self._spacy_nlp = spacy.load("en_core_web_sm")
                return self._spacy_nlp
            except Exception as e:
                logger.error(f"spaCy model download failed: {e}")
                return None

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

    def extract_keywords(
        self,
        transcript: str,
        max_keywords: int = 10,
        use_llm: bool = True
    ) -> List[str]:
        """
        Extract keywords from transcript using Groq LLM or spaCy fallback.

        Priority:
        1. Groq LLM (fast, intelligent, multi-language)
        2. spaCy (local, NLP-based)
        3. Simple frequency (original fallback)

        Args:
            transcript: Text transcript
            max_keywords: Maximum keywords to return
            use_llm: Whether to try Groq first (default: True)

        Returns:
            List of keywords
        """
        if use_llm:
            try:
                from .groq_analyzer import GroqTextAnalyzer

                if self._groq_keyword_analyzer is None:
                    self._groq_keyword_analyzer = GroqTextAnalyzer(api_key=config.groq_api_key)

                if self._groq_keyword_analyzer.client:
                    keywords = self._groq_keyword_analyzer.extract_keywords_sync(
                        transcript,
                        max_keywords
                    )
                    if keywords:
                        logger.info(f"Extracted {len(keywords)} keywords using Groq")
                        return keywords
            except Exception as e:
                logger.warning(f"Groq keyword extraction failed: {e}, falling back to spaCy")

        # Fallback to spaCy
        return self._extract_keywords_spacy(transcript, max_keywords)

    def _extract_keywords_spacy(self, text: str, max_keywords: int = 10) -> List[str]:
        """Extract keywords using spaCy NLP (local fallback)."""
        from collections import Counter

        try:
            nlp = self._get_spacy_nlp()
            if nlp is None:
                raise ImportError("spaCy model unavailable")

            doc = nlp(text)
            keywords = []

            # Extract named entities
            for ent in doc.ents:
                if ent.label_ in ['PERSON', 'ORG', 'GPE', 'PRODUCT', 'EVENT']:
                    keywords.append(ent.text.lower())

            # Extract noun chunks and important tokens
            for chunk in doc.noun_chunks:
                if len(chunk.root.text) > 3:
                    keywords.append(chunk.root.text.lower())

            for token in doc:
                if token.pos_ in ['NOUN', 'PROPN', 'ADJ'] and not token.is_stop:
                    if len(token.text) > 3:
                        keywords.append(token.text.lower())

            # Count and return top
            counter = Counter(keywords)
            stopwords = {'this', 'that', 'with', 'from', 'they', 'have', 'been',
                         'just', 'like', 'more', 'what', 'when', 'where', 'there'}
            filtered = [kw for kw, _ in counter.most_common(max_keywords * 2)
                        if kw not in stopwords]
            return filtered[:max_keywords]

        except ImportError:
            logger.info("spaCy not installed, using simple frequency extraction")
        except Exception as e:
            logger.error(f"spaCy keyword extraction failed: {e}")

        # Final fallback to original simple method
        import re
        words = re.findall(r'\b[a-z]{3,}\b', text.lower())
        stopwords = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can',
                     'had', 'her', 'was', 'one', 'our', 'out', 'has', 'have', 'been'}
        words = [w for w in words if w not in stopwords]
        counter = Counter(words)
        return [w for w, _ in counter.most_common(max_keywords)]


def create_audio_tagger(**kwargs) -> AudioTagger:
    """Factory function to create AudioTagger instance."""
    return AudioTagger(**kwargs)
