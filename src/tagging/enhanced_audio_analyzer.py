"""Enhanced audio analysis with music, effects, quality, voice, and segmentation."""
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from collections import Counter
import numpy as np
import tempfile
import os
import subprocess

try:
    import librosa
    import librosa.display
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

try:
    from pydub import AudioSegment
    from pydub.silence import detect_nonsilent
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class MusicAnalysis:
    """Music analysis results."""
    has_music: bool = False
    music_ratio: float = 0.0  # 0-1, proportion of audio that's music
    genre: str = "unknown"  # pop, rock, electronic, classical, hip_hop, etc.
    tempo_bpm: float = 0.0
    key: str = "unknown"  # C, D, E, etc.
    mode: str = "unknown"  # major, minor
    energy: float = 0.5  # 0-1
    danceability: float = 0.5  # 0-1
    acousticness: float = 0.5  # 0-1
    instrumentalness: float = 0.5  # 0-1
    valence: float = 0.5  # 0-1 (positiveness)
    instruments: List[str] = field(default_factory=list)
    music_segments: List[Dict[str, float]] = field(default_factory=list)  # timestamps


@dataclass
class SoundEffect:
    """Detected sound effect with timestamp."""
    timestamp: float
    duration: float
    effect_type: str  # laugh, applause, explosion, etc.
    confidence: float


@dataclass
class AudioQuality:
    """Audio quality metrics."""
    clarity: float = 0.5  # 0-1
    volume_consistency: float = 0.5  # 0-1
    noise_level: float = 0.5  # 0-1 (lower is better)
    dynamic_range: float = 0.5  # 0-1
    frequency_balance: float = 0.5  # 0-1
    overall_quality: float = 0.5  # 0-1


@dataclass
class VoiceAnalysis:
    """Voice analysis results."""
    has_speech: bool = False
    speech_ratio: float = 0.0  # 0-1
    speaker_count: Dict[str, int] = field(default_factory=lambda: {"min": 0, "max": 0, "avg": 0})
    language: str = "unknown"
    languages_detected: List[str] = field(default_factory=list)
    speaking_rate: float = 0.0  # words per minute
    emotions: Dict[str, float] = field(default_factory=dict)
    speaker_demographics: Dict[str, float] = field(default_factory=dict)
    speech_segments: List[Dict[str, float]] = field(default_factory=list)


@dataclass
class AudioSegment:
    """Audio segment with classification."""
    start_time: float
    end_time: float
    duration: float
    segment_type: str  # speech, music, silence, sound_effect, mixed
    confidence: float
    features: Dict[str, float] = field(default_factory=dict)


@dataclass
class EnhancedAudioAnalysis:
    """Complete enhanced audio analysis results."""
    video_id: str = ""
    music: MusicAnalysis = field(default_factory=MusicAnalysis)
    sound_effects: List[SoundEffect] = field(default_factory=list)
    quality: AudioQuality = field(default_factory=AudioQuality)
    voice: VoiceAnalysis = field(default_factory=VoiceAnalysis)
    segments: List[AudioSegment] = field(default_factory=list)
    features: Dict[str, float] = field(default_factory=dict)
    processing_time: float = 0.0


class EnhancedAudioAnalyzer:
    """
    Enhanced audio analyzer for production-ready video audio analysis.

    Provides:
    - Music analysis (genre, tempo, key, instruments, energy, danceability)
    - Sound effects detection with timestamps
    - Audio quality assessment (clarity, volume consistency, noise)
    - Voice analysis (speaker count, emotion, speaking rate)
    - Audio segmentation (speech vs music vs silence)
    """

    def __init__(
        self,
        whisper_model_size: str = "base",
        sample_rate: int = 22050,
        hop_length: int = 512
    ):
        """
        Initialize enhanced audio analyzer.

        Args:
            whisper_model_size: Whisper model size
            sample_rate: Audio sample rate for analysis
            hop_length: STFT hop length
        """
        self.sample_rate = sample_rate
        self.hop_length = hop_length

        # Load Whisper for speech analysis
        self.whisper_model = None
        if WHISPER_AVAILABLE:
            try:
                logger.info(f"Loading Whisper model: {whisper_model_size}")
                self.whisper_model = whisper.load_model(whisper_model_size)
                logger.info("Whisper model loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load Whisper: {e}")

        # Check for librosa
        if not LIBROSA_AVAILABLE:
            logger.warning("librosa not available - audio analysis will be limited")

        # Check for pydub
        if not PYDUB_AVAILABLE:
            logger.warning("pydub not available - audio segmentation will be limited")

        # Sound effect patterns
        self.sound_effect_patterns = {
            "laugh": r"\b(?:haha|lol|lmao|laughter|laugh|giggle|chuckle)\b",
            "applause": r"\b(?:clap|applause|bravo|encore)\b",
            "cheer": r"\b(?:woo|yeah|yay|cheer|awesome)\b",
            "boo": r"\b(?:boo|hiss|booing)\b",
            "explosion": r"\b(?:boom|explosion|blast|bang)\b",
            "siren": r"\b(?:siren|alarm|emergency)\b",
            "doorbell": r"\b(?:doorbell|dingdong)\b",
            "phone_ring": r"\b(?:ringing|phone|call)\b"
        }

        # Genre classification patterns
        self.genre_patterns = {
            "pop": ["upbeat", "catchy", "mainstream"],
            "rock": ["guitar", "drums", "heavy"],
            "electronic": ["synth", "electronic", "beat", "edm"],
            "hip_hop": ["rap", "hip-hop", "beat"],
            "classical": ["orchestra", "symphony", "classical"],
            "jazz": ["jazz", "smooth", "improvis"],
            "country": ["country", "acoustic", "folk"],
            "rnb": ["r&b", "rhythm", "blues", "soul"]
        }

        logger.info("EnhancedAudioAnalyzer initialized")

    def analyze_video(
        self,
        video_path: str,
        video_id: str = ""
    ) -> EnhancedAudioAnalysis:
        """
        Perform complete enhanced audio analysis on a video.

        Args:
            video_path: Path to video file
            video_id: Optional video identifier

        Returns:
            EnhancedAudioAnalysis with complete results
        """
        import time
        start_time = time.time()

        logger.info(f"Starting enhanced audio analysis for: {video_path}")

        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        result = EnhancedAudioAnalysis(video_id=video_id or Path(video_path).stem)

        # Extract audio
        audio_path = self.extract_audio(video_path)
        if not audio_path:
            logger.warning(f"Failed to extract audio from {video_path}")
            return result

        try:
            # Load audio for analysis
            if LIBROSA_AVAILABLE:
                y, sr = librosa.load(audio_path, sr=self.sample_rate)
                duration = len(y) / sr
            else:
                y, sr, duration = None, self.sample_rate, 0

            # 1. Music Analysis
            result.music = self._analyze_music(audio_path, y, sr) if LIBROSA_AVAILABLE else MusicAnalysis()

            # 2. Audio Segmentation
            result.segments = self._segment_audio(audio_path, y, sr, duration) if LIBROSA_AVAILABLE else []

            # 3. Sound Effects Detection
            result.sound_effects = self._detect_sound_effects(audio_path, y, sr, duration)

            # 4. Audio Quality
            result.quality = self._analyze_quality(y) if LIBROSA_AVAILABLE else AudioQuality()

            # 5. Voice Analysis
            result.voice = self._analyze_voice(audio_path, duration)

            # Extract general audio features
            if LIBROSA_AVAILABLE:
                result.features = self._extract_audio_features(y, sr)

            result.processing_time = time.time() - start_time
            logger.info(f"Enhanced audio analysis completed in {result.processing_time:.2f}s")

        except Exception as e:
            logger.error(f"Audio analysis failed: {e}")

        finally:
            # Clean up temp file
            try:
                os.remove(audio_path)
            except:
                pass

        return result

    def extract_audio(self, video_path: str) -> Optional[str]:
        """Extract audio from video file."""
        temp_dir = tempfile.gettempdir()
        audio_path = os.path.join(temp_dir, f"audio_{os.path.basename(video_path)}.wav")

        try:
            cmd = [
                "ffmpeg", "-i", video_path,
                "-vn", "-acodec", "pcm_s16le",
                "-ar", str(self.sample_rate),
                "-ac", "1", "-y", audio_path
            ]

            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=120
            )

            if result.returncode == 0 and Path(audio_path).exists():
                return audio_path

        except subprocess.TimeoutExpired:
            logger.error("Audio extraction timed out")
        except FileNotFoundError:
            logger.warning("ffmpeg not found")

        return None

    def _analyze_music(
        self,
        audio_path: str,
        y: Optional[np.ndarray],
        sr: int
    ) -> MusicAnalysis:
        """Analyze music content in audio."""
        result = MusicAnalysis()

        if y is None:
            return result

        try:
            # Detect tempo and beat
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
            result.tempo_bpm = float(tempo)

            # Detect key
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            key_idx = np.argmax(np.mean(chroma, axis=1))
            keys = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
            result.key = keys[key_idx]

            # Detect major/minor mode
            y_harmonic, y_percussive = librosa.effects.hpss(y)
            result.mode = "major" if np.mean(y_harmonic) > np.mean(y_percussive) else "minor"

            # Extract features for genre classification
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
            zero_crossing_rate = librosa.feature.zero_crossing_rate(y)[0]

            # Classify genre based on features
            result.genre = self._classify_genre(
                tempo, np.mean(spectral_centroids), np.mean(mfcc)
            )

            # Energy (based on RMS)
            rms = librosa.feature.rms(y=y)[0]
            result.energy = float(np.mean(rms))

            # Danceability (based on tempo and rhythmic consistency)
            beat_consistency = np.std(beats) if len(beats) > 0 else 0
            result.danceability = float(min(1.0, (tempo / 180) * (1 - beat_consistency)))

            # Acousticness (inverse of spectral centroid)
            result.acousticness = float(max(0.0, 1.0 - np.mean(spectral_centroids) / 5000))

            # Instrumentalness (based on harmonic content)
            result.instrumentalness = float(np.mean(y_harmonic) / (np.mean(y_harmonic) + np.mean(y_percussive) + 1e-6))

            # Valence (positiveness - based on tempo and major key)
            result.valence = float(min(1.0, (tempo / 150) * (1.2 if result.mode == "major" else 0.8)))

            # Detect instruments (simplified)
            result.instruments = self._detect_instruments(y, sr, tempo)

            # Detect music segments
            result.music_segments = self._detect_music_segments(y, sr)

            # Calculate music ratio
            if result.music_segments:
                total_music_time = sum(s["duration"] for s in result.music_segments)
                result.music_ratio = min(1.0, total_music_time / (len(y) / sr))

            result.has_music = result.music_ratio > 0.1

        except Exception as e:
            logger.error(f"Music analysis failed: {e}")

        return result

    def _classify_genre(self, tempo: float, spectral_centroid: float, mfcc_mean: float) -> str:
        """Classify music genre from features."""
        # Simplified rule-based genre classification
        if tempo > 140 and spectral_centroid > 3000:
            return "electronic"
        elif tempo > 120 and spectral_centroid > 2500:
            return "pop"
        elif spectral_centroid < 2000:
            return "rock" if tempo > 100 else "classical"
        elif tempo < 100:
            return "hip_hop" if mfcc_mean < 0 else "rnb"
        else:
            return "unknown"

    def _detect_instruments(self, y: np.ndarray, sr: int, tempo: float) -> List[str]:
        """Detect likely instruments in audio."""
        instruments = []

        # Separate harmonic and percussive components
        y_harmonic, y_percussive = librosa.effects.hpss(y)

        # Detect drums (high percussive content)
        if np.mean(np.abs(y_percussive)) > np.mean(np.abs(y_harmonic)) * 0.5:
            instruments.append("drums")

        # Detect bass (low frequency harmonic content)
        y_low = librosa.effects.low_pass_filter(y_harmonic, 200)
        if np.mean(np.abs(y_low)) > 0.01:
            instruments.append("bass")

        # Detect guitar/strings (mid frequency harmonic)
        y_mid = librosa.effects.band_pass_filter(y_harmonic, 200, 2000)
        if np.mean(np.abs(y_mid)) > 0.02:
            if tempo > 120:
                instruments.append("guitar")
            else:
                instruments.append("strings")

        # Detect vocals (high frequency content)
        y_high = librosa.effects.high_pass_filter(y_harmonic, 2000)
        if np.mean(np.abs(y_high)) > 0.005:
            instruments.append("vocals")

        return instruments if instruments else ["unknown"]

    def _detect_music_segments(self, y: np.ndarray, sr: int) -> List[Dict[str, float]]:
        """Detect segments with music."""
        segments = []

        try:
            # Use beat tracking to find music segments
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr)

            if len(beats) > 0:
                # Convert beat frames to time
                beat_times = librosa.frames_to_time(beats, sr=sr)

                # Group consecutive beats into segments
                if len(beat_times) > 1:
                    current_start = beat_times[0]
                    prev_time = beat_times[0]

                    for time in beat_times[1:]:
                        if time - prev_time > 2.0:  # Gap > 2 seconds
                            segments.append({
                                "start_time": float(current_start),
                                "end_time": float(prev_time),
                                "duration": float(prev_time - current_start)
                            })
                            current_start = time
                        prev_time = time

                    # Add final segment
                    if current_start < beat_times[-1]:
                        segments.append({
                            "start_time": float(current_start),
                            "end_time": float(beat_times[-1]),
                            "duration": float(beat_times[-1] - current_start)
                        })

        except Exception as e:
            logger.debug(f"Music segment detection failed: {e}")

        return segments

    def _segment_audio(
        self,
        audio_path: str,
        y: Optional[np.ndarray],
        sr: int,
        duration: float
    ) -> List[AudioSegment]:
        """Segment audio by type (speech, music, silence, etc.)."""
        segments = []

        if y is None or duration == 0:
            return segments

        try:
            # Compute features for segmentation
            rms = librosa.feature.rms(y=y)[0]
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            zero_crossing_rate = librosa.feature.zero_crossing_rate(y)[0]

            # Convert frame times to seconds
            frame_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr)

            # Simple energy-based segmentation
            threshold = np.mean(rms) * 0.3
            is_silent = rms < threshold

            # Find segment boundaries
            silent_changes = np.diff(is_silent.astype(int))
            segment_starts = np.where(silent_changes == 1)[0]
            segment_ends = np.where(silent_changes == -1)[0]

            # Build segments
            for i, start_idx in enumerate(segment_starts):
                end_idx = segment_ends[i] if i < len(segment_ends) else len(rms) - 1

                start_time = max(0, frame_times[start_idx])
                end_time = min(duration, frame_times[end_idx])

                # Determine segment type
                segment_rms = np.mean(rms[start_idx:end_idx])
                segment_centroid = np.mean(spectral_centroid[start_idx:end_idx])
                segment_zcr = np.mean(zero_crossing_rate[start_idx:end_idx])

                seg_type = "unknown"
                confidence = 0.5

                if segment_rms < threshold:
                    seg_type = "silence"
                    confidence = 0.9
                elif segment_zcr > 0.15:
                    seg_type = "speech"
                    confidence = 0.7
                elif segment_centroid > 3000:
                    seg_type = "music"
                    confidence = 0.7
                elif segment_rms > np.mean(rms) * 1.5:
                    seg_type = "sound_effect"
                    confidence = 0.6
                else:
                    seg_type = "mixed"

                segments.append(AudioSegment(
                    start_time=start_time,
                    end_time=end_time,
                    duration=end_time - start_time,
                    segment_type=seg_type,
                    confidence=confidence,
                    features={
                        "rms": float(segment_rms),
                        "spectral_centroid": float(segment_centroid),
                        "zero_crossing_rate": float(segment_zcr)
                    }
                ))

        except Exception as e:
            logger.error(f"Audio segmentation failed: {e}")

        return segments

    def _detect_sound_effects(
        self,
        audio_path: str,
        y: Optional[np.ndarray],
        sr: int,
        duration: float
    ) -> List[SoundEffect]:
        """Detect common sound effects with timestamps."""
        effects = []

        if y is None:
            return effects

        # Use transcript from Whisper if available for sound detection
        if self.whisper_model:
            try:
                result = self.whisper_model.transcribe(
                    audio_path,
                    word_timestamps=True,
                    fp16=False
                )

                # Look for sound words in transcript
                for segment in result.get("segments", []):
                    text = segment.get("text", "").lower()

                    for effect_type, pattern in self.sound_effect_patterns.items():
                        import re
                        if re.search(pattern, text):
                            start = segment.get("start", 0)
                            end = segment.get("end", start + 1)
                            effects.append(SoundEffect(
                                timestamp=start,
                                duration=end - start,
                                effect_type=effect_type,
                                confidence=0.7
                            ))

            except Exception as e:
                logger.debug(f"Sound effect detection from transcript failed: {e}")

        # Audio-based detection for common effects
        try:
            rms = librosa.feature.rms(y=y)[0]
            frame_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr)

            # Detect sudden loud bursts (explosions, impacts)
            rms_diff = np.diff(rms)
            burst_indices = np.where(rms_diff > np.mean(rms_diff) + 2 * np.std(rms_diff))[0]

            for idx in burst_indices[:5]:  # Limit to 5
                if 0 <= idx < len(frame_times):
                    effects.append(SoundEffect(
                        timestamp=float(frame_times[idx]),
                        duration=0.5,
                        effect_type="impact",
                        confidence=0.6
                    ))

        except Exception as e:
            logger.debug(f"Audio-based sound effect detection failed: {e}")

        return effects

    def _analyze_quality(self, y: Optional[np.ndarray]) -> AudioQuality:
        """Analyze audio quality metrics."""
        result = AudioQuality()

        if y is None:
            return result

        try:
            # RMS energy
            rms = librosa.feature.rms(y=y)[0]

            # Clarity (based on harmonic content)
            y_harmonic, y_percussive = librosa.effects.hpss(y)
            result.clarity = float(min(1.0, np.mean(np.abs(y_harmonic)) * 100))

            # Volume consistency (inverse of RMS variance)
            rms_variance = np.var(rms)
            result.volume_consistency = float(max(0.0, 1.0 - rms_variance * 10))

            # Noise level (high frequency content minus harmonics)
            spectral_flatness = librosa.feature.spectral_flatness(y=y)[0]
            result.noise_level = float(np.mean(spectral_flatness))

            # Dynamic range
            result.dynamic_range = float(min(1.0, (np.max(rms) - np.min(rms)) * 5))

            # Frequency balance (spectral centroid distribution)
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=self.sample_rate)[0]
            cent_mean = np.mean(spectral_centroids)
            # Ideal is around 2000-3000 Hz
            result.frequency_balance = float(1.0 - abs(cent_mean - 2500) / 5000)

            # Overall quality
            result.overall_quality = (
                result.clarity * 0.25 +
                result.volume_consistency * 0.2 +
                (1 - result.noise_level) * 0.25 +
                result.dynamic_range * 0.15 +
                result.frequency_balance * 0.15
            )

        except Exception as e:
            logger.error(f"Audio quality analysis failed: {e}")

        return result

    def _analyze_voice(self, audio_path: str, duration: float) -> VoiceAnalysis:
        """Analyze voice/speech content."""
        result = VoiceAnalysis()

        if not self.whisper_model:
            return result

        try:
            # Transcribe with word-level timestamps
            transcription = self.whisper_model.transcribe(
                audio_path,
                word_timestamps=True,
                fp16=False
            )

            result.language = transcription.get("language", "unknown")
            result.languages_detected = [result.language] if result.language != "unknown" else []

            # Analyze segments
            segments = transcription.get("segments", [])
            if not segments:
                return result

            result.has_speech = True

            # Calculate speech ratio
            total_speech_time = sum(s.get("end", 0) - s.get("start", 0) for s in segments)
            result.speech_ratio = min(1.0, total_speech_time / duration) if duration > 0 else 0

            # Store speech segments
            result.speech_segments = [
                {
                    "start_time": float(s.get("start", 0)),
                    "end_time": float(s.get("end", 0)),
                    "duration": float(s.get("end", 0) - s.get("start", 0))
                }
                for s in segments
            ]

            # Calculate speaking rate (words per minute)
            total_words = len(transcription.get("text", "").split())
            if duration > 0:
                result.speaking_rate = total_words / (duration / 60)

            # Estimate speaker count (simplified - based on pause patterns)
            pause_threshold = 2.0  # seconds
            speaker_changes = 0
            for i in range(1, len(segments)):
                if segments[i].get("start", 0) - segments[i-1].get("end", 0) > pause_threshold:
                    speaker_changes += 1

            result.speaker_count = {
                "min": 1,
                "max": min(10, speaker_changes + 1),
                "avg": min(5, max(1, speaker_changes // 2 + 1))
            }

            # Detect emotions from text (simplified)
            emotions = self._detect_emotions_from_text(transcription.get("text", ""))
            result.emotions = emotions

        except Exception as e:
            logger.error(f"Voice analysis failed: {e}")

        return result

    def _detect_emotions_from_text(self, text: str) -> Dict[str, float]:
        """Detect emotions from transcript text."""
        emotions = {
            "joy": 0.0,
            "sadness": 0.0,
            "anger": 0.0,
            "surprise": 0.0,
            "neutral": 1.0
        }

        text_lower = text.lower()

        # Simple keyword-based emotion detection
        joy_keywords = ["happy", "great", "awesome", "love", "excited", "laugh"]
        sadness_keywords = ["sad", "sorry", "cry", "depressed", "unhappy"]
        anger_keywords = ["angry", "mad", "hate", "frustrating", "annoying"]
        surprise_keywords = ["wow", "omg", "shocking", "unbelievable", "surprised"]

        for word in joy_keywords:
            if word in text_lower:
                emotions["joy"] += 0.2

        for word in sadness_keywords:
            if word in text_lower:
                emotions["sadness"] += 0.2

        for word in anger_keywords:
            if word in text_lower:
                emotions["anger"] += 0.2

        for word in surprise_keywords:
            if word in text_lower:
                emotions["surprise"] += 0.2

        # Normalize
        total = sum(emotions.values())
        if total > 0:
            emotions = {k: round(v / total, 3) for k, v in emotions.items()}

        return emotions

    def _extract_audio_features(self, y: np.ndarray, sr: int) -> Dict[str, float]:
        """Extract general audio features."""
        features = {}

        try:
            # Tempo
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            features["tempo"] = float(tempo)

            # Spectral features
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            features["spectral_centroid_mean"] = float(np.mean(spectral_centroid))
            features["spectral_centroid_std"] = float(np.std(spectral_centroid))

            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
            features["spectral_rolloff_mean"] = float(np.mean(spectral_rolloff))

            # Rhythm features
            features["zero_crossing_rate_mean"] = float(np.mean(librosa.feature.zero_crossing_rate(y)[0]))

            # Energy
            features["rms_mean"] = float(np.mean(librosa.feature.rms(y=y)[0]))
            features["rms_std"] = float(np.std(librosa.feature.rms(y=y)[0]))

            # MFCC
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            features["mfcc_mean"] = float(np.mean(mfcc))

            # Chroma
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            features["chroma_mean"] = float(np.mean(chroma))

            # Duration
            features["duration"] = float(len(y) / sr)

        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")

        return features

    def to_dict(self, analysis: EnhancedAudioAnalysis) -> Dict[str, Any]:
        """Convert analysis to dictionary for JSON serialization."""
        return {
            "video_id": analysis.video_id,
            "audio_analysis": {
                "music": {
                    "has_music": analysis.music.has_music,
                    "music_ratio": analysis.music.music_ratio,
                    "genre": analysis.music.genre,
                    "tempo_bpm": analysis.music.tempo_bpm,
                    "key": analysis.music.key,
                    "mode": analysis.music.mode,
                    "energy": analysis.music.energy,
                    "danceability": analysis.music.danceability,
                    "acousticness": analysis.music.acousticness,
                    "instrumentalness": analysis.music.instrumentalness,
                    "valence": analysis.music.valence,
                    "instruments": analysis.music.instruments,
                    "music_segments": analysis.music.music_segments
                },
                "sound_effects": [
                    {
                        "timestamp": e.timestamp,
                        "duration": e.duration,
                        "type": e.effect_type,
                        "confidence": e.confidence
                    }
                    for e in analysis.sound_effects
                ],
                "quality": {
                    "clarity": analysis.quality.clarity,
                    "volume_consistency": analysis.quality.volume_consistency,
                    "noise_level": analysis.quality.noise_level,
                    "dynamic_range": analysis.quality.dynamic_range,
                    "frequency_balance": analysis.quality.frequency_balance,
                    "overall_quality": analysis.quality.overall_quality
                },
                "voice": {
                    "has_speech": analysis.voice.has_speech,
                    "speech_ratio": analysis.voice.speech_ratio,
                    "speaker_count": analysis.voice.speaker_count,
                    "language": analysis.voice.language,
                    "languages_detected": analysis.voice.languages_detected,
                    "speaking_rate": analysis.voice.speaking_rate,
                    "emotions": analysis.voice.emotions,
                    "speech_segments": analysis.voice.speech_segments
                }
            },
            "features": analysis.features,
            "processing_time": analysis.processing_time
        }


def create_enhanced_audio_analyzer(**kwargs) -> EnhancedAudioAnalyzer:
    """Factory function to create EnhancedAudioAnalyzer instance."""
    return EnhancedAudioAnalyzer(**kwargs)
