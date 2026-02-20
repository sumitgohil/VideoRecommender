"""Content understanding for entity recognition, activities, and narrative structure."""
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import Counter
import numpy as np
from PIL import Image
import cv2
import re

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EntityInfo:
    """Detected entity information."""
    entity_type: str  # person, brand, location, product, organization
    name: str
    confidence: float
    timestamp: float = 0.0
    mentions: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ActivityInfo:
    """Detected activity information."""
    activity_type: str  # talking_to_camera, demonstration, tutorial, reaction, etc.
    confidence: float
    start_time: float = 0.0
    end_time: float = 0.0
    participants: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NarrativeStructure:
    """Narrative structure analysis."""
    has_hook: bool = False
    has_intro: bool = False
    has_body: bool = False
    has_outro: bool = False
    has_call_to_action: bool = False
    hook_timestamp: float = 0.0
    hook_duration: float = 0.0
    cta_timestamp: float = 0.0
    structure_type: str = "unknown"  # linear, episodic, tutorial, review, vlog
    story_arc: str = "unknown"  # rising_action, climax, resolution, flat


@dataclass
class ThumbnailCandidate:
    """Thumbnail candidate with scoring."""
    timestamp: float
    frame_index: int
    score: float  # 0-1
    reason: str
    features: Dict[str, Any] = field(default_factory=dict)
    image_data: Optional[str] = None  # base64 encoded


@dataclass
class ContentTypeClassification:
    """Content type classification."""
    primary_type: str = "unknown"  # vlog, tutorial, review, reaction, interview, etc.
    secondary_types: List[str] = field(default_factory=list)
    confidence: float = 0.0
    format: str = "unknown"  # short_form, long_form, series, standalone
    platform_style: str = "unknown"  # tiktok, youtube, instagram, twitch


@dataclass
class ContentUnderstandingResult:
    """Complete content understanding results."""
    video_id: str = ""
    entities: Dict[str, List[EntityInfo]] = field(default_factory=dict)
    activities: List[ActivityInfo] = field(default_factory=list)
    narrative: NarrativeStructure = field(default_factory=NarrativeStructure)
    content_type: ContentTypeClassification = field(default_factory=ContentTypeClassification)
    thumbnail_candidates: List[ThumbnailCandidate] = field(default_factory=list)
    topics: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    summary: str = ""
    processing_time: float = 0.0


class ContentUnderstandingAnalyzer:
    """
    Content understanding analyzer for deep semantic analysis.

    Provides:
    - Entity recognition (people, brands, locations, products)
    - Activity recognition (talking to camera, demonstration)
    - Narrative structure analysis (hook, body, CTA detection)
    - Content type classification (vlog, tutorial, review, reaction)
    - Thumbnail candidate generation with scoring
    """

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        device: Optional[str] = None
    ):
        """
        Initialize content understanding analyzer.

        Args:
            spacy_model: spaCy model name
            device: Device for inference
        """
        self.device = device or config.device

        # Initialize NLP models
        self.nlp = None
        if SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load(spacy_model)
                logger.info(f"spaCy model loaded: {spacy_model}")
            except OSError:
                logger.info(f"spaCy model {spacy_model} not found, downloading...")
                try:
                    spacy.cli.download(spacy_model, False)
                    self.nlp = spacy.load(spacy_model)
                    logger.info(f"spaCy model downloaded and loaded: {spacy_model}")
                except Exception as e:
                    logger.warning(f"Failed to download spaCy model: {e}")

        # Initialize transformers for NER if available
        self.ner_pipeline = None
        if TRANSFORMERS_AVAILABLE:
            try:
                self.ner_pipeline = pipeline(
                    "ner",
                    model="dbmdz/bert-large-cased-finetuned-conll03-english",
                    aggregation_strategy="simple"
                )
                logger.info("BERT NER pipeline loaded")
            except Exception as e:
                logger.warning(f"Failed to load BERT NER: {e}")

        # Entity patterns
        self.brand_patterns = [
            r'\b(?:Apple|Samsung|Nike|Adidas|Sony|Microsoft|Google|Amazon|Meta|Tesla|BMW|Mercedes)\b',
            r'@[a-zA-Z0-9_]+',  # Social handles
            r'#[a-zA-Z0-9_]+'  # Hashtags
        ]

        self.location_patterns = [
            r'\b(?:New York|Los Angeles|London|Paris|Tokyo|Dubai|Singapore|Sydney)\b',
            r'\b(?:USA|UK|Canada|Australia|Germany|France|Japan)\b'
        ]

        # Activity patterns
        self.activity_keywords = {
            "talking_to_camera": ["hey guys", "what's up", "hello everyone", "welcome back", "hi everyone"],
            "demonstration": ["watch this", "let me show you", "here's how", "check this out", "demo"],
            "tutorial": ["step by step", "how to", "tutorial", "guide", "first you", "next you"],
            "review": ["review", "opinion", "thoughts on", "honest review", "rating"],
            "reaction": ["reaction", "reacting to", "my reaction", "response to"],
            "interview": ["interview", "question", "tell us about", "ask", "guest"],
            "challenge": ["challenge", "trying to", "attempt", "24 hours", "challenge accepted"],
            "unboxing": ["unboxing", "unbox", "opening", "package", "what's in the box"]
        }

        # CTA patterns
        self.cta_patterns = [
            r'\bsubscribe\b',
            r'\blike.*comment\b',
            r'\bfollow\b',
            r'\blink.*bio\b',
            r'\bcheck out\b.*link',
            r'\bbell icon\b',
            r'\bturn on.*notifications\b',
            r'\bhit.*subscribe\b'
        ]

        # Content type patterns
        self.content_type_keywords = {
            "vlog": ["vlog", "day in my life", "daily", "routine", "my day", "come with me"],
            "tutorial": ["tutorial", "how to", "guide", "tips", "learn", "step by step"],
            "review": ["review", "honest review", "my thoughts", "testing", "unboxing"],
            "reaction": ["reaction", "reacting to", "react to", "response"],
            "challenge": ["challenge", "try not to", "24 hour challenge", "challenge accepted"],
            "storytime": ["storytime", "story time", "crazy story", "so this happened"],
            "gaming": ["gameplay", "walkthrough", "playthrough", "let's play"],
            "music": ["music video", "mv", "cover", "song", "album"],
            "comedy": ["funny", "comedy", "sketch", "parody", "joke"],
            "educational": ["educational", "learn", "explaining", "did you know", "facts"]
        }

        logger.info("ContentUnderstandingAnalyzer initialized")

    def analyze_content(
        self,
        video_path: str,
        transcript: str = "",
        visual_entities: Optional[List[Dict]] = None,
        video_id: str = ""
    ) -> ContentUnderstandingResult:
        """
        Perform complete content understanding analysis.

        Args:
            video_path: Path to video file
            transcript: Video transcript text
            visual_entities: Optional entities detected from video
            video_id: Optional video identifier

        Returns:
            ContentUnderstandingResult with complete analysis
        """
        import time
        start_time = time.time()

        logger.info(f"Starting content understanding for: {video_path}")

        result = ContentUnderstandingResult(video_id=video_id or Path(video_path).stem)

        # 1. Entity Recognition
        result.entities = self._recognize_entities(transcript, visual_entities)

        # 2. Activity Recognition
        result.activities = self._recognize_activities(transcript, video_path)

        # 3. Narrative Structure Analysis
        result.narrative = self._analyze_narrative_structure(transcript, video_path)

        # 4. Content Type Classification
        result.content_type = self._classify_content_type(transcript)

        # 5. Generate Thumbnail Candidates
        result.thumbnail_candidates = self._generate_thumbnail_candidates(video_path)

        # 6. Extract Topics and Keywords
        result.topics = self._extract_topics(transcript)
        result.keywords = self._extract_keywords(transcript)

        # 7. Generate Summary
        result.summary = self._generate_summary(result)

        result.processing_time = time.time() - start_time
        logger.info(f"Content understanding completed in {result.processing_time:.2f}s")

        return result

    def _recognize_entities(
        self,
        transcript: str,
        visual_entities: Optional[List[Dict]] = None
    ) -> Dict[str, List[EntityInfo]]:
        """Recognize entities from transcript and visual data."""
        entities = {
            "people": [],
            "brands": [],
            "locations": [],
            "products": [],
            "organizations": []
        }

        if not transcript:
            return entities

        # Use spaCy for NER
        if self.nlp:
            try:
                doc = self.nlp(transcript)

                for ent in doc.ents:
                    entity_info = EntityInfo(
                        entity_type=self._map_spacy_label(ent.label_),
                        name=ent.text,
                        confidence=0.8,
                        mentions=1
                    )

                    # Add to appropriate category
                    category = self._get_entity_category(entity_info.entity_type)
                    if category in entities:
                        entities[category].append(entity_info)

            except Exception as e:
                logger.debug(f"spaCy NER failed: {e}")

        # Use BERT NER for additional accuracy
        if self.ner_pipeline:
            try:
                ner_results = self.ner_pipeline(transcript[:512])  # Limit length
                for result in ner_results:
                    entity_info = EntityInfo(
                        entity_type=self._map_bert_label(result.get("entity_group", "UNKNOWN")),
                        name=result.get("word", ""),
                        confidence=result.get("score", 0.5)
                    )
                    category = self._get_entity_category(entity_info.entity_type)
                    if category in entities:
                        entities[category].append(entity_info)

            except Exception as e:
                logger.debug(f"BERT NER failed: {e}")

        # Pattern-based brand detection
        for pattern in self.brand_patterns:
            matches = re.finditer(pattern, transcript, re.IGNORECASE)
            for match in matches:
                brand_name = match.group().strip()
                if not any(e.name == brand_name for e in entities["brands"]):
                    entities["brands"].append(EntityInfo(
                        entity_type="brand",
                        name=brand_name,
                        confidence=0.7
                    ))

        # Pattern-based location detection
        for pattern in self.location_patterns:
            matches = re.finditer(pattern, transcript, re.IGNORECASE)
            for match in matches:
                location_name = match.group().strip()
                if not any(e.name == location_name for e in entities["locations"]):
                    entities["locations"].append(EntityInfo(
                        entity_type="location",
                        name=location_name,
                        confidence=0.8
                    ))

        # Add visual entities if provided
        if visual_entities:
            for v_entity in visual_entities:
                entity_type = v_entity.get("type", "unknown")
                name = v_entity.get("name", "")
                if name:
                    entity_info = EntityInfo(
                        entity_type=entity_type,
                        name=name,
                        confidence=v_entity.get("confidence", 0.7)
                    )
                    category = self._get_entity_category(entity_type)
                    if category in entities:
                        entities[category].append(entity_info)

        return entities

    def _map_spacy_label(self, label: str) -> str:
        """Map spaCy NER labels to standard entity types."""
        mapping = {
            "PERSON": "person",
            "ORG": "organization",
            "GPE": "location",
            "LOC": "location",
            "PRODUCT": "product",
            "EVENT": "event",
            "WORK_OF_ART": "creative_work",
            "LAW": "legal",
            "LANGUAGE": "language",
            "DATE": "date",
            "TIME": "time",
            "PERCENT": "percentage",
            "MONEY": "money",
            "QUANTITY": "quantity",
            "ORDINAL": "ordinal",
            "CARDINAL": "number"
        }
        return mapping.get(label, "unknown")

    def _map_bert_label(self, label: str) -> str:
        """Map BERT NER labels to standard entity types."""
        mapping = {
            "PER": "person",
            "ORG": "organization",
            "LOC": "location",
            "MISC": "miscellaneous"
        }
        return mapping.get(label, "unknown")

    def _get_entity_category(self, entity_type: str) -> str:
        """Get category for entity type."""
        category_mapping = {
            "person": "people",
            "organization": "organizations",
            "location": "locations",
            "product": "products",
            "brand": "brands"
        }
        return category_mapping.get(entity_type, "organizations")

    def _recognize_activities(
        self,
        transcript: str,
        video_path: str
    ) -> List[ActivityInfo]:
        """Recognize activities from transcript and video."""
        activities = []

        if not transcript:
            return activities

        transcript_lower = transcript.lower()

        # Check each activity type
        for activity_type, keywords in self.activity_keywords.items():
            for keyword in keywords:
                if keyword in transcript_lower:
                    # Find position/timestamp
                    idx = transcript_lower.find(keyword)
                    confidence = 0.7

                    # Could enhance with visual analysis for better confidence
                    activities.append(ActivityInfo(
                        activity_type=activity_type,
                        confidence=confidence,
                        metadata={"keyword": keyword}
                    ))
                    break  # One match per activity type

        return activities

    def _analyze_narrative_structure(
        self,
        transcript: str,
        video_path: str
    ) -> NarrativeStructure:
        """Analyze narrative structure."""
        result = NarrativeStructure()

        if not transcript:
            return result

        transcript_lower = transcript.lower()

        # Detect hook (early engaging content)
        hook_keywords = ["you're not gonna believe", "wait for it", "this is crazy",
                        "stick around", "don't scroll", "watch till the end"]
        first_500_chars = transcript_lower[:500]
        result.has_hook = any(kw in first_500_chars for kw in hook_keywords)

        # Detect intro
        intro_keywords = ["hey guys", "what's up", "welcome back", "hello everyone",
                        "today i'm", "in this video"]
        result.has_intro = any(kw in first_500_chars for kw in intro_keywords)

        # Detect main body
        result.has_body = len(transcript) > 200

        # Detect outro
        last_500_chars = transcript_lower[-500:] if len(transcript) > 500 else transcript_lower
        outro_keywords = ["thanks for watching", "see you next time", "don't forget to",
                        "that's it for today", "until next time"]
        result.has_outro = any(kw in last_500_chars for kw in outro_keywords)

        # Detect call to action
        for pattern in self.cta_patterns:
            if re.search(pattern, transcript_lower):
                result.has_call_to_action = True
                # Find approximate timestamp
                idx = transcript_lower.find(pattern)
                result.cta_timestamp = idx / len(transcript) * 100  # Percentage
                break

        # Determine structure type
        if result.has_intro and result.has_body and result.has_outro:
            result.structure_type = "linear"
        elif "tutorial" in transcript_lower or "step by step" in transcript_lower:
            result.structure_type = "tutorial"
        elif any(kw in transcript_lower for kw in ["review", "thoughts", "opinion"]):
            result.structure_type = "review"
        elif "first" in transcript_lower and "second" in transcript_lower:
            result.structure_type = "episodic"
        else:
            result.structure_type = "vlog"

        # Determine story arc
        # Simple heuristic based on word sentiment and position
        words = transcript_lower.split()
        first_third = " ".join(words[:len(words)//3])
        last_third = " ".join(words[-len(words)//3:])

        positive_words = ["good", "great", "awesome", "amazing", "love", "best"]
        negative_words = ["bad", "terrible", "worst", "hate", "awful", "issue"]

        first_pos = sum(1 for w in positive_words if w in first_third)
        first_neg = sum(1 for w in negative_words if w in first_third)
        last_pos = sum(1 for w in positive_words if w in last_third)
        last_neg = sum(1 for w in negative_words if w in last_third)

        if last_pos > first_pos or last_neg < first_neg:
            result.story_arc = "resolution"
        elif first_pos > 0 and last_pos > first_pos:
            result.story_arc = "rising_action"
        else:
            result.story_arc = "flat"

        return result

    def _classify_content_type(self, transcript: str) -> ContentTypeClassification:
        """Classify content type."""
        result = ContentTypeClassification()

        if not transcript:
            return result

        transcript_lower = transcript.lower()

        # Score each content type
        type_scores = {}
        for content_type, keywords in self.content_type_keywords.items():
            score = sum(1 for kw in keywords if kw in transcript_lower)
            type_scores[content_type] = score

        # Get primary type
        if type_scores:
            primary_type, max_score = max(type_scores.items(), key=lambda x: x[1])
            if max_score > 0:
                result.primary_type = primary_type
                result.confidence = min(1.0, max_score / 3)

                # Get secondary types
                secondary = [
                    t for t, s in type_scores.items()
                    if s > 0 and t != primary_type
                ]
                result.secondary_types = secondary[:3]

        # Determine format
        word_count = len(transcript.split())
        if word_count < 200:
            result.format = "short_form"
        elif word_count > 1500:
            result.format = "long_form"
        else:
            result.format = "standalone"

        # Determine platform style
        if any(kw in transcript_lower for kw in ["tiktok", "trend", "fyp", "duet"]):
            result.platform_style = "tiktok"
        elif any(kw in transcript_lower for kw in ["reels", "ig"]):
            result.platform_style = "instagram"
        elif any(kw in transcript_lower for kw in ["stream", "live"]):
            result.platform_style = "twitch"
        else:
            result.platform_style = "youtube"

        return result

    def _generate_thumbnail_candidates(
        self,
        video_path: str,
        num_candidates: int = 3
    ) -> List[ThumbnailCandidate]:
        """Generate thumbnail candidates from video."""
        candidates = []

        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return candidates

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)

            # Sample candidate frames at 25%, 50%, and 75% positions
            sample_positions = [0.25, 0.5, 0.75]

            for pos in sample_positions:
                frame_idx = int(total_frames * pos)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

                ret, frame = cap.read()
                if not ret:
                    continue

                # Score the frame
                score = self._score_thumbnail_frame(frame)

                candidates.append(ThumbnailCandidate(
                    timestamp=frame_idx / fps if fps > 0 else 0,
                    frame_index=frame_idx,
                    score=score,
                    reason=self._get_thumbnail_reason(frame),
                    features=self._extract_thumbnail_features(frame)
                ))

            cap.release()

            # Sort by score
            candidates.sort(key=lambda c: c.score, reverse=True)

        except Exception as e:
            logger.error(f"Thumbnail generation failed: {e}")

        return candidates[:num_candidates]

    def _score_thumbnail_frame(self, frame: np.ndarray) -> float:
        """Score a frame for thumbnail suitability."""
        score = 0.0

        try:
            # Sharpness
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
            score += min(0.3, sharpness / 500)

            # Face detection (simplified)
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces) > 0:
                score += 0.3

            # Color quality
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            saturation = np.mean(hsv[:, :, 1]) / 255.0
            if 0.4 < saturation < 0.9:
                score += 0.2

            # Brightness
            brightness = np.mean(gray) / 255.0
            if 0.3 < brightness < 0.7:
                score += 0.15

            # Edge content
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.count_nonzero(edges) / (frame.shape[0] * frame.shape[1])
            score += min(0.05, edge_density)

        except Exception as e:
            logger.debug(f"Frame scoring failed: {e}")

        return min(1.0, score)

    def _get_thumbnail_reason(self, frame: np.ndarray) -> str:
        """Get reason for thumbnail selection."""
        reasons = []

        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()

            if sharpness > 400:
                reasons.append("sharp")

            # Check for faces
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces) > 0:
                reasons.append("has_face")

            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            saturation = np.mean(hsv[:, :, 1]) / 255.0
            if saturation > 0.5:
                reasons.append("vibrant")

        except Exception:
            pass

        return ", ".join(reasons) if reasons else "clear"

    def _extract_thumbnail_features(self, frame: np.ndarray) -> Dict[str, Any]:
        """Extract features for thumbnail analysis."""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            return {
                "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
                "brightness": float(np.mean(gray) / 255.0),
                "saturation": float(np.mean(hsv[:, :, 1]) / 255.0),
                "contrast": float(np.std(gray) / 128.0)
            }
        except Exception:
            return {}

    def _extract_topics(self, transcript: str) -> List[str]:
        """Extract main topics from transcript."""
        if not transcript:
            return []

        topics = []

        if self.nlp:
            try:
                doc = self.nlp(transcript)

                # Extract noun chunks as potential topics
                for chunk in doc.noun_chunks:
                    if len(chunk.root.text) > 3 and not chunk.root.is_stop:
                        topics.append(chunk.root.text.lower())

            except Exception as e:
                logger.debug(f"Topic extraction failed: {e}")

        # Count and return top topics
        counter = Counter(topics)
        return [topic for topic, _ in counter.most_common(10)]

    def _extract_keywords(self, transcript: str) -> List[str]:
        """Extract keywords from transcript."""
        keywords = []

        if not transcript:
            return keywords

        # Extract important words using spaCy if available
        if self.nlp:
            try:
                doc = self.nlp(transcript)

                # Get important tokens (nouns, adjectives, proper nouns)
                for token in doc:
                    if (token.pos_ in ['NOUN', 'PROPN', 'ADJ'] and
                        not token.is_stop and len(token.text) > 3):
                        keywords.append(token.text.lower())

            except Exception as e:
                logger.debug(f"Keyword extraction failed: {e}")

        # Count and return top keywords
        counter = Counter(keywords)
        stopwords = {'this', 'that', 'with', 'from', 'they', 'have', 'been',
                     'just', 'like', 'more', 'what', 'when', 'where', 'there'}
        filtered = [kw for kw, _ in counter.most_common(20) if kw not in stopwords]
        return filtered[:15]

    def _generate_summary(self, result: ContentUnderstandingResult) -> str:
        """Generate a summary of the content understanding."""
        parts = []

        # Content type
        if result.content_type.primary_type != "unknown":
            parts.append(f"Type: {result.content_type.primary_type}")

        # Main activities
        if result.activities:
            activity_names = [a.activity_type for a in result.activities[:3]]
            parts.append(f"Activities: {', '.join(activity_names)}")

        # Key entities
        entity_counts = {
            category: len(entities)
            for category, entities in result.entities.items()
        }
        if any(entity_counts.values()):
            present = [cat for cat, count in entity_counts.items() if count > 0]
            parts.append(f"Entities: {', '.join(present)}")

        # Topics
        if result.topics:
            parts.append(f"Topics: {', '.join(result.topics[:5])}")

        return " | ".join(parts)

    def to_dict(self, result: ContentUnderstandingResult) -> Dict[str, Any]:
        """Convert result to dictionary for JSON serialization."""
        return {
            "video_id": result.video_id,
            "content_understanding": {
                "entities": {
                    category: [
                        {
                            "entity_type": e.entity_type,
                            "name": e.name,
                            "confidence": e.confidence,
                            "mentions": e.mentions
                        }
                        for e in entities[:10]  # Limit
                    ]
                    for category, entities in result.entities.items()
                },
                "activities": [
                    {
                        "activity_type": a.activity_type,
                        "confidence": a.confidence,
                        "metadata": a.metadata
                    }
                    for a in result.activities
                ],
                "narrative_structure": {
                    "has_hook": result.narrative.has_hook,
                    "has_intro": result.narrative.has_intro,
                    "has_body": result.narrative.has_body,
                    "has_outro": result.narrative.has_outro,
                    "has_call_to_action": result.narrative.has_call_to_action,
                    "structure_type": result.narrative.structure_type,
                    "story_arc": result.narrative.story_arc
                },
                "content_type": {
                    "primary_type": result.content_type.primary_type,
                    "secondary_types": result.content_type.secondary_types,
                    "confidence": result.content_type.confidence,
                    "format": result.content_type.format,
                    "platform_style": result.content_type.platform_style
                },
                "thumbnail_candidates": [
                    {
                        "timestamp": t.timestamp,
                        "frame_index": t.frame_index,
                        "score": t.score,
                        "reason": t.reason,
                        "features": t.features
                    }
                    for t in result.thumbnail_candidates
                ],
                "topics": result.topics[:10],
                "keywords": result.keywords[:15]
            },
            "summary": result.summary,
            "processing_time": result.processing_time
        }


def create_content_understanding_analyzer(**kwargs) -> ContentUnderstandingAnalyzer:
    """Factory function to create ContentUnderstandingAnalyzer instance."""
    return ContentUnderstandingAnalyzer(**kwargs)
