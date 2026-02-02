"""Text analysis using Groq (10-50x faster than OpenAI, 100x cheaper)."""
import os
import json
from typing import Dict, List, Any, Optional
import re

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class GroqTextAnalyzer:
    """
    Text analysis using Groq API.

    Benefits vs OpenAI:
    - Speed: 50-200ms vs 1-3 seconds (10-50x faster)
    - Cost: $0.0001 per request vs $0.01 (100x cheaper)
    - Throughput: 500 tokens/sec vs 50 tokens/sec

    Models:
    - llama-3.3-70b-versatile: Latest high-quality model
    - llama-3.1-70b-versatile: Best balance of quality/speed
    - llama3-70b-8192: High quality when needed
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "llama-3.3-70b-versatile",
        fast_model: str = "llama-3.1-8b-instant"
    ):
        """
        Initialize Groq text analyzer.

        Args:
            api_key: Groq API key (from https://console.groq.com/)
            model: Primary model for classification
            fast_model: Fallback model for quick responses
        """
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model
        self.fast_model = fast_model

        if not GROQ_AVAILABLE:
            logger.warning("Groq library not installed. Run: pip install groq")
            self.client = None
        elif not self.api_key:
            logger.warning("GROQ_API_KEY not set. Text analysis will be limited.")
            self.client = None
        else:
            try:
                self.client = Groq(api_key=self.api_key)
                logger.info(f"Groq analyzer initialized with model: {model}")
            except Exception as e:
                logger.error(f"Failed to initialize Groq: {e}")
                self.client = None

        # Genre keywords for fallback classification
        self.genre_keywords = {
            "music": ["music", "song", "singing", "concert", "band", "guitar",
                     "piano", "singer", "album", "rhythm", "melody", "lyrics",
                     "beat", "composition", "musical", "vocal", "audio"],
            "news": ["news", "breaking", "report", "journalist", "update",
                    "political", "election", "government", "world", "today",
                    "headlines", "broadcast", "anchor", "reporter"],
            "comedy": ["funny", "joke", "laugh", "hilarious", "comedy", "humor",
                      "standup", "comedian", "parody", "satire", "prank",
                      "humorous", "entertaining", "amusing"],
            "sports": ["sport", "game", "score", "team", "player", "coach",
                      "match", "championship", "win", "tournament", "athlete",
                      "cricket", "football", "hockey", "kabaddi", "sports"],
            "cooking": ["cook", "recipe", "ingredient", "food", "chef", "kitchen",
                       "bake", "dish", "meal", "cooking", "restaurant", "cuisine",
                       "delicious", "tasty", "flavor"],
            "tech": ["tech", "software", "app", "computer", "phone", "device",
                    "code", "programming", "digital", "internet", "gadget",
                    "technology", "smartphone", "laptop", "review"],
            "fitness": ["fitness", "workout", "exercise", "gym", "training",
                       "muscle", "weight", "health", "cardio", "yoga",
                       "exercise", "bodybuilding", "strength"],
            "fashion": ["fashion", "style", "outfit", "wear", "clothing", "brand",
                       "design", "model", "trend", "makeup", "beauty",
                       "accessories", "stylish", "couture"],
            "travel": ["travel", "trip", "vacation", "hotel", "flight", "beach",
                      "destination", "tour", "adventure", "country", "visit",
                      "explore", "journey", "holiday"],
            "education": ["learn", "study", "course", "lesson", "student", "teacher",
                         "school", "university", "education", "tutorial", "explain",
                         "knowledge", "class", "training"],
            "entertainment": ["movie", "film", "celebrity", "actor", "actress",
                            "bollywood", "cinema", "show", "series", "drama",
                            "entertainment", "webseries", "trailer"],
            "lifestyle": ["lifestyle", "daily", "routine", "vlog", "day in life",
                         "morning", "evening", "habits", "tips", "life hack"],
            "devotional": ["god", "prayer", "temple", "worship", "spiritual",
                          "devotional", "bhajan", "aarti", "pooja", "religious",
                          "faith", "blessing", "mandir"],
        }

        # Mood keywords for India-specific content
        self.mood_keywords = {
            "happy": ["happy", "joy", "smile", "laugh", "fun", "excited",
                     "wonderful", "amazing", "great", "celebrate", "festive",
                     "masti", "maza"],
            "emotional": ["emotional", "touching", "moving", "heart", "tears",
                         "sentimental", "emotional", "feelings", "bhavna",
                         "dil", "yaad"],
            "inspirational": ["inspire", "motivate", "dream", "believe", "success",
                             "achieve", "goal", "overcome", "strength", "courage",
                             "motivational", "safalta", "himmat"],
            "exciting": ["exciting", "thrill", "adrenaline", "action", "intense",
                        "dramatic", "suspense", "climax", "shocking", "thriller"],
            "relaxed": ["calm", "peaceful", "relax", "chill", "quiet", "gentle",
                       "soothing", "meditation", "zen", "shanti"],
            "romantic": ["love", "romance", "heart", "pyaar", "ishq", "romantic",
                        "relationship", "dating", "proposal", "wedding"],
            "serious": ["serious", "important", "issue", "problem", "concern",
                       "gravity", "intense", "meaningful"],
        }

    async def classify_content(
        self,
        transcript: str,
        captions: Optional[str] = None,
        use_fast_model: bool = False
    ) -> Dict[str, Any]:
        """
        Classify video content using Groq.

        Args:
            transcript: Video transcript text
            captions: Optional caption text
            use_fast_model: Use Llama 3 for ultra-fast classification

        Returns:
            Dictionary with genres, moods, topics, sentiment, language
        """
        if not self.client:
            logger.warning("Groq client not available, using fallback")
            return self._fallback_classify(transcript)

        # Truncate transcript to prevent timeout
        max_chars = 3000
        truncated = transcript[:max_chars]

        prompt = f"""Analyze this video transcript and classify it for an Indian audience.

Transcript:
{truncated}

{"Captions: " + captions[:500] if captions else ""}

Return ONLY a valid JSON object (no markdown, no explanation):
{{
    "genres": {{"music": 0.9, "comedy": 0.3, "entertainment": 0.5}},
    "moods": {{"happy": 0.8, "emotional": 0.2, "exciting": 0.6}},
    "topics": ["concert", "performance", "bollywood"],
    "sentiment": "positive",
    "language": "en",
    "region": "india"
}}

Rules:
- Only include genres with score > 0.3
- Max 5 genres, 5 moods
- Max 5 topics
- Sentiment: positive/neutral/negative
- Language: 2-letter code (en, hi, ta, te, etc.)
- Consider Indian context (bollywood, cricket, etc.)"""

        try:
            model = self.fast_model if use_fast_model else self.model

            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500,
                response_format={"type": "json_object"}
            )

            result = json.loads(response.choices[0].message.content)
            logger.info(f"Groq classification successful ({model})")
            return result

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Groq response: {e}")
            return self._fallback_classify(transcript)

        except Exception as e:
            logger.error(f"Groq classification error: {e}")
            return self._fallback_classify(transcript)

    def _fallback_classify(self, text: str) -> Dict[str, Any]:
        """Fallback keyword-based classification."""
        text_lower = text.lower()

        # Classify genres
        genres = {}
        for genre, keywords in self.genre_keywords.items():
            matches = sum(1 for kw in keywords if kw in text_lower)
            if matches > 0:
                score = min(1.0, matches * 0.2)
                genres[genre] = score

        # Classify moods
        moods = {}
        for mood, keywords in self.mood_keywords.items():
            matches = sum(1 for kw in keywords if kw in text_lower)
            if matches > 0:
                score = min(1.0, matches * 0.25)
                moods[mood] = score

        # Detect sentiment
        positive_words = ["good", "great", "amazing", "love", "happy", "best", "wonderful"]
        negative_words = ["bad", "terrible", "awful", "hate", "worst", "sad", "pain"]

        pos_count = sum(1 for w in positive_words if w in text_lower)
        neg_count = sum(1 for w in negative_words if w in text_lower)

        if pos_count > neg_count * 1.5:
            sentiment = "positive"
        elif neg_count > pos_count * 1.5:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        # Extract topics (simple word frequency)
        words = re.findall(r'\b[a-z]{4,}\b', text_lower)
        from collections import Counter
        counter = Counter(words)

        # Filter common words
        stopwords = {
            'this', 'that', 'with', 'from', 'they', 'have', 'been',
            'just', 'like', 'more', 'what', 'when', 'where', 'there'
        }

        topics = [w for w, _ in counter.most_common(10) if w not in stopwords][:5]

        return {
            "genres": genres,
            "moods": moods,
            "topics": topics,
            "sentiment": sentiment,
            "language": "en",
            "region": "india"
        }

    async def extract_keywords(
        self,
        text: str,
        max_keywords: int = 10
    ) -> List[str]:
        """
        Extract keywords using Groq.

        Args:
            text: Text to analyze
            max_keywords: Maximum keywords to return

        Returns:
            List of keywords
        """
        if not self.client:
            return self._extract_keywords_fallback(text, max_keywords)

        prompt = f"""Extract the {max_keywords} most important topics/keywords from this text (max 500 characters).

Text: {text[:500]}

Return ONLY a JSON array: ["keyword1", "keyword2", ...]

Focus on: people, places, topics, brands, events."""

        try:
            response = self.client.chat.completions.create(
                model=self.fast_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=200,
                response_format={"type": "json_object"}
            )

            result = json.loads(response.choices[0].message.content)
            keywords = result.get("keywords", [])

            # Ensure we return a list
            if isinstance(keywords, list):
                return keywords[:max_keywords]

            return []

        except Exception as e:
            logger.error(f"Keyword extraction error: {e}")
            return self._extract_keywords_fallback(text, max_keywords)

    def _extract_keywords_fallback(self, text: str, max_keywords: int) -> List[str]:
        """Fallback keyword extraction."""
        import re
        from collections import Counter

        words = re.findall(r'\b[a-z]{4,}\b', text.lower())

        stopwords = {
            'this', 'that', 'with', 'from', 'they', 'have', 'been',
            'just', 'like', 'more', 'what', 'when', 'where', 'there',
            'will', 'would', 'could', 'should', 'about', 'which'
        }

        filtered = [w for w in words if w not in stopwords]
        counter = Counter(filtered)

        return [w for w, _ in counter.most_common(max_keywords)]

    async def summarize(
        self,
        text: str,
        max_length: int = 150
    ) -> str:
        """
        Summarize text using Groq.

        Args:
            text: Text to summarize
            max_length: Maximum character length

        Returns:
            Summary string
        """
        if not self.client:
            return text[:max_length] + "..." if len(text) > max_length else text

        prompt = f"""Summarize this text in {max_length} characters or less.

Text: {text[:2000]}

Return ONLY the summary text, nothing else."""

        try:
            response = self.client.chat.completions.create(
                model=self.fast_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=300
            )

            summary = response.choices[0].message.content.strip()
            return summary[:max_length]

        except Exception as e:
            logger.error(f"Summarization error: {e}")
            return text[:max_length] + "..." if len(text) > max_length else text

    async def detect_language(self, text: str) -> str:
        """
        Detect language of text.

        Args:
            text: Text to analyze

        Returns:
            Language code (en, hi, ta, te, kn, mr, etc.)
        """
        # Common Indian language patterns
        patterns = {
            "hi": r"[\u0900-\u097F]",  # Hindi (Devanagari)
            "ta": r"[\u0B80-\u0BFF]",  # Tamil
            "te": r"[\u0C00-\u0C7F]",  # Telugu
            "kn": r"[\u0C80-\u0CFF]",  # Kannada
            "ml": r"[\u0D00-\u0D7F]",  # Malayalam
            "mr": r"[\u0900-\u097F]",  # Marathi (same as Hindi)
            "bn": r"[\u0980-\u09FF]",  # Bengali
            "pa": r"[\u0A00-\u0A7F]",  # Punjabi (Gurmukhi)
            "gu": r"[\u0A80-\u0AFF]",  # Gujarati
        }

        for lang, pattern in patterns.items():
            if re.search(pattern, text):
                return lang

        # Check for Hinglish (Hindi + English)
        hinglish_indicators = ["hai", "haiya", "kya", "bahut", "accha", "nahi"]
        text_lower = text.lower()
        if any(indicator in text_lower for indicator in hinglish_indicators):
            return "hi-en"

        return "en"


def create_groq_analyzer(**kwargs) -> GroqTextAnalyzer:
    """Factory function to create GroqTextAnalyzer instance."""
    return GroqTextAnalyzer(**kwargs)
