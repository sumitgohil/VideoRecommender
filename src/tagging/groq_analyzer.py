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
            # --- Entertainment & Pop Culture ---
            "music": [
                "music", "song", "singing", "concert", "band", "guitar", "piano", "singer", "album", 
                "rhythm", "melody", "lyrics", "pop", "rock", "hip hop", "rap", "jazz", "classical", 
                "blues", "metal", "indie", "folk", "edm", "electronic", "house", "techno", "remix", 
                "cover", "acoustic", "live", "studio", "spotify", "soundcloud", "band", "orchestra", 
                "violin", "drum", "bass", "vocal", "chart", "billboard", "grammy", "mtv"
            ],
            "movies_tv": [
                "movie", "film", "cinema", "actor", "actress", "director", "trailer", "review", 
                "scene", "plot", "twist", "hollywood", "bollywood", "netflix", "hbo", "disney", 
                "series", "episode", "season", "tv show", "sitcom", "drama", "soap", "anime", 
                "animation", "cartoon", "sequel", "prequel", "franchise", "blockbuster", "indie film", 
                "documentary", "oscars", "emmy", "cast", "crew", "script", "screenplay"
            ],
            "gaming": [
                "game", "gaming", "gamer", "video game", "play", "walkthrough", "gameplay", "let's play", 
                "esports", "tournament", "competitive", "multiplayer", "coop", "fps", "rpg", "mmo", 
                "moba", "rts", "nintendo", "playstation", "xbox", "pc", "steam", "console", "mobile game", 
                "raid", "boss", "level", "achievement", "high score", "speedrun", "glitch", "nerf", "buff", 
                "lore", "minecraft", "fortnite", "valorant", "league", "cod", "fifa", "pokemon"
            ],
            "comedy": [
                "funny", "joke", "laugh", "hilarious", "comedy", "humor", "standup", "comedian", 
                "parody", "satire", "sketch", "prank", "roast", "meme", "viral", "troll", "spoof", 
                "slapstick", "ironic", "sarcastic", "witty", "pun", "dry humor", "improv", "snl"
            ],

            # --- Lifestyle & Hobbies ---
            "food_cooking": [
                "cook", "cooking", "recipe", "ingredient", "food", "chef", "kitchen", "bake", "baking", 
                "dish", "meal", "restaurant", "cafe", "diner", "eat", "eating", "taste", "tasting", 
                "yummy", "delicious", "gourmet", "vegan", "vegetarian", "keto", "paleo", "diet", 
                "microwave", "grill", "bbq", "fry", "boil", "chop", "cut", "sous vide", "dessert", 
                "cake", "pizza", "burger", "sushi", "steak", "meal prep", "mukbang", "foodie"
            ],
            "travel": [
                "travel", "trip", "vacation", "holiday", "hotel", "flight", "airplane", "airport", 
                "beach", "mountain", "destination", "tour", "adventure", "explore", "hike", "hiking", 
                "camping", "backpack", "backpacking", "solo travel", "luxury travel", "budget travel", 
                "guide", "tourist", "sightseeing", "landmark", "visa", "passport", "booking", 
                "airbnb", "cruise", "road trip", "abroad", "europe", "asia", "usa"
            ],
            "fitness_health": [
                "fitness", "workout", "exercise", "gym", "training", "muscle", "weight", "loss", "gain", 
                "cardio", "yoga", "pilates", "crossfit", "calisthenics", "bodybuilding", "strength", 
                "running", "jogging", "sprint", "marathon", "health", "healthy", "wellness", "diet", 
                "nutrition", "protein", "supplement", "vitamin", "doctor", "medical", "medication", 
                "hospital", "surgery", "therapy", "recovery", "mental health", "meditation", "sleep"
            ],
            "fashion_beauty": [
                "fashion", "style", "outfit", "wear", "clothing", "brand", "design", "model", "trend", 
                "makeup", "beauty", "cosmetic", "skincare", "routine", "haul", "lookbook", "ootd", 
                "streetwear", "luxury", "handbag", "shoes", "sneakers", "jewelry", "accessory", 
                "hair", "haircut", "hairstyle", "nail", "nail art", "perfume", "review", "tutorial", 
                "glam", "tutorial", "transformation", "dermatology", "moisturizer", "serum"
            ],
            "diy_crafts": [
                "diy", "do it yourself", "craft", "arts", "crafts", "tutorial", "how to", "hack", 
                "life hack", "woodworking", "knitting", "sewing", "crochet", "embroidery", "painting", 
                "drawing", "sketching", "sculpting", "origami", "home decor", "renovation", "repair", 
                "fix", "build", "create", "handmade", "etsy", "material", "tool", "project"
            ],
            "pets_animals": [
                "pet", "dog", "cat", "puppy", "kitten", "animal", "cute", "adorable", "vet", 
                "zoo", "wildlife", "nature", "bird", "fish", "reptile", "hamster", "rabbit", 
                "adoption", "rescue", "breed", "training", "trick", "feed", "grooming", "aquarium", 
                "horse", "farm", "squirrel", "fox", "bear", "lion", "tiger"
            ],

            # --- Tech & Science ---
            "tech": [
                "tech", "technology", "software", "app", "application", "computer", "pc", "laptop", 
                "phone", "smartphone", "iphone", "android", "device", "gadget", "code", "coding", 
                "programming", "developer", "web", "internet", "wifi", "5g", "ai", "artificial intelligence", 
                "robot", "drone", "vr", "ar", "virtual reality", "setup", "desk", "keyboard", "mouse", 
                "monitor", "review", "unboxing", "spec", "benchmark", "comparison", "deal", "buy"
            ],
            "science": [
                "science", "physics", "chemistry", "biology", "space", "universe", "nasa", "planet", 
                "star", "galaxy", "earth", "nature", "experiment", "lab", "research", "study", 
                "theory", "quantum", "atom", "energy", "engineering", "math", "mathematics", 
                "discovery", "innovation", "future", "history", "evolution", "anatomy", "psychology"
            ],
            "automotive": [
                "car", "cars", "auto", "automotive", "vehicle", "drive", "driver", "driving", "race", 
                "racing", "motorcycle", "bike", "truck", "suv", "sedan", "sports car", "supercar", 
                "tesla", "ev", "electric vehicle", "mechanic", "repair", "engine", "motor", "speed", 
                "test drive", "review", " modified", "custom", "offroad", "rally", "f1", "formula 1"
            ],

            # --- Information & Society ---
            "news_politics": [
                "news", "breaking news", "update", "report", "journalist", "media", "press", 
                "political", "politics", "election", "vote", "government", "law", "policy", 
                "president", "senate", "congress", "parliament", "debate", "speech", "scandal", 
                "economy", "market", "protest", "war", "conflict", "world", "global", "crisis", 
                "justice", "court", "supreme court", "police", "crime"
            ],
            "business_finance": [
                "business", "money", "finance", "invest", "investment", "investing", "stock", "market", 
                "trading", "crypto", "bitcoin", "blockchain", "entrepreneur", "startup", "company", 
                "ceo", "leadership", "management", "marketing", "sales", "economy", "real estate", 
                "passive income", "side hustle", "career", "job", "resume", "interview", "salary", 
                "budget", "save", "debt", "loan", "bank", "credit", "tax"
            ],
            "education": [
                "learn", "learning", "study", "studying", "course", "lesson", "student", "teacher", 
                "school", "university", "college", "education", "tutorial", "guide", "tips", "how to", 
                "explain", "definition", "history", "geography", "english", "math", "science", 
                "online course", "udemy", "coursera", "skillshare", "homework", "exam", "test", 
                "quiz", "brain", "knowledge", "fact", "trivia"
            ],
            "vlogging": [
                "vlog", "vlogger", "daily vlog", "vlogmas", "day in my life", "routine", "morning routine", 
                "night routine", "storytime", "q&a", "questions", "answers", "challenge", "tag", 
                "collab", "meet", "life", "personal", "home", "room", "tour", "house tour", 
                "apartment", "family", "friend", "boyfriend", "girlfriend", "spouse", "relationship"
            ],

            # --- Specialized/Niche ---
            "asmr": [
                "asmr", "satisfying", "tingle", "relaxation", "sleep", "whisper", "tapping", "scratching", 
                "slime", "soap cutting", "kinetic sand", "rain", "nature sounds", "brown noise", 
                "white noise", "trigger", "visual asmr", "roleplay", "massage"
            ],
            "true_crime": [
                "true crime", "murder", "mystery", "detective", "fbi", "police", "investigation", 
                "case", "file", "evidence", "court", "trial", "verdict", "jail", "prison", "criminal", 
                "serial killer", "missing", "disappeared", "unsolved", "solved", "documentary"
            ]
        }

        # Mood keywords
        self.mood_keywords = {
            "happy_upbeat": [
                "happy", "joy", "joyful", "cheerful", "upbeat", "positive", "fun", "excited", 
                "amazing", "great", "wonderful", "best", "awesome", "cool", "epic", "win", 
                "celebrate", "party", "dance", "smile", "laugh", "hilarious", "feel good", 
                "cute", "adorable", " wholesome", "uplifting", "optimistic", "bright", "sunny"
            ],
            "sad_melancholic": [
                "sad", "cry", "crying", "tears", "depressed", "depressing", "heartbreak", "broken", 
                "lonely", "alone", "grief", "mourn", "sorrow", "pain", "hurt", "melancholy", 
                "blue", "somber", "tragic", "loss", "miss", "missing", "goodbye", "farewell", 
                "emotional", "touching", "moving", "poignant", "tearjerker", "bleak"
            ],
            "energetic_hype": [
                "energy", "energetic", "hype", "lit", "turnt", "intense", "crazy", "wild", "fast", 
                "loud", "banger", "beast", "beast mode", "power", "strong", "shred", "rip", 
                "sprint", "explosion", "fire", "slay", "crush", "smash", "workout", "pump", 
                "adrenaline", "action", "extreme", "stunt"
            ],
            "relaxed_chill": [
                "calm", "relax", "relaxing", "chill", "chilling", "chillout", "peaceful", "quiet", 
                "gentle", "soft", "soothing", "meditation", "zen", "mindful", "slow", "easy", 
                "breeze", "cozy", "comfortable", "lo-fi", "ambient", "background", "sleep", 
                "lullaby", "rain", "nature"
            ],
            "romantic_intimate": [
                "love", "romantic", "romance", "date", "dating", "relationship", "couple", "valentine", 
                "wedding", "marriage", "proposal", "kiss", "cute couple", "goals", "heart", 
                "emotional love", "sentimental", "affection", "passion", "intimate", "beautiful", 
                "soulmate", "crush", "flirt"
            ],
            "scary_thrilling": [
                "scary", "horror", "terrifying", "fear", "creepy", "spooky", "haunted", "ghost", 
                "paranormal", "scream", "nightmare", "halloween", "dark", "evil", "kill", "death", 
                "shocking", "jumpscare", "thriller", "suspense", "mystery", "tension", "nervous", 
                "anxious", "panic", "chase", "survival"
            ],
            "inspirational_motivational": [
                "inspire", "inspirational", "motivation", "motivational", "motivate", "success", 
                "believe", "dream", "goal", "achieve", "achievement", "winner", "champion", 
                "overcome", "struggle", "grind", "hustle", "focus", "discipline", "advice", 
                "wisdom", "life lesson", "speech", "ted talk", "mentor", "coach", "growth"
            ],
            "funny_comedic": [
                "funny", "hilarious", "comedy", "joke", "humor", "laugh", "lol", "lmao", "comedian", 
                "skit", "prank", "fail", "epic fail", "win", "ironic", "sarcastic", "meme", 
                "viral", "troll", "goofy", "silly", "dumb", "weird", "ridiculous", "entertaining"
            ],
            "angry_aggressive": [
                "angry", "rage", "furious", "mad", "hate", "destroy", "break", "smash", "fight", 
                "argument", "debate", "roast", "diss", "aggressive", "violent", "hard", "core", 
                "revenge", "justice", "rant", "complaint", "problem", "issue"
            ],
            "curious_intellectual": [
                "interesting", "weird", "fact", "facts", "did you know", "science", "explain", 
                "how it works", "why", "theory", "conspiracy", "secret", "hidden", "truth", 
                "bizarre", "strange", "odd", "mind blowing", "brain", "smart", "genius", 
                "history", "educational", "learn", "study", "analysis", "deep dive"
            ],
            "nostalgic": [
                "nostalgia", "nostalgic", "retro", "classic", "vintage", "old school", "memories", 
                "childhood", "90s", "80s", "00s", "remember", "throwback", "tbt", "history", 
                "past", "years ago", "legend", "forgotten"
            ],
            "focused_productive": [
                "focus", "productive", "work", "study", "deep work", "flow state", "timer", 
                "pomodoro", "getting things done", "gtd", "planner", "organization", "clean", 
                "tidy", "routine", "discipline"
            ],
            "aesthetic_visual": [
                "aesthetic", "satisfying", "visuals", "cinematic", "beautiful", "gorgeous", 
                "pretty", "cinematography", "editing", "vfx", "colorful", "vibrant", "dark moody", 
                "composition", "photography", "art", "design", "minimalist"
            ]
        }

        
    
    def classify_content_sync(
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

    async def classify_content(
        self,
        transcript: str,
        captions: Optional[str] = None,
        use_fast_model: bool = False
    ) -> Dict[str, Any]:
        """
        Async wrapper for compatibility with existing call sites.
        """
        return self.classify_content_sync(
            transcript=transcript,
            captions=captions,
            use_fast_model=use_fast_model
        )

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

    def extract_keywords_sync(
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

Return ONLY a JSON object in this format:
{{"keywords": ["keyword1", "keyword2", ...]}}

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
            keywords = []
            if isinstance(result, dict):
                keywords = result.get("keywords", [])
            elif isinstance(result, list):
                keywords = result

            # Ensure we return a list
            if isinstance(keywords, list):
                return [str(k).strip() for k in keywords if str(k).strip()][:max_keywords]

            return []

        except Exception as e:
            logger.error(f"Keyword extraction error: {e}")
            return self._extract_keywords_fallback(text, max_keywords)

    async def extract_keywords(
        self,
        text: str,
        max_keywords: int = 10
    ) -> List[str]:
        """
        Async wrapper for compatibility with existing call sites.
        """
        return self.extract_keywords_sync(text=text, max_keywords=max_keywords)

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
