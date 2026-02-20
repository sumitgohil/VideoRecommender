"""Text analysis using transcript processing and LLM-based classification."""
from typing import Dict, List, Optional, Any
import json
import re

from ..utils.config import config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class TextTagger:
    """
    Analyze text transcripts for content classification and keyword extraction.

    Default: Uses Groq (10-50x faster, 100x cheaper than OpenAI)
    Fallback: OpenAI if GROQ_API_KEY not set
    """

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        groq_api_key: Optional[str] = None,
        use_groq: bool = True
    ):
        """
        Initialize text tagger.

        Args:
            openai_api_key: OpenAI API key (fallback, not recommended)
            groq_api_key: Groq API key (recommended, default)
            use_groq: Whether to use Groq (default: True)
        """
        self.groq_api_key = groq_api_key or config.groq_api_key
        self.openai_api_key = openai_api_key or config.openai_api_key
        self.use_groq = use_groq

        # Try Groq first (recommended)
        if self.use_groq and self.groq_api_key:
            try:
                from .groq_analyzer import GroqTextAnalyzer
                self.groq_analyzer = GroqTextAnalyzer(api_key=self.groq_api_key)
                self.analyzer_type = "groq"
                logger.info("Using Groq for text analysis (fast & cheap!)")
            except ImportError:
                logger.warning("Groq not available, falling back to OpenAI")
                self.groq_analyzer = None
        else:
            self.groq_analyzer = None

        # Fallback to OpenAI (only if Groq is not available)
        self.api_key = self.openai_api_key

        # Only initialize OpenAI if Groq is not available
        if not self.groq_analyzer:
            self.use_llm = bool(self.api_key)

            if self.use_llm:
                try:
                    import openai
                    self.openai_client = openai.OpenAI(api_key=self.api_key)
                    self.analyzer_type = "openai"
                    logger.warning("Using OpenAI (consider using Groq for 100x cost savings)")
                except ImportError:
                    logger.warning("OpenAI library not installed. Using keyword-based classification.")
                    self.use_llm = False
                    self.openai_client = None
                    self.analyzer_type = "keyword"
            else:
                self.openai_client = None
                self.analyzer_type = "keyword"
                logger.info("Text tagger running in keyword-only mode")
        else:
            # Groq is available, don't initialize OpenAI
            self.openai_client = None
            self.use_llm = True
    # Genre keywords for pattern matching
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

        
    async def analyze_async(
        self,
        transcript: str,
        captions: Optional[str] = None,
        use_llm: bool = True
    ) -> Dict[str, Any]:
        """
        Analyze transcript for content classification (async version).

        Args:
            transcript: Video transcript text
            captions: Optional caption text
            use_llm: Whether to use LLM for classification

        Returns:
            Dictionary with genres, moods, and topics
        """
        result = {
            "genres": {},
            "moods": {},
            "topics": [],
            "language": "unknown",
            "sentiment": "neutral",
            "analyzer": self.analyzer_type
        }

        if not transcript:
            return result

        # Detect language
        result["language"] = self.detect_language(transcript)

        # Use Groq if available (recommended)
        if self.analyzer_type == "groq" and self.groq_analyzer and use_llm and len(transcript) > 20:
            try:
                llm_result = self.groq_analyzer.classify_content_sync(transcript, captions)
                result.update(llm_result)
                result["analyzer"] = "groq"
                return result
            except Exception as e:
                logger.warning(f"Groq classification failed: {e}. Using fallback.")

        # Use OpenAI if available (fallback)
        if self.analyzer_type == "openai" and use_llm and len(transcript) > 50:
            try:
                llm_result = self._classify_with_llm(transcript, captions)
                result.update(llm_result)
                result["analyzer"] = "openai"
                return result
            except Exception as e:
                logger.warning(f"OpenAI classification failed: {e}. Using fallback.")

        # Fallback to keyword-based classification
        result["genres"] = self._classify_by_keywords(transcript, self.genre_keywords)
        result["moods"] = self._classify_by_keywords(transcript, self.mood_keywords)
        result["topics"] = self._extract_topics(transcript)
        result["sentiment"] = self._analyze_sentiment(transcript)
        result["analyzer"] = "keyword"

        return result

    def analyze(
        self,
        transcript: str,
        captions: Optional[str] = None,
        use_llm: bool = True
    ) -> Dict[str, Any]:
        """
        Analyze transcript for content classification (synchronous wrapper).

        Args:
            transcript: Video transcript text
            captions: Optional caption text
            use_llm: Whether to use LLM for classification

        Returns:
            Dictionary with genres, moods, and topics
        """
        # If we have Groq analyzer, use direct sync call.
        if self.analyzer_type == "groq" and self.groq_analyzer and use_llm and len(transcript) > 20:
            try:
                llm_result = self.groq_analyzer.classify_content_sync(transcript, captions)
                result = {
                    "genres": {},
                    "moods": {},
                    "topics": [],
                    "language": self.detect_language(transcript),
                    "sentiment": "neutral",
                    "analyzer": "groq"
                }
                result.update(llm_result)
                return result
            except Exception as e:
                logger.warning(f"Groq classification failed: {e}. Using fallback.")
                # Fall through to keyword-based

        # Synchronous fallback (keyword-based or OpenAI)
        result = {
            "genres": {},
            "moods": {},
            "topics": [],
            "language": "unknown",
            "sentiment": "neutral",
            "analyzer": "keyword"
        }

        if not transcript:
            return result

        # Detect language
        result["language"] = self.detect_language(transcript)

        # Use OpenAI if available (fallback)
        if self.analyzer_type == "openai" and use_llm and len(transcript) > 50:
            try:
                llm_result = self._classify_with_llm(transcript, captions)
                result.update(llm_result)
                result["analyzer"] = "openai"
                return result
            except Exception as e:
                logger.warning(f"OpenAI classification failed: {e}. Using fallback.")

        # Fallback to keyword-based classification
        result["genres"] = self._classify_by_keywords(transcript, self.genre_keywords)
        result["moods"] = self._classify_by_keywords(transcript, self.mood_keywords)
        result["topics"] = self._extract_topics(transcript)
        result["sentiment"] = self._analyze_sentiment(transcript)

        return result

    def detect_language(self, text: str) -> str:
        """Detect language from text (simple heuristic)."""
        if not text:
            return "unknown"

        # Check for common language patterns
        if re.search(r'[àáâãäåæçèéêëìíîïðñòóôõöøùúûüýþ]', text):
            return "eu"  # European language

        # Check for non-ASCII characters
        non_ascii = sum(1 for c in text if ord(c) > 127)
        if non_ascii > len(text) * 0.3:
            return "non_english"

        return "en"

    def _classify_by_keywords(
        self,
        text: str,
        keyword_dict: Dict[str, List[str]]
    ) -> Dict[str, float]:
        """
        Classify text using keyword matching.

        Args:
            text: Text to analyze
            keyword_dict: Dictionary of category -> keywords

        Returns:
            Dictionary of category scores
        """
        text_lower = text.lower()
        scores = {}

        for category, keywords in keyword_dict.items():
            matches = sum(1 for kw in keywords if kw in text_lower)
            # Normalize by text length
            score = min(1.0, matches / (len(text.split()) * 0.1 + 1))
            scores[category] = score

        return scores

    def _extract_topics(self, text: str, max_topics: int = 5) -> List[str]:
        """Extract main topics from text."""
        # Simple noun phrase extraction
        words = re.findall(r'\b[a-z]{4,}\b', text.lower())

        # Count and return top words as topics
        from collections import Counter
        counter = Counter(words)

        # Filter out very common words
        stopwords = {
            'this', 'that', 'with', 'from', 'they', 'have', 'been', 'their',
            'what', 'when', 'where', 'there', 'would', 'could', 'should'
        }

        topics = [w for w, _ in counter.most_common(max_topics * 2)
                 if w not in stopwords][:max_topics]

        return topics

    def _analyze_sentiment(self, text: str) -> str:
        """Analyze sentiment of text."""
        positive_words = [
            'good', 'great', 'amazing', 'wonderful', 'love', 'happy',
            'best', 'beautiful', 'excellent', 'perfect'
        ]
        negative_words = [
            'bad', 'terrible', 'awful', 'hate', 'worst', 'ugly',
            'horrible', 'sad', 'pain', 'problem'
        ]

        text_lower = text.lower()

        positive_count = sum(1 for w in positive_words if w in text_lower)
        negative_count = sum(1 for w in negative_words if w in text_lower)

        if positive_count > negative_count * 1.5:
            return "positive"
        elif negative_count > positive_count * 1.5:
            return "negative"
        return "neutral"

    def _classify_with_llm(
        self,
        transcript: str,
        captions: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Use GPT-4 for text classification.

        Args:
            transcript: Video transcript
            captions: Optional captions

        Returns:
            Classification results
        """
        if not self.openai_client:
            return {}

        # Truncate transcript if too long
        max_chars = 4000
        truncated = transcript[:max_chars]

        prompt = f"""Analyze this video transcript for content classification.

Transcript:
{truncated}

{"Captions: " + captions[:500] if captions else ""}

Respond with a JSON object containing:
{{
    "genres": {{"music": 0.0-1.0, "news": 0.0-1.0, "comedy": 0.0-1.0, ...}},
    "moods": {{"happy": 0.0-1.0, "emotional": 0.0-1.0, "exciting": 0.0-1.0, ...}},
    "topics": ["topic1", "topic2", ...],
    "sentiment": "positive|negative|neutral",
    "language": "detected language"
}}

Only include genres with score > 0.3 and moods with score > 0.3.
Limit to top 5 genres and 5 moods."""

        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"}
            )

            result = json.loads(response.choices[0].message.content)
            logger.info("LLM classification successful")
            return result

        except Exception as e:
            logger.error(f"LLM classification error: {e}")
            return {}

    def extract_keywords(self, text: str, max_keywords: int = 15) -> List[str]:
        """
        Extract important keywords from text.

        Args:
            text: Text to analyze
            max_keywords: Maximum keywords to return

        Returns:
            List of keywords
        """
        # Remove URLs, mentions, special chars
        cleaned = re.sub(r'http\S+|@\w+|[^\w\s]', ' ', text)

        # Tokenize
        words = re.findall(r'\b[a-z]{3,}\b', cleaned.lower())

        # Filter stopwords
        stopwords = {
            'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can',
            'had', 'her', 'was', 'one', 'our', 'out', 'has', 'have', 'been',
            'this', 'that', 'with', 'from', 'they', 'their', 'what', 'when',
            'where', 'there', 'would', 'could', 'should', 'about', 'which'
        }

        filtered = [w for w in words if w not in stopwords]

        # Count and return top
        from collections import Counter
        counter = Counter(filtered)

        return [w for w, _ in counter.most_common(max_keywords)]

    def summarize(self, text: str, max_length: int = 150) -> str:
        """
        Create a brief summary of text.

        Args:
            text: Text to summarize
            max_length: Maximum character length

        Returns:
            Summary string
        """
        if not text:
            return ""

        # Simple extractive summary - take first and last sentences
        sentences = re.split(r'[.!?]+', text)

        if len(sentences) <= 2:
            return text[:max_length]

        summary = sentences[0].strip()
        if len(summary) < max_length and len(sentences) > 1:
            summary += "... " + sentences[-1].strip()

        return summary[:max_length] + "..." if len(summary) > max_length else summary

    def analyze_video(self, video_path: str, audio_tagger=None) -> Dict[str, Any]:
        """
        Analyze video by first getting transcript from audio.

        Args:
            video_path: Path to video file
            audio_tagger: AudioTagger instance for transcription

        Returns:
            Text analysis results
        """
        transcript = ""

        if audio_tagger:
            audio_result = audio_tagger.transcribe(video_path)
            transcript = audio_result.get("text", "")

        return self.analyze(transcript)


def create_text_tagger(**kwargs) -> TextTagger:
    """Factory function to create TextTagger instance."""
    return TextTagger(**kwargs)
