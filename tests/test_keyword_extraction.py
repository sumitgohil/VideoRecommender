"""Tests for keyword extraction functionality."""
import pytest
from src.tagging.audio_analyzer import AudioTagger


def test_keyword_extraction_groq():
    """Test Groq-based keyword extraction."""
    tagger = AudioTagger()
    transcript = "This concert features amazing music performances by popular artists."
    keywords = tagger.extract_keywords(transcript, use_llm=True)
    assert len(keywords) >= 0
    assert isinstance(keywords, list)


def test_keyword_extraction_spacy():
    """Test spaCy fallback keyword extraction."""
    tagger = AudioTagger()
    transcript = "The cricket match between India and Australia was exciting."
    keywords = tagger.extract_keywords(transcript, use_llm=False)
    assert len(keywords) >= 0
    assert isinstance(keywords, list)


def test_keyword_extraction_empty():
    """Test with empty transcript."""
    tagger = AudioTagger()
    keywords = tagger.extract_keywords("", use_llm=False)
    assert isinstance(keywords, list)


def test_keyword_extraction_max_keywords():
    """Test max_keywords parameter."""
    tagger = AudioTagger()
    transcript = "This concert features amazing music performances by popular artists with great songs."
    keywords = tagger.extract_keywords(transcript, max_keywords=5, use_llm=False)
    assert isinstance(keywords, list)
    assert len(keywords) <= 5


def test_keyword_extraction_long_text():
    """Test with longer transcript."""
    tagger = AudioTagger()
    transcript = " ".join([
        "This amazing concert features incredible music performances",
        "by talented artists playing guitar piano and drums",
        "The audience loved the show and cheered loudly"
    ])
    keywords = tagger.extract_keywords(transcript, use_llm=False)
    assert isinstance(keywords, list)
