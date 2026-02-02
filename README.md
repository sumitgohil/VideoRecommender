# VideoRecommender

A production-ready video recommendation system with AI-powered auto-tagging for Reels-like features. Designed to scale with sub-100ms recommendation latency.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          VIDEORECOMMENDER SYSTEM                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐                   │
│  │   INGESTION  │ -> │   TAGGING    │ -> │   STORAGE    │                   │
│  │   PIPELINE   │    │   PIPELINE   │    │   LAYER      │                   │
│  └──────────────┘    └──────────────┘    └──────────────┘                   │
│         │                   │                   │                            │
│         v                   v                   v                            │
│  ┌──────────────────────────────────────────────────────────┐              │
│  │              VECTOR DATABASE (Qdrant)                     │              │
│  │  - User embeddings  - Video embeddings  - Features       │              │
│  └──────────────────────────────────────────────────────────┘              │
│                                    │                                        │
│                                    v                                        │
│  ┌──────────────────────────────────────────────────────────┐              │
│  │              RECOMMENDATION ENGINE                        │              │
│  │  ┌──────────┐              ┌──────────┐                  │              │
│  │  │   USER   │              │   VIDEO  │                  │              │
│  │  │  TOWER   │              │  TOWER   │                  │              │
│  │  └────┬─────┘              └────┬─────┘                  │              │
│  │       │                         │                        │              │
│  │       └──────────┬────────────────┘                      │              │
│  │                  v                                       │              │
│  │         [Similarity Score]                              │              │
│  └──────────────────────────────────────────────────────────┘              │
│                                    │                                        │
│                                    v                                        │
│  ┌──────────────────────────────────────────────────────────┐              │
│  │         FINAL RECOMMENDATIONS (Top 5)                    │              │
│  └──────────────────────────────────────────────────────────┘              │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Features

### Auto-Tagging Pipeline
- **Visual Analysis**: CLIP-based classification for genres and moods
- **Audio Analysis**: Speech-to-text (Whisper) + audio classification
- **Text Analysis**: LLM-powered content understanding via Groq
- **Content Moderation**: Safety filtering for NSFW, violence, hate speech

### Recommendation System
- **Two-Tower Model**: Neural architecture for candidate generation
- **Vector Search**: Sub-50ms retrieval using Qdrant
- **Ranking Service**: Deep learning model for final scoring
- **Diversity Filters**: Prevents filter bubbles, ensures variety

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- FFmpeg (for video processing)

### 1. Clone and Install

```bash
cd VideoRecommender

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Start Infrastructure

```bash
# Start all services (Qdrant, Redis, PostgreSQL, API)
docker-compose -f docker/docker-compose.yml up -d

# Check services are healthy
docker-compose -f docker/docker-compose.yml ps
```

### 3. Analyze Videos

```bash
# Place sample videos in data/sample_videos/
mkdir -p data/sample_videos

# Analyze and tag videos
python scripts/analyze_videos.py data/sample_videos --recursive --store

# View results
cat data/analysis_results.json
```

### 4. Create Test Users

```bash
# Create fake users with different preferences
python scripts/generate_fake_user.py test_music_lover --preset music_lover
python scripts/generate_fake_user.py test_comedy_fan --preset comedy_fan
python scripts/generate_fake_user.py test_news_junkie --preset news_junkie
```

### 5. Test Recommendations

```bash
# Get recommendations for a user
python scripts/test_recommendations.py test_music_lover --num 5
```

### 6. Start API Server

```bash
# Start FastAPI server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

# Access API docs at http://localhost:8000/docs
```

## API Endpoints

### Recommendations

```bash
# Get personalized recommendations
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "test_music_lover",
    "num_recommendations": 5,
    "diversity_factor": 0.15
  }'
```

### Video Upload

```bash
# Upload and auto-tag a video
curl -X POST http://localhost:8000/upload \
  -F "video=@sample.mp4"
```

### Health Check

```bash
curl http://localhost:8000/health
```

## Project Structure

```
VideoRecommender/
├── src/
│   ├── api/                 # FastAPI endpoints
│   ├── ingestion/           # Video processing pipeline
│   ├── tagging/             # Auto-tagging modules
│   │   ├── visual_analyzer.py
│   │   ├── audio_analyzer.py
│   │   ├── text_analyzer.py
│   │   ├── fusion.py
│   │   └── moderation.py
│   ├── models/              # ML models
│   │   ├── two_tower.py
│   │   └── ranking_model.py
│   ├── recommendation/      # Recommendation services
│   │   ├── candidate_gen.py
│   │   ├── ranking.py
│   │   └── diversity.py
│   └── utils/               # Utilities
│       ├── config.py
│       ├── logger.py
│       └── vector_db.py
├── scripts/                 # Utility scripts
│   ├── analyze_videos.py
│   ├── generate_fake_user.py
│   └── test_recommendations.py
├── docker/                  # Docker configuration
│   ├── docker-compose.yml
│   └── Dockerfile
├── data/                    # Data directory
├── tests/                   # Tests
└── requirements.txt
```

## Configuration

Create a `.env` file from the provided example:

```bash
cp .env.example .env
# Edit .env with your API keys
```

Required environment variables:

```bash
# API Keys
GROQ_API_KEY=gsk_your_groq_api_key_here  # Get from https://console.groq.com/

# Database URLs
QDRANT_URL=http://localhost:6333
REDIS_URL=redis://localhost:6379
DATABASE_URL=postgresql://admin:secret123@localhost:5432/videorecommender

# Model Settings
EMBEDDING_DIM=512
BATCH_SIZE=32
```

## Technology Stack

| Component | Technology |
|-----------|------------|
| **Vector DB** | Qdrant |
| **Cache** | Redis |
| **Database** | PostgreSQL |
| **ML Framework** | PyTorch |
| **Video Processing** | OpenCV + FFmpeg |
| **Speech-to-Text** | Whisper |
| **LLM** | Groq |
| **API** | FastAPI |
| **Orchestration** | Docker Compose |

## Performance Targets

- **API Latency**: < 100ms p95
- **Tagging**: < 30s per video
- **Vector Search**: < 50ms for top-100
- **Scalability**: 10M users, 5M videos

## Testing

### End-to-End Test

```bash
bash scripts/quick_e2e_test.sh
```

### Unit Tests

```bash
pytest tests/
```

## Development

### Adding New Tags

Edit `src/utils/config.py` to add new genre/mood prompts:

```python
self.genre_prompts = [
    "entertainment video",
    "news broadcast",
    # Add your custom prompts here
]
```

### Customizing Weights

Adjust tag fusion weights in `src/tagging/fusion.py`:

```python
fusion = TagFusion(
    visual_weight=0.4,
    audio_weight=0.2,
    text_weight=0.4
)
```

## Deployment

### Production Docker Compose

```bash
docker-compose -f docker/docker-compose.yml --profile monitoring up -d
```
