# Testing Guide for VideoRecommender

This guide shows how to test the entire system using scripts and API.

## Quick Setup

```bash
# Navigate to project
cd VideoRecommender

# Start infrastructure (if not running)
docker-compose -f docker/docker-compose.yml up -d qdrant redis

# Start API server (in separate terminal)
uvicorn src.api.main:app --host localhost --port 8000 --reload
```

---

## 📜 Available Scripts

### 1. Analyze Videos - Tag and Store Videos

**Purpose:** Analyze video files, generate tags/genres/moods, and store in Qdrant

```bash
# Basic usage - analyze all videos in a folder
python scripts/analyze_videos.py data/sample_videos

# Store results in Qdrant
python scripts/analyze_videos.py data/sample_videos --store

# Save results to JSON
python scripts/analyze_videos.py data/sample_videos --output results.json

# Recursive folder search
python scripts/analyze_videos.py data/sample_videos --recursive

# Continue even if some videos fail
python scripts/analyze_videos.py data/sample_videos --skip-errors
```

**Example Output:**
```
🎬 Found 14 video(s) to process

============================================================
Analyzing: video.mp4
============================================================
  [1/5] Analyzing visuals...
       Found 20 genres, 12 moods
  [2/5] Analyzing audio...
       Audio type: mixed
  [3/5] Analyzing transcript...
       Language: en
       Using Groq for text analysis (fast & cheap!)
  [4/5] Checking content safety...
  [5/5] Fusing all tags...
  [6/6] Generating embedding...

  📋 TAGS:
  🎬 Genres:
     music            ████████ 0.55
  🎭 Moods:
     happy            ██████ 0.50

  ✅ Stored in Qdrant with ID: 7609790781622254925
```

---

### 2. Generate Fake Users - Create Test Users

**Purpose:** Create test users with specific preferences for testing recommendations

```bash
# Create user with preset
python scripts/generate_fake_user.py test_user --preset music_lover

# Specify number of history items
python scripts/generate_fake_user.py test_user --preset music_lover --history 50

# Specify time period
python scripts/generate_fake_user.py test_user --preset comedy_fan --history 30 --days 7

# Save to custom location
python scripts/generate_fake_user.py test_user --preset comedy_fan --output custom/path/user.json

# Store in Qdrant (creates user embedding)
python scripts/generate_fake_user.py test_user --preset music_lover --store
```

**Available Presets:**
- `music_lover` - Loves music, dance, upbeat content
- `comedy_fan` - Loves comedy, humor, funny content
- `news_junkie` - Prefers news, serious content
- `fitness_enthusiast` - Workout, health content
- `cooking_fan` - Recipes, food content
- `tech_geek` - Technology, science content

**Example Output:**
```
============================================================
👤 Generating Fake User: test_user
============================================================
📋 Preset: music_lover
📝 Description: Loves music videos and upbeat content

📊 User Profile:
   User ID: test_user

   🎬 Genre Affinity:
      music            ███████████████████ 0.90
      dance            ██████████████ 0.70
      entertainment    ████████████ 0.60

   🎭 Mood Affinity:
      happy            █████████████████ 0.85
      exciting         ████████████████ 0.80
      energetic        ███████████████ 0.75

   📈 Statistics:
      Total Videos:     30
      Total Watch Time: 14 min
      Total Likes:      0
      Total Shares:     2
      Avg Completion:   81%
```

---

### 3. Test Recommendations - Get Recommendations for Users

**Purpose:** Test the recommendation system for a specific user

```bash
# Get 5 recommendations (default)
python scripts/test_recommendations.py test_user

# Get specific number of recommendations
python scripts/test_recommendations.py test_user --num 2

# Save results to file
python scripts/test_recommendations.py test_user --num 5 --output recommendations.json

# Verbose output
python scripts/test_recommendations.py test_user --num 5 --verbose
```

**Example Output:**
```
============================================================
🎯 Getting Recommendations for: test_user
============================================================

👤 User Context:
   Total videos watched: 30
   Total watch time: 14 minutes

   Top Genre Interests:
      • entertainment: 51%
      • comedy: 26%
      • music: 15

🔄 Fetching recommendations...
   [1/3] Generating candidates (vector search)...
       Found 14 candidates
   [2/3] Ranking candidates...
       Ranked 14 candidates
   [3/3] Applying diversity filters...

============================================================
📺 YOUR RECOMMENDATIONS
============================================================

  1. video.mp4
     Score: [████████████████████████] 0.81
     Genre: music | Mood: happy
     Why: Because you like music and you enjoy happy content

  2. funny_clip.mp4
     Score: [███████████████████████] 0.79
     Genre: comedy | Mood: funny
     Why: Because matches your interest in comedy
```

---

## 🌐 API Endpoints

### Start the API Server

```bash
# Terminal 1: Start API
uvicorn src.api.main:app --host localhost --port 8000 --reload

# Terminal 2: Test endpoints
curl http://localhost:8000/health
```

### Available Endpoints

#### 1. Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "components": {
    "vector_db": "initialized",
    "candidate_gen": "initialized",
    "ranking_service": "initialized",
    "tagging": "initialized"
  }
}
```

#### 2. Get Recommendations

```bash
# Basic recommendation request
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "test_user",
    "num_recommendations": 5
  }'
```

**Response:**
```json
{
  "user_id": "test_user",
  "recommendations": [
    {
      "video_id": "7609790781622254925",
      "video_name": "music_video.mp4",
      "score": 0.81,
      "genres": {"music": 0.55},
      "moods": {"happy": 0.50},
      "reason": "Based on your interest in music"
    }
  ],
  "candidates_considered": 14
}
```

#### 3. Upload & Tag Video

```bash
# Upload video file
curl -X POST http://localhost:8000/upload \
  -F "video=@/path/to/video.mp4" \
  -F "user_id=test_user"
```

**Response:**
```json
{
  "video_id": "7609790781622254925",
  "status": "analyzing",
  "message": "Video uploaded and queued for analysis"
}
```

#### 4. Get All Videos

```bash
# List all videos
curl http://localhost:8000/videos
```

#### 5. Get Specific Video

```bash
# Get video details
curl http://localhost:8000/videos/7609790781622254925
```

#### 6. Create User

```bash
curl -X POST http://localhost:8000/users \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "new_user",
    "genre_affinity": {
      "music": 0.9,
      "comedy": 0.7
    },
    "mood_affinity": {
      "happy": 0.85,
      "funny": 0.80
    }
  }'
```

#### 7. Get User Profile

```bash
# Get user details
curl http://localhost:8000/users/test_user
```

---

## 🔄 Common Workflows

### Workflow 1: Test Complete Pipeline

```bash
# 1. Start services
docker-compose -f docker/docker-compose.yml up -d qdrant redis
uvicorn src.api.main:app --host localhost --port 8000

# 2. Analyze and store videos
python scripts/analyze_videos.py data/sample_videos --store

# 3. Create test user
python scripts/generate_fake_user.py music_fan --preset music_lover --store

# 4. Get recommendations
python scripts/test_recommendations.py music_fan --num 5

# 5. Test via API
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "music_fan", "num_recommendations": 2}'
```

### Workflow 2: Test Different User Types

```bash
# Music lover
python scripts/generate_fake_user.py user_music --preset music_lover --store
python scripts/test_recommendations.py user_music --num 3

# Comedy fan
python scripts/generate_fake_user.py user_comedy --preset comedy_fan --store
python scripts/test_recommendations.py user_comedy --num 3

# News junkie
python scripts/generate_fake_user.py user_news --preset news_junkie --store
python scripts/test_recommendations.py user_news --num 3
```

### Workflow 3: Upload New Video & Test Recommendations

```bash
# 1. Upload video
curl -X POST http://localhost:8000/upload \
  -F "video=@my_video.mp4" \
  -F "user_id=test_user"

# 2. Get recommendations (should include new video if relevant)
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "test_user", "num_recommendations": 5}'
```

---

## 🔍 Debugging & Troubleshooting

### Check Qdrant Collections

```bash
# Check videos collection
curl "http://localhost:6333/collections/videos" | python -m json.tool

# Check users collection
curl "http://localhost:6333/collections/users" | python -m json.tool

# Get video count
python3 << 'EOF'
import requests
r = requests.get("http://localhost:6333/collections/videos")
data = r.json()
print(f"Videos: {data['result']['points_count']}")
print(f"Vector dim: {data['result']['config']['params']['vectors']['size']}")
EOF
```

### View All Videos in Qdrant

```python
python3 << 'EOF'
import sys
sys.path.insert(0, '.')
from src.utils.vector_db import VectorDBClient

db = VectorDBClient()
results, _ = db.scroll_videos(limit=100)

for r in results:
    payload = r.payload
    print(f"ID: {r.id}")
    print(f"  Name: {payload.get('video_name')}")
    print(f"  Genres: {payload.get('genres', {})}")
    print(f"  Moods: {payload.get('moods', {})}")
    print()
EOF
```

### Test Groq API

```python
python3 << 'EOF'
import os
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
response = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[{"role": "user", "content": "Classify this: funny cat video"}]
)
print(response.choices[0].message.content)
EOF
```

### Check API Logs

```bash
# API logs will show in the terminal where uvicorn is running
# Look for:
# - Request logs
# - Error messages
# - Performance metrics
```

---

## 📊 Quick Reference

### Scripts Summary

| Script | Purpose | Key Flags |
|--------|---------|-----------|
| `analyze_videos.py` | Tag & store videos | `--store`, `--output`, `--recursive` |
| `generate_fake_user.py` | Create test users | `--preset`, `--history`, `--store` |
| `test_recommendations.py` | Test recommendations | `--num`, `--output`, `--verbose` |

### API Endpoints Summary

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Check API health |
| `/recommend` | POST | Get recommendations |
| `/upload` | POST | Upload & tag video |
| `/videos` | GET | List all videos |
| `/videos/{id}` | GET | Get video details |
| `/users` | POST | Create user |
| `/users/{id}` | GET | Get user profile |

### User Presets

| Preset | Genre Focus | Mood Focus |
|--------|-------------|------------|
| `music_lover` | music, dance | happy, exciting, energetic |
| `comedy_fan` | comedy, entertainment | funny, happy |
| `news_junkie` | news, politics | serious, informative |
| `fitness_enthusiast` | fitness, sports | inspirational, energetic |
| `cooking_fan` | cooking, food | calm, happy |
| `tech_geek` | tech, science | informative, exciting |

---

## 🚀 Quick Test Commands

```bash
# Complete test in one go
echo "=== Testing VideoRecommender ==="

echo "1. Analyzing videos..."
python scripts/analyze_videos.py data/sample_videos --store --output /tmp/analysis.json

echo "2. Creating test user..."
python scripts/generate_fake_user.py quick_test --preset music_lover --store

echo "3. Getting recommendations..."
python scripts/test_recommendations.py quick_test --num 2

echo "4. Testing API..."
curl -s -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "quick_test", "num_recommendations": 2}' | python -m json.tool

echo "=== Test Complete ==="
```
