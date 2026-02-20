# VideoRecommender

Production-oriented, multi-modal video recommendation system with:

- video understanding (visual, audio, transcript, moderation)
- vector retrieval + collaborative filtering
- adaptive hybrid ranking with diversity control
- optional SOTA recommenders (NCF, SASRec, LightGCN)
- API-first operations (upload, interactions, recommendations, evaluation)

This README is intentionally detailed. It explains what is implemented, why specific design decisions were made, how data flows through the system, and how to operate/tune it end to end.

## 1) Why This System Exists

Most recommendation systems fail for one of three reasons:

1. They only use one signal type (content-only or behavior-only).
2. They break for cold-start users/items.
3. They optimize relevance but ignore exploration/diversity.

This project addresses all three.

- Content understanding gives immediate recommendations even with little user history.
- Interaction-driven collaborative models improve relevance as usage grows.
- Adaptive hybrid fusion shifts weight between content and collaborative signals based on data confidence.
- Diversity constraints reduce repetitive recommendation lists.

In short: the system is designed to be useful early, then get smarter as interaction volume increases.

## 2) Core Design Principles

- Multi-signal relevance over single-signal heuristics.
- Graceful cold-start behavior over brittle collaborative-only logic.
- Progressive enhancement: baseline ranking works without heavy models; advanced models can be loaded when trained artifacts exist.
- Operational pragmatism: async task queue, caching, metrics, offline evaluation, and Dockerized infrastructure.

## 3) What Is Implemented Today

### 3.1 Ingestion and understanding

- Frame sampling + CLIP zero-shot genre/mood tagging (`src/tagging/visual_analyzer.py`)
- Object detection via YOLO (`src/tagging/visual_analyzer.py`)
- Audio extraction + transcription (faster-whisper / whisper) (`src/tagging/audio_analyzer.py`)
- Transcript classification and keyword extraction (Groq-first, OpenAI fallback, keyword fallback) (`src/tagging/text_analyzer.py`)
- Content moderation for NSFW/violence/hate/self-harm flags (`src/tagging/moderation.py`)
- Multi-modal tag fusion (`src/tagging/fusion.py`)

### 3.2 Recommendation stack

- Vector candidate retrieval from Qdrant (`src/recommendation/candidate_gen.py`)
- Item-based CF (`src/recommendation/collaborative.py`)
- User-based CF (`src/recommendation/collaborative.py`)
- Precomputed similarity computation (item-item, user-user Jaccard) (`src/recommendation/similarity_computer.py`)
- Adaptive hybrid fusion with cold-start logic (`src/recommendation/hybrid_fusion.py`)
- Ranking (deep model path + strong heuristic fallback) (`src/models/ranking_model.py`, `src/recommendation/ranking.py`)
- Diversity filtering and exploration injection (`src/recommendation/diversity.py`)

### 3.3 Advanced/optional models

- Neural Collaborative Filtering (GMF + MLP) (`src/recommendation/ncf_model.py`)
- SASRec sequential recommender (`src/recommendation/sequential/`)
- LightGCN graph recommender (`src/recommendation/gnn/`)
- Continuous learning orchestration (`src/continuous_learning/`)

### 3.4 Operations

- FastAPI app + endpoints (`src/api/main.py`, `src/api/interactions.py`)
- Async task queue (in-memory + Redis persistence) (`src/utils/task_queue.py`)
- Cache layer (Redis + memory fallback) (`src/utils/cache.py`)
- Metrics collector + optional Prometheus exposure (`src/utils/metrics.py`)
- Offline recommendation evaluator (`scripts/offline_evaluate.py`)

## 4) End-to-End Architecture

```mermaid
flowchart TD
  A["Video Sources\n(upload API or batch folder)"] --> B["Tagging Pipeline"]
  B --> B1["Visual\nCLIP + YOLO"]
  B --> B2["Audio\nffmpeg + faster-whisper/whisper"]
  B --> B3["Text\nGroq/OpenAI/keyword"]
  B --> B4["Moderation"]
  B1 --> C["Tag Fusion"]
  B2 --> C
  B3 --> C
  B4 --> C
  C --> D["Embedding + payload upsert"]
  D --> E[(Qdrant videos)]

  F["User Profiles\n(explicit or derived)"] --> G[(Qdrant users)]
  H["Interactions\nview/like/share/skip"] --> I[(Qdrant user_interactions)]
  I --> J["Similarity Computer\n(item-item, user-user)"]
  J --> K[(Qdrant similarity collections)]

  E --> L["Candidate Generation\n(content + trending fallback)"]
  I --> M["Collaborative Candidates\n(item/user CF)"]
  L --> N["Adaptive Hybrid Fusion"]
  M --> N
  N --> O["Ranking"]
  O --> P["Diversity Filter"]
  P --> Q["Final Recommendations"]

  R[(Redis)] --> S["Task Queue + Cache"]
  S --> Q
```

## 5) Data Flow (Two Critical Paths)

### 5.1 Ingestion path

1. Upload API or batch script receives video.
2. Visual/audio/text analyzers extract tags.
3. Tags are fused; moderation status is attached.
4. CLIP embedding is generated.
5. Video record (vector + payload) is upserted into Qdrant `videos`.

### 5.2 Recommendation path

1. User profile is loaded (or derived from interactions if missing).
2. Content candidates are retrieved via vector similarity.
3. Collaborative candidates are generated from interaction graph/statistics.
4. Hybrid fusion computes dynamic content-vs-CF weighting.
5. Ranking scores candidates.
6. Diversity filter enforces variety.
7. Response is cached with a profile-sensitive key.

## 6) Why Recommendations Are Relevant

Relevance comes from combining orthogonal signals, not from any one model.

### 6.1 Content signal quality controls

Candidate generation filters out weak payloads before ranking:

- rejects unsafe items (`safe == false`)
- requires taxonomy (`genres`/`topics`/`keywords`)
- requires identity (`title`/`video_name`/`filename`)

This prevents low-information vectors from polluting top-K.

### 6.2 Behavior signal quality controls

Interaction strength is not binary. It is converted into a bounded implicit score:

`rating_score = clip(0, 1, 0.5*completion + 0.3*liked + 0.2*shared + 0.1*clicked - 0.2*skipped + 0.1*min(watch_duration/300,1))`

This reduces noisy click-only bias and gives stronger weight to completion quality.

### 6.3 Adaptive fusion instead of static mixing

`HybridFusion` computes CF weight dynamically:

- New user (`interactions < cold_start_threshold`): CF weight = `0.0`
- Growing user (`cold_start_threshold <= interactions < 20`): gradual CF ramp-up
- Mature user: adjust by average item interaction density

This avoids forcing collaborative signals when they are statistically weak.

### 6.4 Ranking + mismatch penalties

Fallback ranking (`RankingService._simple_ranking`) adds:

- genre/mood alignment bonuses
- popularity/confidence/recency boosts
- preference-mismatch penalties for clearly irrelevant items

This produces robust ranking even when no trained ranker is loaded.

### 6.5 Diversity without random degradation

`DiversityFilter` prevents monotony with constraints (`max_same_genre`, `max_same_creator`, `max_same_mood`) and optional exploration boost for low-overlap items.

Result: still relevant, but not repetitive.

### 6.6 Safety and NSFW filtering

The system includes a moderation layer designed to prevent unsafe items from being recommended.

`ContentModerator` checks visual frames and transcript content for `nsfw`, `violence`, `hate_speech`, and `self_harm`.

Moderation outputs include:

- `safe` (boolean)
- `flags` (detected categories)
- `categories.<type>.confidence` (per-category confidence)

Enforcement in recommendation retrieval:

- candidate generation explicitly rejects any item where payload has `safe == false` (`CandidateGenerator._has_useful_metadata`).

Configurable thresholds:

- `NSFW_THRESHOLD` (default `0.5`)
- `VIOLENCE_THRESHOLD` (default `0.5`)

## 7) Recommendation Algorithms in This Repo

### 7.1 Content-based retrieval (always available)

- User embedding from explicit affinities or derived interaction history
- Qdrant vector search with strict pass first (`score_threshold=0.1`)
- Broadened recall fallback (`score_threshold=0.0`, larger limit)
- Trending backfill if candidate pool is still thin

Trending score uses interaction statistics:

`0.65*avg_rating + 0.25*min(count/20,1) + 0.10*completion_rate`

### 7.2 Item-based collaborative filtering

For each positively interacted source item:

- fetch similar items from precomputed similarities (or content fallback)
- accumulate weighted score = `similarity * user_rating`
- normalize by similarity mass

### 7.3 User-based collaborative filtering

- build neighbor set by Jaccard overlap over liked items
- aggregate neighbor ratings weighted by user-user similarity

### 7.4 Similarity computation (offline/online helper)

`SimilarityComputer` builds co-watch co-occurrence matrix and computes Jaccard similarities for:

- item-item neighbors
- user-user neighbors

Stored in dedicated Qdrant collections for fast retrieval.

### 7.5 NCF (optional training path)

`NCFModel` combines:

- GMF path (element-wise user-item embedding interaction)
- MLP path (deep nonlinear interaction modeling)
- fusion head with sigmoid output

Training script: `scripts/train_cf_models.py` (mode `ncf` or `all`).

### 7.6 SASRec (optional)

Implemented in `src/recommendation/sequential/`:

- Transformer-style self-attention over interaction sequences
- causal masking
- positional encoding

Endpoints activate when model artifacts exist in `models/sasrec/`.

### 7.7 LightGCN (optional)

Implemented in `src/recommendation/gnn/`:

- graph propagation without nonlinear feature transforms
- layer aggregation with learnable alpha weights
- user-item dot-product scoring

Endpoints activate when `models/lightgcn/` artifacts are available.

## 8) Data Model and Storage

### 8.1 Qdrant collections

- `videos`: video embeddings + metadata payload
- `users`: user embeddings + affinity payload
- `user_interactions`: interaction events (payload + placeholder vectors)
- `item_similarities`: precomputed item neighbors
- `user_similarities`: precomputed user neighbors

### 8.2 Video payload (typical)

```json
{
  "video_id": "uuid-or-external-id",
  "title": "my video title",
  "filename": "my_video.mp4",
  "video_path": "data/raw/...",
  "genres": {"music": 0.72},
  "moods": {"happy": 0.66},
  "topics": ["guitar", "live performance"],
  "keywords": ["acoustic", "cover", "studio"],
  "objects": ["person", "guitar"],
  "transcript": "...",
  "transcript_language": "en",
  "safe": true,
  "uploaded_at": "2026-02-20T...Z",
  "upload_date": "2026-02-20T...Z"
}
```

### 8.3 User profile payload

```json
{
  "user_id": "demo_user",
  "genre_affinity": {"music": 0.9, "entertainment": 0.7},
  "mood_affinity": {"happy": 0.8, "energetic": 0.7},
  "profile_source": "derived_from_interactions",
  "profile_updated_at": "2026-02-20T...Z"
}
```

### 8.4 Interaction payload

```json
{
  "user_id": "demo_user",
  "video_id": "video_123",
  "interaction_type": "view",
  "watch_duration": 42.0,
  "completion_rate": 0.7,
  "liked": true,
  "shared": false,
  "clicked": true,
  "skipped": false,
  "rating_score": 0.79,
  "watched_at": "2026-02-20T...Z"
}
```

## 9) Project Structure

```text
VideoRecommender/
├── src/
│   ├── api/                    # FastAPI endpoints and orchestration
│   ├── tagging/                # Visual/audio/text analysis + fusion + moderation
│   ├── recommendation/         # Candidate gen, CF, fusion, ranking, diversity
│   ├── models/                 # Ranking model and NCF modules
│   ├── continuous_learning/    # Registry/scheduler/pipeline/online learning
│   └── utils/                  # Config, vector DB, cache, metrics, task queue
├── scripts/
│   ├── analyze_videos.py
│   ├── generate_fake_user.py
│   ├── test_recommendations.py
│   ├── offline_evaluate.py
│   ├── train_cf_models.py
│   ├── train_sasrec.py
│   ├── train_lightgcn.py
│   └── quick_e2e_test.sh
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── data/
│   ├── sample_videos/
│   ├── raw/
│   └── users/
└── tests/
```

## 10) Setup

### 10.1 Prerequisites

- Python 3.11+
- Docker + Docker Compose
- ffmpeg (if running local without Docker)

### 10.2 Environment

```bash
cp .env.example .env
```

Required/important keys:

- `GROQ_API_KEY` (recommended for fast transcript classification/keywords)
- `QDRANT_URL`
- `REDIS_URL`
- `DATABASE_URL`

Performance-sensitive keys:

- `AUDIO_MAX_DURATION_SECONDS`
- `AUDIO_FEATURE_MAX_DURATION_SECONDS`
- `TRANSCRIPTION_BACKEND`
- `FASTER_WHISPER_MODEL_SIZE`
- `FASTER_WHISPER_CPU_THREADS`
- `YOLO_MAX_FRAMES`
- `TASK_QUEUE_WORKERS`
- `ENABLE_RECOMMENDATION_CACHE`

Safety keys:

- `NSFW_THRESHOLD`
- `VIOLENCE_THRESHOLD`

### 10.3 Docker quick start

```bash
docker compose -f docker/docker-compose.yml up -d --build
curl -sS http://127.0.0.1:8000/health
```

Open API docs:

- http://127.0.0.1:8000/docs

### 10.4 Local quick start

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Run infra (Qdrant/Redis/Postgres) separately, typically via Docker.

## 11) End-to-End Usage

### 11.1 Analyze and ingest videos

```bash
python scripts/analyze_videos.py data/sample_videos --store --output data/analysis_results.json
```

Useful speed flags:

```bash
python scripts/analyze_videos.py data/sample_videos \
  --store \
  --max-frames 6 \
  --yolo-frames 1 \
  --skip-moderation \
  --no-keyword-llm
```

Use `--skip-moderation` only for speed experiments. For production ingest, keep moderation enabled so `safe` and `flags` are stored with each video payload.

### 11.2 Create users

```bash
python scripts/generate_fake_user.py demo_music --preset music_lover --history 20 --store
```

Or API:

```bash
curl -X POST http://127.0.0.1:8000/users \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "demo_user",
    "genre_affinity": {"music": 0.9, "entertainment": 0.7},
    "mood_affinity": {"happy": 0.8, "energetic": 0.7}
  }'
```

### 11.3 Track interactions

```bash
curl -X POST http://127.0.0.1:8000/interactions/track \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "demo_user",
    "video_id": "<video_id>",
    "interaction_type": "view",
    "watch_duration": 45,
    "completion_rate": 0.75,
    "liked": true,
    "clicked": true
  }'
```

### 11.4 Get recommendations

Hybrid (main endpoint):

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "demo_user",
    "num_recommendations": 5,
    "diversity_factor": 0.15
  }'
```

Collaborative-only:

```bash
curl -sS "http://127.0.0.1:8000/recommend/collaborative/demo_user?num_recommendations=10"
```

### 11.5 Evaluate quality offline

```bash
python scripts/offline_evaluate.py --mode hybrid --k 5 --max-users 200 --json-out data/offline_eval.json
```

Metrics reported:

- Precision@K
- Recall@K
- NDCG@K
- HitRate@K
- Catalog coverage
- Intra-list diversity

### 11.6 Smoke test recommendations

```bash
python scripts/test_recommendations.py demo_user --mode hybrid --num 5
```

## 12) API Surface (High-Level)

### System

- `GET /health`
- `GET /metrics`

### Content/video

- `POST /upload`
- `GET /videos`
- `GET /videos/{video_id}`
- `GET /tasks/queue/stats`
- `GET /tasks/{task_id}`
- `POST /videos/{video_id}/analyze-enhanced`
- `GET /videos/{video_id}/keyframes`

### Users

- `POST /users`
- `GET /users/{user_id}`

### Interactions

- `POST /interactions/track`
- `POST /interactions/track-batch`
- `GET /interactions/user/{user_id}`
- `GET /interactions/item/{video_id}`
- `GET /interactions/user/{user_id}/top-rated`
- `GET /interactions/item/{video_id}/stats`
- `GET /interactions/user/{user_id}/count`
- `DELETE /interactions/user/{user_id}`

### Recommendations

- `POST /recommend`
- `GET /recommend/collaborative/{user_id}`
- `GET /similarity/items/{video_id}`
- `GET /user/{user_id}/cold-start`
- `POST /compute-similarities`

### Optional advanced models

- `POST /recommend/sequential`
- `POST /recommend/session`
- `GET /users/{user_id}/session`
- `DELETE /users/{user_id}/session`
- `POST /recommend/gnn`
- `GET /videos/{video_id}/similar/gnn`
- `GET /users/{user_id}/recommendations/{video_id}/explain/gnn`

### Continuous learning

- `GET /continuous-learning/status`
- `POST /continuous-learning/train`
- `GET /continuous-learning/models`
- `GET /continuous-learning/models/{model_id}`
- `POST /continuous-learning/rollback`

## 13) Training Advanced Models

### 13.1 Collaborative models / NCF

```bash
python scripts/train_cf_models.py --mode all --epochs 20 --similarity-top-k 50
```

### 13.2 SASRec

```bash
python scripts/train_sasrec.py --data_dir data/sequences --output_dir models/sasrec
```

### 13.3 LightGCN

```bash
python scripts/train_lightgcn.py --data_dir data/interactions --output_dir models/lightgcn
```

Once model artifacts exist at expected paths, API startup attempts auto-loading and exposes advanced endpoints.

## 14) Performance: Why It Feels Slow and How to Speed It Up

### 14.1 Main latency driver

For video tagging, transcription is usually the dominant cost, not vector DB writes.

Typical pipeline cost order:

1. Audio transcription (largest)
2. Visual model inference
3. Object detection (depends on `YOLO_MAX_FRAMES`)
4. LLM keyword/classification calls
5. Embedding + upsert (usually smaller)

### 14.2 High-impact speed levers

- Lower `AUDIO_MAX_DURATION_SECONDS` (biggest practical gain)
- Keep `FASTER_WHISPER_MODEL_SIZE` at `tiny` or `base`
- Reduce `YOLO_MAX_FRAMES`
- Disable optional heavy stages for batch ingest (`--skip-moderation`, `--no-keyword-llm`, `--skip-embedding` when acceptable)
- Increase `TASK_QUEUE_WORKERS` for throughput (not single-task latency)
- Keep model instances warm (`LAZY_LOAD_TAGGING_MODELS=true` improves startup, but first request pays load cost)

### 14.3 Throughput strategy

- Use async upload + queue for background ingestion.
- Batch analyze with `scripts/analyze_videos.py` and only then run recommendation tests.
- Enable recommendation cache for repeated profile requests.

## 15) Quality Evaluation and Iteration Loop

Use this cycle repeatedly:

1. Ingest and tag more videos with rich metadata.
2. Collect interaction events (watch duration/completion/likes/skips).
3. Recompute similarities.
4. Run offline eval and compare metrics.
5. Tune fusion/diversity/feature weights.
6. Retrain optional advanced models when data volume is sufficient.

Minimal command sequence:

```bash
python scripts/analyze_videos.py data/sample_videos --store --output data/analysis_results_latest.json
python scripts/offline_evaluate.py --mode hybrid --k 5 --max-users 200 --json-out data/offline_eval_hybrid.json
```

## 16) Known Gaps and Caveats

- `docker/docker-compose.yml` includes a `worker` profile command (`python -m src.ingestion.batch_processor`) but `src/ingestion/` is not present in the current tree. Treat that worker profile as placeholder unless you add that module.
- Advanced recommender endpoints return `503` until corresponding trained models are present.
- If CLIP/transcription dependencies are unavailable, some analyzers fall back to weaker heuristics/dummy outputs, which will reduce recommendation quality.
- `scripts/analyze_videos.py` writes moderation (`safe`, `flags`) into the stored payload, but the current `/upload?auto_tag=true` API processing path does not persist moderation flags yet. If strict safety gating is required, ingest via script path or extend API pipeline to call `ContentModerator` before upsert.

## 17) Testing

Run focused tests:

```bash
pytest -q tests/test_keyword_extraction.py tests/test_collaborative_filtering.py
```

Quick stack sanity:

```bash
bash scripts/quick_e2e_test.sh
```

`tests/test_object_detection.py` can be slow or unstable in constrained environments; run it independently when needed.

## 18) Troubleshooting

### API unhealthy

```bash
docker compose -f docker/docker-compose.yml ps
docker compose -f docker/docker-compose.yml logs --tail=200 api
```

### No recommendations returned

- Verify videos exist: `GET /videos`
- Verify user exists or interactions are present
- Check payload quality (`title`, `genres/topics/keywords`, `safe`)

### Recommendations feel irrelevant

- Ensure transcripts/keywords are actually populated (LLM key configured)
- Track richer interactions (completion, skips, likes, watch duration)
- Recompute similarities (`POST /compute-similarities`)
- Run offline eval and compare hybrid vs content/cf modes

### Processing is too slow

- Reduce audio duration and frame counts
- Prefer faster-whisper `tiny/base`
- Use queue workers for ingestion throughput

## 19) Security and Production Hardening

Before production:

- lock down CORS allow-list
- add auth on write endpoints (`/upload`, `/users`, `/interactions/*`)
- add strict rate limiting and request quotas
- isolate secrets in managed secret store
- enforce observability and alerting on errors/latency

## 20) License

Define and add your repository license before public distribution.
