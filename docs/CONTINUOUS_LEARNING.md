# Continuous Learning System - Documentation

## Overview

The continuous learning system enables automatic model retraining as new user interactions arrive. The system supports both **periodic scheduled training** and **online/incremental learning**.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│              Continuous Learning Orchestrator                      │
│                                                                         │
│  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐   │
│  │ Model Registry  │  │ Training         │  │ Data Pipeline  │   │
│  │                 │  │ Scheduler       │  │                │   │
│  │ - Versioning    │  │                 │  │ - Seq data     │   │
│  │ - Promotion     │  │ - SASRec: daily │  │ - Graph data   │   │
│  │ - Rollback      │  │ - LightGCN: wkly│  │ - Caching      │   │
│  └────────────────┘  └────────────────┘  └────────────────┘   │
│                                                                         │
│  ┌────────────────┐  ┌────────────────┐                           │
│  │ Online Learning │  │ Training        │                           │
│  │                 │  │ Pipeline        │                           │
│  │ - SASRec        │  │ - Full retrain   │                           │
│  │ - LightGCN      │  │ - Validation    │                           │
│  │ - Real-time     │  │ - Registration │                           │
│  └────────────────┘  └────────────────┘                           │
└─────────────────────────────────────────────────────────────────┘
                                  │
                    New Interactions
                    (from users)
```

## Components

### 1. Model Registry (`model_registry.py`)

Manages model versions, deployment status, and metadata.

**Features:**
- Version tracking (v1, v2, v3...)
- Deployment states: training → trained → staged → deployed → archived
- Model promotion and rollback
- Metric tracking for each version

**Key Methods:**
```python
# Register a trained model
model_id = registry.register_model(
    model_type=ModelType.SASREC,
    version=1,
    metrics={"recall@10": 0.25},
    config={...},
    model_path="models/sasrec/best_model.pt"
)

# Deploy a model to production
registry.deploy_model(model_id)

# Rollback to previous version
registry.rollback_model(ModelType.SASREC, to_version=2)
```

### 2. Training Scheduler (`training_scheduler.py`)

Schedules and triggers periodic model retraining.

**Default Schedules:**
- **SASRec**: Every 24 hours (daily)
- **LightGCN**: Every 7 days (weekly)

**Key Methods:**
```python
# Add a schedule
scheduler.add_schedule(
    model_type=ModelType.SASREC,
    schedule_type=ScheduleType.DAILY,
    interval_hours=24,
    min_samples=1000
)

# Trigger manual training
await scheduler.trigger_training(ModelType.SASREC)
```

### 3. Data Pipeline (`data_pipeline.py`)

Prepares training data from the interaction store.

**Features:**
- Sequential data extraction for SASRec
- User-item interaction graph for LightGCN
- Train/val/test splitting
- Data caching for efficiency
- Incremental data extraction (last N hours)

### 4. Training Pipeline (`training_pipeline.py`)

Orchestrates the complete training process.

**Features:**
- Data preparation
- Model training
- Validation
- Model registration
- Automatic staging

### 5. Online Learning (`online_learning.py`)

Real-time model updates as new interactions arrive.

**Features:**
- Interaction buffering (sliding window)
- Incremental gradient updates
- Triggers full retrain when needed

**How It Works:**
1. New interactions arrive
2. Added to buffer (max 10,000 interactions)
3. Every 100 interactions, do incremental updates
4. Every 10 incremental updates, trigger full retrain

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/continuous-learning/status` | GET | Get system status |
| `/continuous-learning/train` | POST | Manually trigger training |
| `/continuous-learning/models` | GET | List all model versions |
| `/continuous-learning/models/{model_id}` | GET | Get model details |
| `/continuous-learning/rollback` | POST | Rollback to previous version |

## Usage Examples

### Check System Status

```bash
curl http://localhost:8000/continuous-learning/status
```

**Response:**
```json
{
  "running": true,
  "online_learning_enabled": true,
  "periodic_training_enabled": true,
  "scheduler_status": {
    "schedules": {
      "sasrec": {
        "schedule_type": "daily",
        "next_run": "2024-01-16T03:00:00Z"
      },
      "lightgcn": {
        "schedule_type": "weekly",
        "next_run": "2024-01-21T03:00:00Z"
      }
    }
  },
  "training_recommendations": {
    "immediate": ["sasrec"],
    "soon": [],
    "scheduled": [...]
  }
}
```

### Trigger Manual Training

```bash
curl -X POST http://localhost:8000/continuous-learning/train \
  -H "Content-Type: application/json" \
  -d '{"model_type": "sasrec", "force": true}'
```

**Response:**
```json
{
  "status": "training_started",
  "model_type": "sasrec",
  "model_id": "sasrec_v5_1705374800",
  "message": "Training started for sasrec"
}
```

### List Models

```bash
curl http://localhost:8000/continuous-learning/models
```

### Rollback Model

```bash
curl -X POST http://localhost:8000/continuous-learning/rollback \
  -H "Content-Type: application/json" \
  -d '{"model_type": "sasrec", "to_version": 4}'
```

## Training Data Format

### For SASRec (Sequential)

Create file at `data/sequences/sequences.txt`:
```
1,5,23,45,67,89
2,3,4,5,6,7,8,9
10,11,12,13,14
```
Each line = user's interaction sequence (comma-separated item IDs).

### For LightGCN (Graph)

Create file at `data/interactions/interactions.txt`:
```
user_1,item_101
user_1,item_205
user_2,item_101
user_2,item_305
```
Each line = `user_id,item_id[,rating]`

## Configuration

### Schedules

Edit via API or code:

```python
# SASRec - train every 12 hours with 500 min samples
continuous_learning.scheduler.add_schedule(
    model_type=ModelType.SASREC,
    schedule_type=ScheduleType.INTERVAL,
    interval_hours=12,
    min_samples=500
)

# LightGCN - train every 3 days
continuous_learning.scheduler.add_schedule(
    model_type=ModelType.LIGHTGCN,
    schedule_type=ScheduleType.INTERVAL,
    interval_hours=72,
    min_samples=2000
)
```

### Online Learning Buffer Size

```python
# Smaller buffer = more frequent updates, higher overhead
# Larger buffer = less frequent updates, better batching

continuous_learning.setup_online_learning(
    sasrec_model=sasrec_model,
    lightgcn_model=lightgcn_model
)

# Customize buffer size per model
continuous_learning._online_buffers[ModelType.SASREC] = create_online_buffer(max_size=5000)
```

## Production Deployment

### 1. Initial Training

```bash
# Train initial models
python scripts/train_sasrec.py --num_epochs 50 --output_dir models/sasrec/
python scripts/train_lightgcn.py --num_epochs 100 --output_dir models/lightgcn/

# Models will be auto-loaded on API restart
```

### 2. Enable Continuous Learning

The system starts automatically when the API starts if models are found:

```python
# In src/api/main.py startup_event:
if CONTINUOUS_LEARNING_AVAILABLE:
    continuous_learning = create_continuous_learning_orchestrator()
    await continuous_learning.start()
```

### 3. Monitor Training

```bash
# Check status
curl http://localhost:8000/continuous-learning/status

# View models
curl http://localhost:8000/continuous-learning/models

# Check health (includes continuous learning status)
curl http://localhost:8000/health
```

### 4. Manual Retraining

Trigger on-demand training after:
- Major data import
- Feature changes
- Poor model performance

```bash
curl -X POST http://localhost:8000/continuous-learning/train \
  -d '{"model_type": "sasrec", "force": true}'
```

### 5. Model Promotion

New models are automatically **staged** after training. Manually promote to production:

```bash
# First, get the model ID from /models
curl http://localhost:8000/continuous-learning/models

# Then promote it (need to implement this endpoint)
curl -X POST http://localhost:8000/continuous-learning/promote \
  -d '{"model_id": "sasrec_v5_1705374800", "model_type": "sasrec"}'
```

### 6. Rollback

If a new model performs poorly, quickly rollback:

```bash
curl -X POST http://localhost:8000/continuous-learning/rollback \
  -d '{"model_type": "sasrec", "to_version": 4}'
```

## Training Flow

```
┌────────────────────────────────────────────────────────────────┐
│                    Training Trigger                              │
│                  (Time or Manual)                               │
└────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────┐
│                    Data Preparation                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │ Extract      │  │ Build        │  │ Split        │     │
│  │ last week's  │─▶│ interaction │─▶│ train/val/   │     │
│  │ interactions │  │ graph        │  │ test         │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────┐
│                       Model Training                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │ Initialize  │  │ Train for N   │  │ Validate    │     │
│  │ model       │  │ epochs       │  │ metrics     │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────┐
│                     Model Registration                          │
│  - Assign version number                                              │
│  - Save metrics                                                        │
│  - Store model file                                                   │
│  - Stage for deployment                                               │
└────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────┐
│                   (Optional) Promotion                            │
│  - Deploy to production                                                │
│  - Update recommenders to use new model                            │
│  - Keep old model for rollback                                       │
└────────────────────────────────────────────────────────────────┘
```

## Online Learning Flow

```
User Interaction
       │
       ▼
┌────────────────────────────────────────────────────┐
│  Add to Buffer                                         │
│  ┌──────────────────────────────────────────────┐    │
│  │ Global Buffer (10K interactions)              │    │
│  │                                            │    │
│  │ [user1, videoA, 1.0]                        │    │
│  │ [user1, videoB, 0.8]                        │    │
│  │ [user2, videoA, 1.0]                        │    │
│  │ ...                                        │    │
│  └──────────────────────────────────────────────┘    │
└────────────────────────────────────────────────────┘
       │
       ▼
┌────────────────────────────────────────────────────┐
│  Check Update Interval (every 100 interactions)      │
│                                                      │
│  Yes ──────▶ Incremental Update (3 gradient steps) │
│                                                      │
│  Every 10th ──▶ Check if full retrain needed         │
│                                                      │
│  Yes ──────▶ Trigger full retraining               │
└────────────────────────────────────────────────────┘
```

## Files Created

| File | Lines | Purpose |
|------|-------|---------|
| `src/continuous_learning/model_registry.py` | 400+ | Model versioning & deployment |
| `src/continuous_learning/training_scheduler.py` | 300+ | Periodic training scheduler |
| `src/continuous_learning/data_pipeline.py` | 280+ | Data preparation utilities |
| `src/continuous_learning/training_pipeline.py` | 350+ | Training orchestration |
| `src/continuous_learning/online_learning.py` | 380+ | Online/incremental learning |
| `src/continuous_learning/__init__.py` | 280+ | Main orchestrator |

**Total:** ~2,000 lines of production code

## Best Practices

1. **Monitor Training**: Use `/continuous-learning/status` to track scheduled runs
2. **Validate Before Promoting**: Check metrics via `/continuous-learning/models/{model_id}`
3. **Keep Old Models**: Don't auto-promote; validate first
4. **Rollback Ready**: Always keep previous versions for quick rollback
5. **Data Quality**: Ensure minimum sample thresholds before training
6. **Resource Management**: Training is CPU/GPU intensive - stagger schedules

## Troubleshooting

### Training not starting?
- Check if minimum samples threshold met
- Verify data files exist
- Check logs for errors

### Model not updating?
- Verify registry is saving models
- Check if model is actually deployed
- Hot-reload may require API restart

### Online learning consuming too much memory?
- Reduce buffer size (max_size)
- Increase update_interval
- Disable online learning if not needed

## Next Steps

To further enhance continuous learning:

1. **Add A/B Testing**: Compare model versions before promoting
2. **Canary Deployments**: Deploy to % of traffic first
3. **Performance Monitoring**: Track model metrics in production
4. **Data Drift Detection**: Auto-trigger on significant data changes
5. **Distributed Training**: Train on larger clusters
