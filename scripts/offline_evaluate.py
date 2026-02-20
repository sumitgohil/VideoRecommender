#!/usr/bin/env python3
"""
Offline evaluation for recommendation quality.

Metrics:
- Precision@K
- Recall@K
- NDCG@K
- HitRate@K
- Catalog coverage
- Intra-list diversity

Usage:
  python scripts/offline_evaluate.py --k 5 --max-users 200 --mode hybrid
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.recommendation.candidate_gen import CandidateGenerator
from src.recommendation.collaborative import create_item_based_cf, create_user_based_cf
from src.recommendation.hybrid_fusion import create_hybrid_fusion
from src.recommendation.interaction_store import create_interaction_store, UserInteraction
from src.recommendation.ranking import RecommendationRankingService
from src.recommendation.similarity_computer import create_similarity_computer
from src.utils.config import config
from src.utils.logger import get_logger
from src.utils.vector_db import VectorDBClient

logger = get_logger(__name__)


def _safe_parse_time(raw: Optional[str]) -> datetime:
    if not raw:
        return datetime.min.replace(tzinfo=timezone.utc)
    try:
        return datetime.fromisoformat(raw)
    except Exception:
        return datetime.min.replace(tzinfo=timezone.utc)


def _normalize_item_id(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("video_id") or item.get("id") or "")
    return str(item or "")


def _pairwise_diversity(items: List[Dict[str, Any]]) -> float:
    """Simple intra-list diversity based on genre + mood overlap."""
    if len(items) < 2:
        return 0.0

    def attrs(x: Dict[str, Any]) -> Set[str]:
        genres = set((x.get("genres") or {}).keys())
        moods = set((x.get("moods") or {}).keys())
        return genres | moods

    total = 0.0
    pairs = 0
    for i in range(len(items)):
        ai = attrs(items[i])
        for j in range(i + 1, len(items)):
            aj = attrs(items[j])
            if not ai and not aj:
                dist = 0.0
            else:
                inter = len(ai & aj)
                union = max(len(ai | aj), 1)
                sim = inter / union
                dist = 1.0 - sim
            total += dist
            pairs += 1
    return total / max(pairs, 1)


class OfflineEvaluator:
    def __init__(self) -> None:
        self.vector_db = VectorDBClient()
        self.vector_db.ensure_collections()

        self.interaction_store = create_interaction_store(vector_db=self.vector_db)
        self.interaction_store.ensure_collections()

        self.similarity_computer = create_similarity_computer(
            interaction_store=self.interaction_store
        )
        self.item_cf = create_item_based_cf(
            interaction_store=self.interaction_store,
            similarity_computer=self.similarity_computer,
            vector_db=self.vector_db,
        )
        self.user_cf = create_user_based_cf(
            interaction_store=self.interaction_store,
            similarity_computer=self.similarity_computer
        )
        self.hybrid_fusion = create_hybrid_fusion(
            interaction_store=self.interaction_store,
            item_cf=self.item_cf,
            user_cf=self.user_cf,
        )
        self.candidate_gen = CandidateGenerator(
            vector_db=self.vector_db,
            item_cf=self.item_cf,
            user_cf=self.user_cf,
            interaction_store=self.interaction_store,
        )
        self.ranking_service = RecommendationRankingService()

    def _timeline(self, user_id: str) -> List[UserInteraction]:
        interactions = self.interaction_store.get_user_interactions(user_id=user_id, limit=5000)
        return sorted(interactions, key=lambda x: _safe_parse_time(x.watched_at))

    def _profile_from_history(self, interactions: List[UserInteraction]) -> Dict[str, Any]:
        genre_scores: Dict[str, float] = {}
        mood_scores: Dict[str, float] = {}

        for it in interactions:
            record = self.vector_db.get_video(it.video_id)
            payload = record.payload if (record and record.payload) else {}
            genres = payload.get("genres") or {}
            moods = payload.get("moods") or {}

            weight = max(0.05, 0.65 * float(it.rating_score or 0.0) + 0.35 * float(it.completion_rate or 0.0))
            for g, s in genres.items():
                genre_scores[g] = genre_scores.get(g, 0.0) + weight * float(s)
            for m, s in moods.items():
                mood_scores[m] = mood_scores.get(m, 0.0) + weight * float(s)

        def normalize(d: Dict[str, float], top_k: int) -> Dict[str, float]:
            if not d:
                return {}
            top = sorted(d.items(), key=lambda x: x[1], reverse=True)[:top_k]
            mx = max(v for _, v in top) or 1.0
            return {k: round(v / mx, 4) for k, v in top}

        return {
            "genre_affinity": normalize(genre_scores, top_k=10),
            "mood_affinity": normalize(mood_scores, top_k=8),
        }

    def _recommend(
        self,
        user_id: str,
        profile: Dict[str, Any],
        seen_items: Set[str],
        k: int,
        candidate_limit: int,
        mode: str,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        content_candidates: List[Dict[str, Any]] = []
        cf_candidates: List[Dict[str, Any]] = []

        if mode in ("content", "hybrid"):
            content_candidates = self.candidate_gen.get_candidates_by_preferences(
                genre_affinity=profile.get("genre_affinity", {}),
                mood_affinity=profile.get("mood_affinity", {}),
                limit=candidate_limit,
            )

        if mode in ("cf", "hybrid"):
            cf_candidates = self.candidate_gen.get_collaborative_candidates(
                user_id=user_id,
                limit=candidate_limit,
                exclude_seen=False,
            )

        def filter_seen(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            filtered: List[Dict[str, Any]] = []
            for x in items:
                item_id = _normalize_item_id(x)
                if not item_id or item_id in seen_items:
                    continue
                y = dict(x)
                y["id"] = item_id
                filtered.append(y)
            return filtered

        content_candidates = filter_seen(content_candidates)
        cf_candidates = filter_seen(cf_candidates)

        if mode == "content":
            candidates = content_candidates
        elif mode == "cf":
            candidates = cf_candidates
        else:
            candidates = self.hybrid_fusion.fuse_candidates(
                user_id=user_id,
                content_candidates=content_candidates,
                cf_candidates=cf_candidates,
                user_profile=profile,
            )

        ranked = self.ranking_service.rank_candidates(
            user_id=user_id,
            candidates=candidates,
            user_profile=profile,
        )
        final = self.ranking_service.get_final_recommendations(
            user_id=user_id,
            candidates=ranked,
            user_profile=profile,
            num_recommendations=k,
            diversity_factor=config.diversity_factor,
        )
        rec_ids = [_normalize_item_id(x) for x in final if _normalize_item_id(x)]
        return rec_ids, final

    def evaluate(
        self,
        k: int,
        min_interactions: int,
        max_users: int,
        candidate_limit: int,
        mode: str,
    ) -> Dict[str, Any]:
        user_ids = self.interaction_store.get_all_user_ids(limit=200000)
        if not user_ids:
            return {"error": "No users with interactions found"}

        users = sorted(user_ids)[:max_users] if max_users > 0 else sorted(user_ids)

        evaluated = 0
        hit_count = 0
        precision_sum = 0.0
        recall_sum = 0.0
        ndcg_sum = 0.0
        diversity_sum = 0.0
        unique_recommended: Set[str] = set()

        for user_id in users:
            timeline = self._timeline(user_id)
            if len(timeline) < (min_interactions + 1):
                continue

            train = timeline[:-1]
            holdout = timeline[-1].video_id
            seen = {x.video_id for x in train}
            profile = self._profile_from_history(train)

            rec_ids, final_recs = self._recommend(
                user_id=user_id,
                profile=profile,
                seen_items=seen,
                k=k,
                candidate_limit=candidate_limit,
                mode=mode,
            )
            if not rec_ids:
                continue

            evaluated += 1
            unique_recommended.update(rec_ids)
            diversity_sum += _pairwise_diversity(final_recs)

            if holdout in rec_ids:
                hit_count += 1
                rank = rec_ids.index(holdout) + 1
                precision_sum += 1.0 / float(k)
                recall_sum += 1.0
                ndcg_sum += 1.0 / math.log2(rank + 1.0)

        if evaluated == 0:
            return {"error": "No evaluable users. Lower --min-interactions or add data."}

        videos = self.vector_db.list_all_videos()
        catalog_ids = {
            str((v.payload or {}).get("video_id", v.id))
            for v in videos
        }
        coverage = (len(unique_recommended) / max(len(catalog_ids), 1))

        result = {
            "mode": mode,
            "k": k,
            "users_evaluated": evaluated,
            "users_requested": len(users),
            "precision_at_k": round(precision_sum / evaluated, 6),
            "recall_at_k": round(recall_sum / evaluated, 6),
            "ndcg_at_k": round(ndcg_sum / evaluated, 6),
            "hit_rate_at_k": round(hit_count / evaluated, 6),
            "catalog_coverage": round(coverage, 6),
            "intra_list_diversity": round(diversity_sum / evaluated, 6),
            "unique_items_recommended": len(unique_recommended),
            "catalog_size": len(catalog_ids),
            "notes": [
                "Leave-one-out split per user (last interaction as holdout).",
                "CF mode is approximate offline eval; similarities still use full interaction store.",
            ],
        }
        return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline evaluator for video recommendation.")
    parser.add_argument("--k", type=int, default=5, help="Top-K for metrics.")
    parser.add_argument("--min-interactions", type=int, default=3, help="Min user interactions for evaluation.")
    parser.add_argument("--max-users", type=int, default=200, help="Max users to evaluate (0 = all).")
    parser.add_argument("--candidate-limit", type=int, default=100, help="Candidate pool size.")
    parser.add_argument("--mode", choices=["content", "cf", "hybrid"], default="hybrid", help="Recommendation mode.")
    parser.add_argument("--json-out", type=str, default="", help="Optional output JSON file path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    evaluator = OfflineEvaluator()
    result = evaluator.evaluate(
        k=args.k,
        min_interactions=args.min_interactions,
        max_users=args.max_users,
        candidate_limit=args.candidate_limit,
        mode=args.mode,
    )

    print(json.dumps(result, indent=2))

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2))
        print(f"\nSaved: {out_path}")

    return 0 if "error" not in result else 1


if __name__ == "__main__":
    raise SystemExit(main())
