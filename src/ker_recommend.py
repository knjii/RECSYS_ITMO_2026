from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from langchain_core.documents import Document

from embeddings import get_embeddings_model
from ker_chroma import Chroma
from ker_config import KerConfig
from settings import Settings
from utils import chroma_has_data, get_logger


logger = get_logger("ker_recommend")

TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9][A-Za-zА-Яа-яЁё0-9_+\-/]{1,63}")
STOPWORDS = {
    "как",
    "что",
    "это",
    "для",
    "или",
    "при",
    "чем",
    "the",
    "and",
    "with",
    "why",
    "what",
    "how",
    "или",
    "нужно",
    "нужна",
    "нужен",
    "такое",
    "зачем",
    "почему",
}


@dataclass(frozen=True)
class ItemMeta:
    doc_id: str
    kb: str
    title: str
    topic: str
    keywords: str
    source_name: str
    source_url: str


@dataclass(frozen=True)
class ScoredChunk:
    doc_id: str
    title: str
    topic: str
    source_url: str
    chunk_id: str
    content_preview: str
    vector_score: float
    keyword_score: float
    collaborative_score: float
    final_score: float
    reason: str


@dataclass(frozen=True)
class RecommendationResult:
    question: str
    user_id: str
    recommendation_needed: bool
    local_coverage_score: float
    local_best_match: ScoredChunk | None
    recommendations: list[ScoredChunk]


def tokenize(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in TOKEN_RE.findall(text.lower()):
        token = raw.strip("_-")
        if len(token) < 2 or token in STOPWORDS:
            continue
        tokens.add(token)
    return tokens


def keyword_score(query: str, text: str, extra_keywords: str = "") -> float:
    query_terms = tokenize(query)
    if not query_terms:
        return 0.0
    doc_terms = tokenize(f"{text}\n{extra_keywords}")
    overlap = query_terms & doc_terms
    return min(1.0, len(overlap) / max(1, len(query_terms)))


def normalize_vector_distance(distance: float) -> float:
    value = float(distance)
    if math.isnan(value) or math.isinf(value):
        return 0.0
    if value < 0:
        return max(0.0, min(1.0, value))
    return max(0.0, min(1.0, 1.0 / (1.0 + value)))


def doc_id_from_source(source: str) -> str:
    return Path(str(source or "")).stem.replace("-", "_")


def load_items(config: KerConfig) -> dict[str, ItemMeta]:
    path = config.paths.mock_recsys_dir / "items.csv"
    items: dict[str, ItemMeta] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            doc_id = str(row["doc_id"])
            items[doc_id] = ItemMeta(
                doc_id=doc_id,
                kb=str(row["kb"]),
                title=str(row["title"]),
                topic=str(row["topic"]),
                keywords=str(row["keywords"]),
                source_name=str(row["source_name"]),
                source_url=str(row["source_url"]),
            )
    return items


def load_interactions(config: KerConfig) -> list[dict[str, str]]:
    path = config.paths.mock_recsys_dir / "interactions.csv"
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def user_seen_doc_ids(config: KerConfig, user_id: str) -> set[str]:
    return {
        str(row["doc_id"])
        for row in load_interactions(config)
        if str(row["user_id"]) == user_id and float(row.get("weight") or 0.0) > 0
    }


def collaborative_scores(config: KerConfig, user_id: str, candidate_doc_ids: Iterable[str]) -> dict[str, float]:
    candidates = list(dict.fromkeys(candidate_doc_ids))
    if not candidates:
        return {}

    interactions = load_interactions(config)
    by_user: dict[str, dict[str, float]] = defaultdict(dict)
    popularity: dict[str, float] = defaultdict(float)
    for row in interactions:
        row_user = str(row["user_id"])
        doc_id = str(row["doc_id"])
        weight = float(row.get("weight") or 0.0)
        by_user[row_user][doc_id] = by_user[row_user].get(doc_id, 0.0) + weight
        popularity[doc_id] += weight

    target = by_user.get(user_id, {})
    raw_scores: dict[str, float] = {doc_id: 0.0 for doc_id in candidates}
    if target:
        target_docs = set(target)
        for other_user, other_items in by_user.items():
            if other_user == user_id:
                continue
            overlap = target_docs & set(other_items)
            if not overlap:
                continue
            sim = sum(min(target[doc_id], other_items[doc_id]) for doc_id in overlap)
            for candidate in candidates:
                raw_scores[candidate] += sim * other_items.get(candidate, 0.0)
    else:
        raw_scores = {doc_id: popularity.get(doc_id, 0.0) for doc_id in candidates}

    max_score = max(raw_scores.values(), default=0.0)
    if max_score <= 0:
        return {doc_id: 0.0 for doc_id in candidates}
    return {doc_id: min(1.0, score / max_score) for doc_id, score in raw_scores.items()}


def _settings_for_chroma(chroma_dir: Path) -> Settings:
    settings = Settings()
    settings.chroma_dir = chroma_dir
    settings.neo4j_enabled = False
    settings.graph_rag_enabled = False
    settings.graph_retriever_enabled = False
    settings.graph_write_enabled = False
    return settings


def open_store(chroma_dir: Path) -> Chroma:
    settings = _settings_for_chroma(chroma_dir)
    if not chroma_has_data(settings):
        raise RuntimeError(f"Chroma index not found or empty: {chroma_dir}")
    return Chroma(
        persist_directory=str(chroma_dir),
        embedding_function=get_embeddings_model(settings),
    )


def search_store(store: Chroma, query: str, k: int) -> list[tuple[Document, float]]:
    try:
        return list(store.similarity_search_with_score(query, k=max(1, int(k))))
    except Exception as exc:
        raise RuntimeError(f"Chroma search failed. Build indexes first. Error: {exc}") from exc


def score_chunk(
    *,
    question: str,
    doc: Document,
    distance: float,
    item: ItemMeta | None,
    collaborative_score: float,
    vector_weight: float,
    keyword_weight: float,
    collaborative_weight: float,
) -> ScoredChunk:
    doc_id = doc_id_from_source(str(doc.metadata.get("source", "")))
    title = item.title if item else doc_id
    topic = item.topic if item else "unknown"
    source_url = item.source_url if item else ""
    keywords = item.keywords if item else ""
    vector = normalize_vector_distance(distance)
    keyword = keyword_score(question, doc.page_content, keywords)
    final = (
        float(vector_weight) * vector
        + float(keyword_weight) * keyword
        + float(collaborative_weight) * collaborative_score
    )
    matched_terms = sorted(tokenize(question) & tokenize(f"{doc.page_content}\n{keywords}"))
    if matched_terms:
        reason = f"Совпали термины: {', '.join(matched_terms[:6])}."
    else:
        reason = "Рекомендовано по embedding similarity."
    if collaborative_score > 0:
        reason += " Есть collaborative boost из похожих пользовательских действий."

    return ScoredChunk(
        doc_id=doc_id,
        title=title,
        topic=topic,
        source_url=source_url,
        chunk_id=str(doc.metadata.get("chunk_id", "")),
        content_preview=" ".join(str(doc.page_content).split())[:450],
        vector_score=round(vector, 4),
        keyword_score=round(keyword, 4),
        collaborative_score=round(collaborative_score, 4),
        final_score=round(final, 4),
        reason=reason,
    )


def best_per_doc(chunks: Iterable[ScoredChunk]) -> list[ScoredChunk]:
    best: dict[str, ScoredChunk] = {}
    for chunk in chunks:
        current = best.get(chunk.doc_id)
        if current is None or chunk.final_score > current.final_score:
            best[chunk.doc_id] = chunk
    return sorted(best.values(), key=lambda item: item.final_score, reverse=True)


def recommend(question: str, user_id: str, *, config: KerConfig | None = None, top_k: int | None = None) -> RecommendationResult:
    cfg = config or KerConfig()
    items = load_items(cfg)
    requested_top_k = top_k or cfg.scoring.top_k

    local_store = open_store(cfg.paths.local_chroma_dir)
    local_raw = search_store(local_store, question, cfg.scoring.candidate_k)
    local_chunks: list[ScoredChunk] = []
    for doc, distance in local_raw:
        doc_id = doc_id_from_source(str(doc.metadata.get("source", "")))
        local_chunks.append(
            score_chunk(
                question=question,
                doc=doc,
                distance=distance,
                item=items.get(doc_id),
                collaborative_score=0.0,
                vector_weight=cfg.scoring.local_vector_weight,
                keyword_weight=cfg.scoring.local_keyword_weight,
                collaborative_weight=0.0,
            )
        )
    local_best = max(local_chunks, key=lambda item: item.final_score, default=None)
    local_coverage = local_best.final_score if local_best else 0.0
    if local_coverage >= cfg.scoring.coverage_threshold:
        return RecommendationResult(
            question=question,
            user_id=user_id,
            recommendation_needed=False,
            local_coverage_score=round(local_coverage, 4),
            local_best_match=local_best,
            recommendations=[],
        )

    global_store = open_store(cfg.paths.global_chroma_dir)
    global_raw = search_store(global_store, question, max(cfg.scoring.candidate_k, requested_top_k * 4))
    candidate_doc_ids = [
        doc_id_from_source(str(doc.metadata.get("source", "")))
        for doc, _ in global_raw
    ]
    collab = collaborative_scores(cfg, user_id, candidate_doc_ids)

    global_chunks: list[ScoredChunk] = []
    for doc, distance in global_raw:
        doc_id = doc_id_from_source(str(doc.metadata.get("source", "")))
        global_chunks.append(
            score_chunk(
                question=question,
                doc=doc,
                distance=distance,
                item=items.get(doc_id),
                collaborative_score=collab.get(doc_id, 0.0),
                vector_weight=cfg.scoring.vector_weight,
                keyword_weight=cfg.scoring.keyword_weight,
                collaborative_weight=cfg.scoring.collaborative_weight,
            )
        )

    ranked = best_per_doc(global_chunks)[: max(1, int(requested_top_k))]
    return RecommendationResult(
        question=question,
        user_id=user_id,
        recommendation_needed=True,
        local_coverage_score=round(local_coverage, 4),
        local_best_match=local_best,
        recommendations=ranked,
    )


def result_to_dict(result: RecommendationResult) -> dict:
    payload = asdict(result)
    return payload


def print_text_result(result: RecommendationResult) -> None:
    print(f"Question: {result.question}")
    print(f"User: {result.user_id}")
    print(f"Local coverage: {result.local_coverage_score:.4f}")
    if result.local_best_match:
        print(f"Best local match: {result.local_best_match.doc_id} | {result.local_best_match.title}")
    if not result.recommendation_needed:
        print("Recommendation: not needed; local_student_kb is sufficient.")
        return
    print("Recommendation: needed; local_student_kb is insufficient.")
    for idx, item in enumerate(result.recommendations, start=1):
        print(
            f"{idx}. {item.doc_id} | {item.title} | score={item.final_score:.4f} "
            f"(vector={item.vector_score:.4f}, keyword={item.keyword_score:.4f}, collab={item.collaborative_score:.4f})"
        )
        print(f"   Reason: {item.reason}")
        if item.source_url:
            print(f"   Source: {item.source_url}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Recommend external KER knowledge chunks for a question.")
    parser.add_argument("question", type=str, help="User question.")
    parser.add_argument("--user-id", default="u_student_01", help="Mock user id for collaborative boost.")
    parser.add_argument("--top-k", type=int, default=None, help="Number of global recommendations.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args()

    load_dotenv()
    result = recommend(args.question, args.user_id, top_k=args.top_k)
    if args.json:
        print(json.dumps(result_to_dict(result), ensure_ascii=False, indent=2))
    else:
        print_text_result(result)


if __name__ == "__main__":
    main()
