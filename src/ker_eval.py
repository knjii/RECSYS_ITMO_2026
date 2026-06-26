from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv

from ker_config import KerConfig
from ker_recommend import load_items, recommend, user_seen_doc_ids
from utils import get_logger


logger = get_logger("ker_eval")


def _split_expected(raw: str) -> set[str]:
    value = str(raw or "").strip()
    if not value:
        return set()
    return {part.strip() for part in value.split("|") if part.strip()}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _safe_mean(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None


def compute_user_test_metrics(config: KerConfig) -> dict:
    path = config.paths.user_test_events_path
    if not path.exists():
        return {
            "acceptance_rate": None,
            "avg_usefulness_score": None,
            "avg_test_score_gain": None,
            "events": 0,
        }
    rows = _read_csv(path)
    accepted = [float(row["accepted"]) for row in rows]
    usefulness = [float(row["usefulness_score"]) for row in rows if row.get("usefulness_score")]
    gains = [
        float(row["post_test_score"]) - float(row["pre_test_score"])
        for row in rows
        if row.get("post_test_score") and row.get("pre_test_score")
    ]
    return {
        "acceptance_rate": _safe_mean(accepted),
        "avg_usefulness_score": _safe_mean(usefulness),
        "avg_test_score_gain": _safe_mean(gains),
        "events": len(rows),
    }


def evaluate(config: KerConfig, *, k: int) -> dict:
    items = load_items(config)
    global_doc_ids = {doc_id for doc_id, item in items.items() if item.kb == "global"}
    queries = _read_csv(config.paths.eval_queries_path)

    precision_values: list[float] = []
    diversity_values: list[float] = []
    novelty_values: list[float] = []
    recommended_global_doc_ids: set[str] = set()
    covered_correct = 0
    covered_total = 0
    cases: list[dict] = []

    for row in queries:
        expected = _split_expected(row.get("expected_global_doc_ids", ""))
        result = recommend(
            str(row["question"]),
            str(row["user_id"]),
            config=config,
            top_k=k,
        )
        rec_ids = [item.doc_id for item in result.recommendations[:k]]
        recommended_global_doc_ids.update(rec_ids)

        if expected:
            relevant = sum(1 for doc_id in rec_ids if doc_id in expected)
            precision_values.append(relevant / max(1, k))
        else:
            covered_total += 1
            if not result.recommendation_needed:
                covered_correct += 1

        if rec_ids:
            topics = {items[doc_id].topic for doc_id in rec_ids if doc_id in items}
            diversity_values.append(len(topics) / len(rec_ids))
            seen = user_seen_doc_ids(config, str(row["user_id"]))
            novelty_values.append(sum(1 for doc_id in rec_ids if doc_id not in seen) / len(rec_ids))

        cases.append(
            {
                "query_id": row["query_id"],
                "scenario": row["scenario"],
                "user_id": row["user_id"],
                "expected_global_doc_ids": sorted(expected),
                "recommendation_needed": result.recommendation_needed,
                "local_coverage_score": result.local_coverage_score,
                "recommended_doc_ids": rec_ids,
            }
        )

    metrics = {
        f"precision_at_{k}": _safe_mean(precision_values),
        "coverage": round(len(recommended_global_doc_ids) / max(1, len(global_doc_ids)), 4),
        "diversity_score": _safe_mean(diversity_values),
        "novelty_score": _safe_mean(novelty_values),
        "covered_no_recommendation_accuracy": (
            round(covered_correct / covered_total, 4) if covered_total else None
        ),
        "recommended_global_documents": sorted(recommended_global_doc_ids),
        "cases": cases,
        "user_test_metrics": compute_user_test_metrics(config),
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate KER MVP recommendations offline.")
    parser.add_argument("--k", type=int, default=3, help="Top-K cutoff for Precision@K.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output path. Defaults to documents/ker/eval_results.json.",
    )
    args = parser.parse_args()

    load_dotenv()
    config = KerConfig()
    metrics = evaluate(config, k=max(1, int(args.k)))
    output_path = Path(args.output) if args.output else config.paths.eval_results_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("KER eval results saved: %s", output_path)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
