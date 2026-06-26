from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from ker_config import KerConfig
from ker_prepare_mvp_data import INTERACTIONS
from ker_recommend import RecommendationResult, recommend
from utils import get_logger


logger = get_logger("ker_seed_collab_history")


@dataclass(frozen=True)
class QuerySpec:
    user_id: str
    query_id: str
    question: str
    intended_doc_id: str


QUERY_BATCHES: tuple[QuerySpec, ...] = (
    QuerySpec("u_student_01", "u01_q01", "Как интерпретировать коэффициент weight в простой регрессионной модели?", "l02_linear_regression"),
    QuerySpec("u_student_01", "u01_q02", "Почему bias позволяет линии регрессии не проходить через ноль?", "l02_linear_regression"),
    QuerySpec("u_student_01", "u01_q03", "Как residual показывает ошибку численного прогноза?", "l03_linear_regression_loss"),
    QuerySpec("u_student_01", "u01_q04", "Почему squared loss сильнее штрафует большие промахи модели?", "l03_linear_regression_loss"),
    QuerySpec("u_student_01", "u01_q05", "Что произойдет с обучением, если learning rate слишком большой?", "l05_linear_hyperparameters"),
    QuerySpec("u_student_01", "u01_q06", "Как batch size влияет на шумность обновления gradient descent?", "l05_linear_hyperparameters"),
    QuerySpec("u_student_01", "u01_q07", "Почему train loss недостаточен для вывода о качестве модели?", "l08_generalization_overfitting_intro"),
    QuerySpec("u_student_01", "u01_q08", "Как L2 penalty ограничивает слишком большие веса?", "l10_l2_regularization"),
    QuerySpec("u_student_01", "u01_q09", "Когда regression baseline лучше начать с простой linear model?", "l02_linear_regression"),
    QuerySpec("u_student_01", "u01_q10", "Как validation split помогает выбирать lambda для regularization?", "l09_dataset_split"),
    QuerySpec("u_student_01", "u01_q11", "Почему log loss полезнее MSE для вероятностей класса?", "g13_logistic_loss_regularization"),
    QuerySpec("u_student_01", "u01_q12", "Чем decision tree полезно, если зависимость признаков нелинейная?", "g18_decision_trees"),
    QuerySpec("u_student_02", "u02_q01", "Как positive class отличается от negative class в бинарной задаче?", "g14_classification_intro"),
    QuerySpec("u_student_02", "u02_q02", "Почему вероятность logistic model сравнивают с classification threshold?", "g12_logistic_probability"),
    QuerySpec("u_student_02", "u02_q03", "Как logit связан с sigmoid output?", "g12_logistic_probability"),
    QuerySpec("u_student_02", "u02_q04", "Что значит уверенная неправильная probability prediction?", "g13_logistic_loss_regularization"),
    QuerySpec("u_student_02", "u02_q05", "Как false positive влияет на практическое решение классификатора?", "g15_thresholds_confusion_matrix"),
    QuerySpec("u_student_02", "u02_q06", "Когда лучше снижать threshold, если важен поиск positives?", "g15_thresholds_confusion_matrix"),
    QuerySpec("u_student_02", "u02_q07", "Почему accuracy может выглядеть высокой на несбалансированных классах?", "g16_precision_recall_f1"),
    QuerySpec("u_student_02", "u02_q08", "Как recall показывает долю найденных положительных объектов?", "g16_precision_recall_f1"),
    QuerySpec("u_student_02", "u02_q09", "Что показывает true positive rate на ROC curve?", "g17_roc_auc"),
    QuerySpec("u_student_02", "u02_q10", "Почему AUC оценивает качество ранжирования без выбора порога?", "g17_roc_auc"),
    QuerySpec("u_student_02", "u02_q11", "Как linear regression и logistic regression используют разные типы labels?", "g11_logistic_regression_intro"),
    QuerySpec("u_student_02", "u02_q12", "Зачем классификационной модели нужна probability calibration?", "g13_logistic_loss_regularization"),
    QuerySpec("u_student_03", "u03_q01", "Как precision отвечает на вопрос о качестве positive predictions?", "g16_precision_recall_f1"),
    QuerySpec("u_student_03", "u03_q02", "Когда false negatives опаснее false positives?", "g15_thresholds_confusion_matrix"),
    QuerySpec("u_student_03", "u03_q03", "Почему F1 объединяет precision и recall в одну метрику?", "g16_precision_recall_f1"),
    QuerySpec("u_student_03", "u03_q04", "Как confusion matrix помогает увидеть тип ошибки модели?", "g15_thresholds_confusion_matrix"),
    QuerySpec("u_student_03", "u03_q05", "Что означает площадь под ROC curve?", "g17_roc_auc"),
    QuerySpec("u_student_03", "u03_q06", "Почему threshold меняет баланс между FP и FN?", "g15_thresholds_confusion_matrix"),
    QuerySpec("u_student_03", "u03_q07", "Как оценивать классификатор при class imbalance?", "g16_precision_recall_f1"),
    QuerySpec("u_student_03", "u03_q08", "Зачем сравнивать TPR и FPR на разных порогах?", "g17_roc_auc"),
    QuerySpec("u_student_03", "u03_q09", "Почему log loss штрафует уверенные ошибки сильнее?", "g13_logistic_loss_regularization"),
    QuerySpec("u_student_03", "u03_q10", "Как threshold выбирают под стоимость ошибок?", "g15_thresholds_confusion_matrix"),
    QuerySpec("u_student_03", "u03_q11", "Почему одной accuracy мало для медицинской классификации?", "g16_precision_recall_f1"),
    QuerySpec("u_student_03", "u03_q12", "Как ROC-AUC помогает сравнить две модели классификации?", "g17_roc_auc"),
    QuerySpec("u_student_04", "u04_q01", "Почему K заранее задает количество clusters в K-means?", "g19_kmeans_clustering"),
    QuerySpec("u_student_04", "u04_q02", "Как centroid обновляется после назначения объектов кластеру?", "g19_kmeans_clustering"),
    QuerySpec("u_student_04", "u04_q03", "Почему scaling features важен перед clustering?", "g19_kmeans_clustering"),
    QuerySpec("u_student_04", "u04_q04", "Что показывает inertia при разбиении объектов на группы?", "g19_kmeans_clustering"),
    QuerySpec("u_student_04", "u04_q05", "Как PCA выбирает направления максимальной variance?", "g20_pca_decomposition"),
    QuerySpec("u_student_04", "u04_q06", "Почему principal components ортогональны?", "g20_pca_decomposition"),
    QuerySpec("u_student_04", "u04_q07", "Как explained variance помогает выбрать число компонентов?", "g20_pca_decomposition"),
    QuerySpec("u_student_04", "u04_q08", "Когда dimensionality reduction уменьшает шум в признаках?", "g20_pca_decomposition"),
    QuerySpec("u_student_04", "u04_q09", "Почему unsupervised learning работает без labels?", "g19_kmeans_clustering"),
    QuerySpec("u_student_04", "u04_q10", "Чем clustering отличается от classification?", "g19_kmeans_clustering"),
    QuerySpec("u_student_04", "u04_q11", "Как PCA можно использовать перед визуализацией данных?", "g20_pca_decomposition"),
    QuerySpec("u_student_04", "u04_q12", "Почему начальные centroids могут менять результат K-means?", "g19_kmeans_clustering"),
    QuerySpec("u_student_05", "u05_q01", "Когда decision tree лучше линейной модели для табличных данных?", "g18_decision_trees"),
    QuerySpec("u_student_05", "u05_q02", "Как split node делит feature space по условию?", "g18_decision_trees"),
    QuerySpec("u_student_05", "u05_q03", "Почему глубокое дерево решений склонно к overfitting?", "g18_decision_trees"),
    QuerySpec("u_student_05", "u05_q04", "Как leaf node хранит prediction для classification?", "g18_decision_trees"),
    QuerySpec("u_student_05", "u05_q05", "Как normalization влияет на алгоритмы расстояний?", "l07_normalization"),
    QuerySpec("u_student_05", "u05_q06", "Почему data leakage портит честность test score?", "l09_dataset_split"),
    QuerySpec("u_student_05", "u05_q07", "Как train validation test split помогает сравнивать подходы?", "l09_dataset_split"),
    QuerySpec("u_student_05", "u05_q08", "Когда L2 regularization может привести к underfitting?", "l10_l2_regularization"),
    QuerySpec("u_student_05", "u05_q09", "Как PCA помогает ускорить последующую модель?", "g20_pca_decomposition"),
    QuerySpec("u_student_05", "u05_q10", "Почему decision trees называют интерпретируемыми моделями?", "g18_decision_trees"),
    QuerySpec("u_student_05", "u05_q11", "Как min-max scaling отличается от z-score scaling?", "l07_normalization"),
    QuerySpec("u_student_05", "u05_q12", "Почему nonlinear dependencies трудно описать одной прямой?", "g18_decision_trees"),
)


def _write_csv(path: Path, headers: tuple[str, ...], rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def _selected_doc_ids(result: RecommendationResult, intended_doc_id: str) -> list[tuple[str, str, float]]:
    rows: list[tuple[str, str, float]] = [(intended_doc_id, "accepted_intended", 2.0)]
    seen = {intended_doc_id}

    if result.recommendation_needed and result.recommendations:
        for idx, rec in enumerate(result.recommendations[:3]):
            if rec.doc_id in seen:
                continue
            if idx == 0:
                rows.append((rec.doc_id, "view", 1.0))
            elif idx == 1:
                rows.append((rec.doc_id, "impression", 0.35))
            else:
                rows.append((rec.doc_id, "impression", 0.25))
            seen.add(rec.doc_id)
        return rows
    return rows


def seed_collaborative_history(config: KerConfig, *, top_k: int = 3) -> dict[str, int]:
    batch_rows: list[tuple] = []
    history_rows: list[tuple] = []
    synthetic_interactions: list[tuple] = []

    for spec in QUERY_BATCHES:
        logger.info("Running query batch item: user=%s query_id=%s", spec.user_id, spec.query_id)
        result = recommend(spec.question, spec.user_id, config=config, top_k=top_k)
        rec_ids = [rec.doc_id for rec in result.recommendations[:top_k]]
        best_local = result.local_best_match.doc_id if result.local_best_match else ""
        batch_rows.append((spec.user_id, spec.query_id, spec.question, spec.intended_doc_id))
        history_rows.append(
            (
                spec.user_id,
                spec.query_id,
                spec.question,
                spec.intended_doc_id,
                int(result.recommendation_needed),
                result.local_coverage_score,
                best_local,
                "|".join(rec_ids),
            )
        )
        for doc_id, event, weight in _selected_doc_ids(result, spec.intended_doc_id):
            synthetic_interactions.append((spec.user_id, doc_id, event, f"{weight:.2f}", spec.query_id))

    mock_dir = config.paths.mock_recsys_dir
    _write_csv(
        mock_dir / "user_query_batches.csv",
        ("user_id", "query_id", "question", "intended_doc_id"),
        batch_rows,
    )
    _write_csv(
        mock_dir / "query_history.csv",
        (
            "user_id",
            "query_id",
            "question",
            "intended_doc_id",
            "recommendation_needed",
            "local_coverage_score",
            "best_local_doc_id",
            "recommended_doc_ids",
        ),
        history_rows,
    )

    base_interactions = [(user_id, doc_id, event, weight, "base") for user_id, doc_id, event, weight in INTERACTIONS]
    _write_csv(
        mock_dir / "interactions.csv",
        ("user_id", "doc_id", "event", "weight", "query_id"),
        base_interactions + synthetic_interactions,
    )
    return {
        "users": len({spec.user_id for spec in QUERY_BATCHES}),
        "queries": len(QUERY_BATCHES),
        "synthetic_interactions": len(synthetic_interactions),
        "total_interactions": len(base_interactions) + len(synthetic_interactions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed KER collaborative mock data with query batches.")
    parser.add_argument("--top-k", type=int, default=3, help="How many recommendations to log per gap query.")
    args = parser.parse_args()

    load_dotenv()
    stats = seed_collaborative_history(KerConfig(), top_k=max(1, int(args.top_k)))
    logger.info("KER collaborative history seeded: %s", stats)
    print(stats)


if __name__ == "__main__":
    main()
