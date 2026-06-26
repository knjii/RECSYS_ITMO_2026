from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from ker_build_indexes import build_ker_indexes
from ker_config import KerConfig, KerScoringConfig
from ker_eval import compute_user_test_metrics, evaluate
from ker_prepare_mvp_data import prepare_mvp_data
from ker_recommend import RecommendationResult, load_interactions, load_items, recommend, user_seen_doc_ids
from utils import chroma_has_data
from settings import Settings


SAMPLE_QUERIES = {
    "Covered: linear regression": "Как linear regression использует weight и bias?",
    "Covered: normalization": "Что такое z-score normalization?",
    "Gap: F1 score": "Что такое precision, recall и F1 score?",
    "Gap: ROC-AUC": "Как ROC-AUC оценивает классификатор при разных thresholds?",
    "Gap: logistic regression": (
        "Почему для бинарной классификации нужна logistic regression, а не linear regression?"
    ),
    "Gap: decision trees": "Какая модель подойдет для нелинейной зависимости и if-then правил?",
    "Gap: KMeans": "Как K-means группирует объекты без labels и что такое inertia?",
    "Gap: PCA": "Зачем нужен PCA для снижения размерности и explained variance?",
}


def _inject_style() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 20% 10%, rgba(255, 182, 91, 0.28), transparent 30%),
                radial-gradient(circle at 80% 0%, rgba(61, 130, 255, 0.20), transparent 28%),
                linear-gradient(135deg, #f7f1e6 0%, #eef3ed 48%, #e7eef8 100%);
        }
        .block-container {
            padding-top: 2rem;
            max-width: 1180px;
        }
        .ker-hero {
            border: 1px solid rgba(34, 34, 34, 0.12);
            border-radius: 28px;
            padding: 26px 30px;
            background: rgba(255, 255, 255, 0.72);
            box-shadow: 0 18px 55px rgba(42, 48, 58, 0.13);
            margin-bottom: 20px;
        }
        .ker-hero h1 {
            font-family: Georgia, 'Times New Roman', serif;
            font-size: 2.4rem;
            line-height: 1.05;
            margin: 0 0 8px 0;
            color: #172033;
        }
        .ker-subtitle {
            color: #435064;
            font-size: 1.03rem;
            margin: 0;
        }
        .ker-card {
            border: 1px solid rgba(23, 32, 51, 0.10);
            border-radius: 20px;
            padding: 18px 20px;
            background: rgba(255, 255, 255, 0.78);
            box-shadow: 0 10px 28px rgba(42, 48, 58, 0.08);
            margin-bottom: 14px;
        }
        .ker-pill {
            display: inline-block;
            padding: 4px 9px;
            border-radius: 999px;
            background: #172033;
            color: #fff;
            font-size: 0.76rem;
            letter-spacing: 0.02em;
            margin-bottom: 8px;
        }
        .ker-score {
            font-size: 1.7rem;
            font-weight: 800;
            color: #172033;
        }
        .ker-muted {
            color: #596579;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _settings_for_chroma(chroma_dir: Path) -> Settings:
    settings = Settings()
    settings.chroma_dir = chroma_dir
    return settings


def _index_ready(chroma_dir: Path) -> bool:
    return chroma_has_data(_settings_for_chroma(chroma_dir))


def _count_files(path: Path, suffix: str) -> int:
    if not path.exists():
        return 0
    return len(list(path.glob(f"*{suffix}")))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _as_rows(items: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "doc_id": item.doc_id,
            "title": item.title,
            "topic": item.topic,
            "final": item.final_score,
            "vector": item.vector_score,
            "keyword": item.keyword_score,
            "collab": item.collaborative_score,
            "chunk_id": item.chunk_id,
        }
        for item in items
    ]


def _render_status(config: KerConfig) -> None:
    local_docs = _count_files(config.paths.local_kb_dir, ".md")
    global_docs = _count_files(config.paths.global_kb_dir, ".md")
    local_index = _index_ready(config.paths.local_chroma_dir)
    global_index = _index_ready(config.paths.global_chroma_dir)

    cols = st.columns(4)
    cols[0].metric("Local docs", local_docs, "target 10")
    cols[1].metric("Global docs", global_docs, "target 10")
    cols[2].metric("Local index", "ready" if local_index else "missing")
    cols[3].metric("Global index", "ready" if global_index else "missing")

    if local_docs < 10 or global_docs < 10:
        st.warning("Документы KER еще не подготовлены. Используйте кнопку генерации данных в sidebar.")
    if not local_index or not global_index:
        st.warning("Индексы KER еще не готовы. Соберите их через sidebar перед рекомендациями.")


def _render_result(result: RecommendationResult, threshold: float) -> None:
    st.markdown("### Gate decision")
    left, right, third = st.columns([1.1, 1.1, 1.4])
    left.metric("Local coverage", f"{result.local_coverage_score:.4f}")
    right.metric("Threshold", f"{threshold:.2f}")
    third.metric(
        "Decision",
        "recommend global source" if result.recommendation_needed else "local KB is enough",
    )

    if result.local_best_match:
        st.markdown(
            f"""
            <div class="ker-card">
              <span class="ker-pill">Best local match</span>
              <h4>{result.local_best_match.title}</h4>
              <div class="ker-muted">{result.local_best_match.doc_id} · {result.local_best_match.topic}</div>
              <p>{result.local_best_match.content_preview}</p>
              <div class="ker-muted">
                vector={result.local_best_match.vector_score} ·
                keyword={result.local_best_match.keyword_score} ·
                final={result.local_best_match.final_score}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not result.recommendation_needed:
        st.success("Внешняя рекомендация не нужна: локальная база покрывает вопрос.")
        return

    st.markdown("### Recommended global sources")
    st.dataframe(_as_rows(result.recommendations), use_container_width=True, hide_index=True)
    for idx, item in enumerate(result.recommendations, start=1):
        st.markdown(
            f"""
            <div class="ker-card">
              <span class="ker-pill">Recommendation {idx}</span>
              <h4>{item.title}</h4>
              <div class="ker-score">{item.final_score:.4f}</div>
              <div class="ker-muted">
                {item.doc_id} · {item.topic} · vector={item.vector_score} ·
                keyword={item.keyword_score} · collab={item.collaborative_score}
              </div>
              <p><b>Reason:</b> {item.reason}</p>
              <p>{item.content_preview}</p>
              <a href="{item.source_url}" target="_blank">Open source page</a>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_catalog(config: KerConfig) -> None:
    items = load_items(config)
    local_rows = []
    global_rows = []
    for item in items.values():
        row = {
            "doc_id": item.doc_id,
            "title": item.title,
            "topic": item.topic,
            "keywords": item.keywords,
            "source": item.source_name,
        }
        if item.kb == "local":
            local_rows.append(row)
        else:
            global_rows.append(row)
    st.markdown("### Local student KB")
    st.dataframe(local_rows, use_container_width=True, hide_index=True)
    st.markdown("### Global reference KB")
    st.dataframe(global_rows, use_container_width=True, hide_index=True)


def _render_collab(config: KerConfig, user_id: str) -> None:
    interactions = load_interactions(config)
    query_history = _read_csv(config.paths.mock_recsys_dir / "query_history.csv")
    query_batches = _read_csv(config.paths.mock_recsys_dir / "user_query_batches.csv")
    seen = sorted(user_seen_doc_ids(config, user_id))
    st.markdown("### Collaborative filtering mock DB")
    cols = st.columns(3)
    cols[0].metric("Interactions", len(interactions))
    cols[1].metric("Current user", user_id)
    cols[2].metric("Seen docs", len(seen))
    st.markdown("Seen by current user:")
    st.write(seen or "No interactions for this user. Popularity fallback will be used.")
    if query_history:
        st.markdown("Query history generated for collaborative filtering:")
        st.dataframe(query_history, use_container_width=True, hide_index=True)
    if query_batches:
        with st.expander("Question batches by user"):
            st.dataframe(query_batches, use_container_width=True, hide_index=True)
    st.dataframe(interactions, use_container_width=True, hide_index=True)


def _render_eval(config: KerConfig, k: int) -> None:
    st.markdown("### Offline metrics")
    if st.button("Run offline evaluation", type="primary"):
        with st.spinner("Running KER eval..."):
            metrics = evaluate(config, k=k)
            config.paths.eval_results_path.write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            st.session_state["ker_eval_metrics"] = metrics

    metrics = st.session_state.get("ker_eval_metrics")
    if metrics is None and config.paths.eval_results_path.exists():
        metrics = json.loads(config.paths.eval_results_path.read_text(encoding="utf-8"))

    if not metrics:
        st.info("Запустите offline evaluation, чтобы увидеть Precision@K, Coverage, Diversity и Novelty.")
        return

    cols = st.columns(5)
    cols[0].metric(f"Precision@{k}", metrics.get(f"precision_at_{k}"))
    cols[1].metric("Coverage", metrics.get("coverage"))
    cols[2].metric("Diversity", metrics.get("diversity_score"))
    cols[3].metric("Novelty", metrics.get("novelty_score"))
    cols[4].metric("Covered accuracy", metrics.get("covered_no_recommendation_accuracy"))

    st.markdown("### User test metrics")
    user_metrics = metrics.get("user_test_metrics") or compute_user_test_metrics(config)
    cols = st.columns(4)
    cols[0].metric("Acceptance rate", user_metrics.get("acceptance_rate"))
    cols[1].metric("Usefulness avg", user_metrics.get("avg_usefulness_score"))
    cols[2].metric("Test score gain", user_metrics.get("avg_test_score_gain"))
    cols[3].metric("Events", user_metrics.get("events"))

    with st.expander("Evaluation cases"):
        st.dataframe(metrics.get("cases", []), use_container_width=True, hide_index=True)

    with st.expander("Raw user test events"):
        st.dataframe(_read_csv(config.paths.user_test_events_path), use_container_width=True, hide_index=True)


def _sidebar_config(base_config: KerConfig) -> tuple[KerConfig, str, int]:
    st.sidebar.header("KER controls")
    st.sidebar.caption("Data and indexes")
    if st.sidebar.button("Generate MVP data"):
        with st.spinner("Generating documents and CSV..."):
            stats = prepare_mvp_data(base_config, overwrite=True)
        st.sidebar.success(f"Generated: {stats['documents_total']} docs")

    if st.sidebar.button("Build both indexes"):
        with st.spinner("Building local and global Chroma indexes..."):
            build_ker_indexes(base_config, force=True, kb="all")
        st.sidebar.success("Indexes built")

    st.sidebar.divider()
    st.sidebar.caption("Scoring")
    threshold = st.sidebar.slider("Local coverage threshold", 0.10, 0.95, 0.55, 0.01)
    vector_weight = st.sidebar.slider("Vector weight", 0.00, 1.00, 0.60, 0.05)
    keyword_weight = st.sidebar.slider("Keyword weight", 0.00, 1.00, 0.30, 0.05)
    collab_weight = st.sidebar.slider("Collaborative weight", 0.00, 1.00, 0.10, 0.05)
    weight_sum = max(0.01, vector_weight + keyword_weight + collab_weight)
    scoring = KerScoringConfig(
        vector_weight=vector_weight / weight_sum,
        keyword_weight=keyword_weight / weight_sum,
        collaborative_weight=collab_weight / weight_sum,
        local_vector_weight=base_config.scoring.local_vector_weight,
        local_keyword_weight=base_config.scoring.local_keyword_weight,
        coverage_threshold=threshold,
        top_k=base_config.scoring.top_k,
        candidate_k=base_config.scoring.candidate_k,
    )
    config = replace(base_config, scoring=scoring)

    top_k = st.sidebar.slider("Top-K recommendations", 1, 5, 3, 1)
    users = [row.get("user_id", "") for row in _read_csv(base_config.paths.mock_recsys_dir / "users.csv")]
    if not users:
        users = ["u_student_01"]
    user_id = st.sidebar.selectbox("Mock user", users, index=0)
    return config, user_id, top_k


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="KER MVP Demo", layout="wide")
    _inject_style()

    base_config = KerConfig()
    config, user_id, top_k = _sidebar_config(base_config)

    st.markdown(
        """
        <div class="ker-hero">
          <h1>Knowledge Expansion Recommender</h1>
          <p class="ker-subtitle">
            MVP демонстрирует момент, когда локального RAG-контекста недостаточно,
            и система рекомендует внешний учебный источник из global_reference_kb.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_status(config)

    tab_demo, tab_catalog, tab_collab, tab_eval = st.tabs(
        ["Recommendation demo", "Knowledge bases", "Collaborative data", "Evaluation"]
    )

    with tab_demo:
        st.markdown("### Ask a question")
        sample_name = st.selectbox("Sample scenario", list(SAMPLE_QUERIES), index=2)
        default_question = SAMPLE_QUERIES[sample_name]
        question = st.text_area("Question", value=default_question, height=90)
        run = st.button("Run KER recommendation", type="primary")

        if run:
            try:
                with st.spinner("Searching local KB and, if needed, global KB..."):
                    result = recommend(question, user_id, config=config, top_k=top_k)
                st.session_state["ker_last_result"] = result
            except Exception as exc:
                st.error(str(exc))

        result = st.session_state.get("ker_last_result")
        if result:
            _render_result(result, config.scoring.coverage_threshold)
        else:
            st.info("Запустите пример. Covered-запросы остаются в local KB, gap-запросы получают global recommendations.")

    with tab_catalog:
        try:
            _render_catalog(config)
        except Exception as exc:
            st.error(str(exc))

    with tab_collab:
        try:
            _render_collab(config, user_id)
        except Exception as exc:
            st.error(str(exc))

    with tab_eval:
        _render_eval(config, k=top_k)


if __name__ == "__main__":
    main()
