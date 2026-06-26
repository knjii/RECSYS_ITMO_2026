# Knowledge Expansion Recommender MVP

KER MVP демонстрирует рекомендательный слой поверх локального RAG: если вопрос пользователя плохо покрывается локальной базой `local_student_kb`, система рекомендует конкретные внешние учебные фрагменты из `global_reference_kb`.

В MVP используются:
- две Markdown-базы знаний: локальная база студента и глобальная база рекомендаций;
- ChromaDB для векторного поиска;
- Ollama embeddings для поиска по новым вопросам;
- keyword overlap для лексического сигнала;
- mock collaborative filtering на CSV-истории пользователей;
- Streamlit UI для демонстрации;
- offline evaluation: `Precision@K`, `Coverage`, `Diversity`, `Novelty`, user-test метрики.

## 1. Требования

Рекомендуемая версия Python: `3.11`.

Минимальные внешние зависимости:

```powershell
pip install -r requirements_ker.txt
```

Нужен запущенный Ollama, потому что Chroma должен эмбеддить каждый новый вопрос:

```powershell
ollama serve
ollama pull qwen3-embedding:0.6b
```

Проверка:

```powershell
ollama list
python -m streamlit version
```

Важно: если команда `streamlit run ...` сломана в окружении, запускайте через модуль:

```powershell
python -m streamlit run src\ker_streamlit_app.py
```

## 2. Достаточная структура проекта

Достаточная структура нового репозитория, чтобы проект запускался без обращения к старому RAG-репозиторию:

```text
ker_mvp/
|-- README.md
|-- requirements_ker.txt
|-- .gitignore
|-- .env.example
|-- src/
|   |-- embeddings.py
|   |-- settings.py
|   |-- utils.py
|   |-- ker_chroma.py
|   |-- ker_config.py
|   |-- ker_prepare_mvp_data.py
|   |-- ker_build_indexes.py
|   |-- ker_recommend.py
|   |-- ker_eval.py
|   |-- ker_seed_collab_history.py
|   `-- ker_streamlit_app.py
|-- documents/
|   `-- ker/
|       |-- local_student_kb/
|       |-- global_reference_kb/
|       |-- mock_recsys/
|       |-- eval_queries.csv
|       |-- eval_results.json
|       `-- user_test_events.csv
`-- chroma_db_ker/              # generated locally, optional to commit
```

`chroma_db_ker/` можно не переносить: индекс пересобирается командой из раздела запуска. Если переносите индекс, учитывайте, что metadata может содержать старые absolute paths, поэтому надежнее пересобирать.

## 3. Достаточный список файлов для нового репозитория

### Python-модули

```text
src/ker_chroma.py
src/ker_config.py
src/ker_prepare_mvp_data.py
src/ker_build_indexes.py
src/ker_recommend.py
src/ker_eval.py
src/ker_seed_collab_history.py
src/ker_streamlit_app.py
```

Shared-модули из текущего RAG-проекта, которые KER реально импортирует:

```text
src/settings.py
src/embeddings.py
src/utils.py
```

Этого набора достаточно для KER. Старые файлы базового RAG (`app.py`, `query.py`, `rag_chain.py`, `retriever.py`, `ingest.py`, `pdf_parser.py`, `chunker.py`, Neo4j-модули, Phoenix/Ragas/DeepEval-модули) для standalone KER-репозитория не нужны.

### Конфиги и зависимости

```text
README.md
requirements_ker.txt
.gitignore
.env.example
```

В новом репозитории `.env.example` должен содержать хотя бы:

```env
EMBEDDINGS_BACKEND=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_EMBED_MODEL=qwen3-embedding:0.6b
OLLAMA_NUM_CTX=4096
OLLAMA_NUM_GPU=30
N_THREADS=4
```

### Данные

Чтобы проект запускался сразу после сборки индекса и не требовал генерации документов, перенесите готовые данные:

```text
documents/ker/local_student_kb/l01-ml-intro.md
documents/ker/local_student_kb/l02-linear-regression.md
documents/ker/local_student_kb/l03-linear-regression-loss.md
documents/ker/local_student_kb/l04-gradient-descent.md
documents/ker/local_student_kb/l05-linear-hyperparameters.md
documents/ker/local_student_kb/l06-numerical-data-intro.md
documents/ker/local_student_kb/l07-normalization.md
documents/ker/local_student_kb/l08-generalization-overfitting-intro.md
documents/ker/local_student_kb/l09-dataset-split.md
documents/ker/local_student_kb/l10-l2-regularization.md

documents/ker/global_reference_kb/g11-logistic-regression-intro.md
documents/ker/global_reference_kb/g12-logistic-probability.md
documents/ker/global_reference_kb/g13-logistic-loss-regularization.md
documents/ker/global_reference_kb/g14-classification-intro.md
documents/ker/global_reference_kb/g15-thresholds-confusion-matrix.md
documents/ker/global_reference_kb/g16-precision-recall-f1.md
documents/ker/global_reference_kb/g17-roc-auc.md
documents/ker/global_reference_kb/g18-decision-trees.md
documents/ker/global_reference_kb/g19-kmeans-clustering.md
documents/ker/global_reference_kb/g20-pca-decomposition.md
```

Mock collaborative data и evaluation data:

```text
documents/ker/mock_recsys/users.csv
documents/ker/mock_recsys/items.csv
documents/ker/mock_recsys/interactions.csv
documents/ker/mock_recsys/user_query_batches.csv
documents/ker/mock_recsys/query_history.csv
documents/ker/eval_queries.csv
documents/ker/user_test_events.csv
documents/ker/eval_results.json
```

Создайте также пустую папку:

```text
documents/ker/_empty_pdf/.gitkeep
```

Она не содержит данных, но используется как безопасная пустая директория для Markdown-only индексации.

### Индексы Chroma

Переносить `chroma_db_ker/` необязательно. Рекомендуемый вариант: не коммитить индексы, а пересобрать их в новом окружении:

```powershell
python src\ker_build_indexes.py --force
```

Если нужен полностью готовый архив "запустил и открыл UI", можно передать:

```text
chroma_db_ker/local_student_kb/
chroma_db_ker/global_reference_kb/
```

Но это менее надежно: старые Chroma metadata могут содержать absolute paths из исходной машины.

### Рекомендуемый `.gitignore`

```gitignore
__pycache__/
*.py[cod]
.venv/
env/
.env
chroma_db_ker/
.streamlit/
```

Если хотите версионировать готовые Markdown/CSV данные, не игнорируйте `documents/ker/`.

## 4. Настройка окружения

Создайте окружение:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements_ker.txt
```

Создайте `.env` из `.env.example`:

```powershell
Copy-Item .env.example .env
```

Минимальные переменные для KER:

```env
EMBEDDINGS_BACKEND=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_EMBED_MODEL=qwen3-embedding:0.6b
OLLAMA_NUM_CTX=4096
OLLAMA_NUM_GPU=30
N_THREADS=4
```

Если Ollama работает на CPU, можно снизить GPU-параметры:

```env
OLLAMA_NUM_GPU=0
```

## 5. Первый запуск с нуля

Из корня репозитория:

```powershell
python src\ker_prepare_mvp_data.py --overwrite
python src\ker_build_indexes.py --force
python src\ker_seed_collab_history.py --top-k 3
python src\ker_eval.py --k 3
```

Что делают команды:

- `ker_prepare_mvp_data.py` создает 20 Markdown-документов и базовые CSV.
- `ker_build_indexes.py` строит два Chroma-индекса: local и global.
- `ker_seed_collab_history.py` прогоняет 60 дополнительных вопросов, по 12 на пользователя, и насыщает collaborative history.
- `ker_eval.py` считает offline/user-test метрики.

## 6. Запуск Streamlit UI

```powershell
python -m streamlit run src\ker_streamlit_app.py --server.port 8502
```

В UI доступны вкладки:

- `Recommendation demo`: ручная проверка вопроса, local coverage gate, global recommendations.
- `Knowledge bases`: список local/global документов.
- `Collaborative data`: пользователи, interactions, query history, batch questions.
- `Evaluation`: offline metrics и user-test metrics.

## 7. Быстрый CLI-тест

Covered-запрос, рекомендация не должна понадобиться:

```powershell
python src\ker_recommend.py "Как linear regression использует weight и bias?" --user-id u_student_01 --top-k 3
```

Gap-запрос, должна появиться рекомендация из global KB:

```powershell
python src\ker_recommend.py "Что такое precision, recall и F1 score?" --user-id u_student_03 --top-k 3
```

JSON-вывод:

```powershell
python src\ker_recommend.py "Как K-means группирует объекты без labels и что такое inertia?" --user-id u_student_04 --top-k 3 --json
```

## 8. Как работает рекомендация

Пайплайн:

1. Пользователь задает вопрос.
2. KER ищет похожие чанки в `local_student_kb`.
3. Считается `local_coverage_score`.
4. Если `local_coverage_score >= 0.55`, внешняя рекомендация не нужна.
5. Если score ниже порога, KER ищет кандидатов в `global_reference_kb`.
6. Каждый кандидат получает итоговый score:

```text
final_score =
0.60 * vector_score +
0.30 * keyword_score +
0.10 * collaborative_score
```

7. UI показывает top-K документов, score breakdown, объяснение и ссылку на источник.

## 9. Метрики

Offline metrics:

- `Precision@K`: доля релевантных документов среди первых K рекомендаций.
- `Coverage`: доля global-документов, которые хотя бы раз были рекомендованы.
- `Diversity score`: разнообразие тем внутри top-K.
- `Novelty score`: доля рекомендаций, которых пользователь еще не видел в `interactions.csv`.
- `covered_no_recommendation_accuracy`: доля covered-запросов, для которых система правильно не рекомендовала внешний источник.

User-test metrics:

- `acceptance_rate`: доля принятых рекомендаций.
- `avg_usefulness_score`: средняя субъективная полезность.
- `avg_test_score_gain`: средний рост тестового результата после изучения источника.

## 10. Частые ошибки

### Chroma search failed / Ollama connection refused

Причина: Ollama не запущен или недоступен по `127.0.0.1:11434`.

Решение:

```powershell
ollama serve
ollama pull qwen3-embedding:0.6b
```

После этого повторите запрос в UI.

### Index not found

Соберите индексы:

```powershell
python src\ker_build_indexes.py --force
```

Или нажмите `Build both indexes` в Streamlit sidebar.

### `streamlit.cli` not found

Используйте:

```powershell
python -m streamlit run src\ker_streamlit_app.py
```

### Низкий `Precision@3`

Для многих eval-вопросов задан один правильный документ, а `Precision@3` делит на 3. Если правильный документ на первом месте, score все равно будет `1/3 = 0.3333`. Для MVP полезно дополнительно смотреть, есть ли ожидаемый документ в top-3.

### `Novelty=0.0`

После насыщения collaborative history пользователи уже видели почти все документы, которые система рекомендует. Это ожидаемо для текущего mock-набора. Для демонстрации novelty используйте нового пользователя без истории или отдельный sparse history сценарий.
