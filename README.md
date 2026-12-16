# PubMed Case Reports Search & RAG

Гибридный поиск и RAG-навигация по 5 922 клиническим случаям из датасета [`awinml/pubmed_case_reports`](https://huggingface.co/datasets/awinml/pubmed_case_reports) (лицензии CC BY и CC BY-NC).

## Архитектура

1. **Подготовка корпуса и чанкинг** (`src/data.py`):
   - Воспроизводимая фильтрация по лицензиям с проверкой SHA-256 исходного и итогового паркета.
   - Нарезка по границам предложений (`256` токенов, `overlap=25`, 71 035 чанков).
2. **Гибридный ретривал (top-20)** (`src/index.py`, `src/engine.py`):
   - **BM25** (`k1=1.5`, `b=0.75`) с max-pooling по документу (вес `0.3`).
   - **Dense IVF-INT8**: эмбеддинги `sentence-transformers/all-MiniLM-L6-v2` + собственный кластерный индекс IVF (`n_list=266`, `n_probe=24`) со скалярным квантованием в `int8` (вес `0.7`).
3. **Реранкинг (top-5)** (`src/engine.py`):
   - `cross-encoder/ms-marco-MiniLM-L12-v2` оценивает все чанки топ-20 кандидатов и выбирает лучший фрагмент для каждой статьи.
4. **Опциональный LLM-слой** (`src/llm.py`):
   - На GPU: локальная `Qwen/Qwen3.5-4B-Base` (ленивая загрузка).
   - На CPU-облаке: опциональное подключение любого OpenAI-совместимого API через `LLM_API_KEY`.

## Деплой по ссылке (GitHub + Streamlit Community Cloud)

1. Соберите индекс один раз в Google Colab (с GPU) или локально:
   ```bash
   pip install -r requirements.txt
   python -m scripts.build_index
   ```
   Скрипт создаст готовый архив `data/pubmed_artifacts.zip` (~120–150 МБ).
2. Залейте репозиторий на GitHub, создайте **Release** (тег `v1.0`) и прикрепите `pubmed_artifacts.zip`.
3. Подключите репозиторий на [share.streamlit.io](https://share.streamlit.io), выберите `app.py` и добавьте в **Secrets**:
   ```toml
   ARTIFACTS_URL = "https://github.com/<user>/<repo>/releases/download/v1.0/pubmed_artifacts.zip"
   ```
   Опционально (чтобы на бесплатном CPU работали HyDE и RAG-ответ):
   ```toml
   LLM_API_KEY = "..."
   LLM_API_BASE = "https://openrouter.ai/api/v1"
   LLM_API_MODEL = "qwen/qwen-2.5-7b-instruct:free"
   ```

## Локальный запуск

```bash
pip install -r requirements.txt
python -m scripts.build_index
streamlit run app.py
```

## Дисклеймер

Ответы и найденные фрагменты предназначены для навигации по научным статьям и не являются медицинскими рекомендациями. Все утверждения необходимо проверять по первоисточникам.
