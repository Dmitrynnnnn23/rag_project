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
4. **Опциональный LLM-слой** (`src/llm.py`, `Qwen/Qwen3.5-4B-Base`, ленивая загрузка):
   - **HyDE**: генерация 3 гипотетических клинических фрагментов и усреднение их эмбеддингов перед поиском.
   - **Grounded RAG**: ответ до 120 слов строго по 5 найденным фрагментам с автоматической валидацией цитируемых `PMCID`.

## Структура проекта

```text
pubmed-case-search/
├── app.py                  # Веб-интерфейс на Streamlit
├── requirements.txt
├── scripts/
│   └── build_index.py      # Сборка корпуса, эмбеддингов, BM25 и IVF-INT8
└── src/
    ├── config.py           # Пути, модели, ревизии HF, гиперпараметры
    ├── data.py             # Скачивание PubMed, фильтр лицензий, чанкинг
    ├── index.py            # BM25, энкодинг MiniLM, IVF-INT8
    ├── llm.py              # Ленивая загрузка Qwen3.5-4B, HyDE и RAG-ответ
    └── engine.py           # Гибридный поиск и Cross-Encoder реранкинг
```

## Быстрый старт

```bash
pip install -r requirements.txt

# 1. Скачать датасет и собрать индексы (сохраняются в data/)
python -m scripts.build_index

# 2. Запустить веб-интерфейс
streamlit run app.py
```

Для обычного поиска достаточно `all-MiniLM-L6-v2` и `ms-marco-MiniLM-L12-v2` (работают на GPU и CPU). Модель `Qwen/Qwen3.5-4B-Base` загружается только при первом запросе с включённым HyDE или генерацией ответа.

### Использование из Python

```python
from src.engine import PubMedSearchEngine

engine = PubMedSearchEngine()
hits = engine.search("Recurrent spontaneous pneumothorax", use_hyde=False)
print(hits[["pmcid", "title", "logit", "url"]])
```

## Дисклеймер

Ответы и найденные фрагменты предназначены для навигации по научным статьям и не являются медицинскими рекомендациями. Все утверждения необходимо проверять по первоисточникам.
