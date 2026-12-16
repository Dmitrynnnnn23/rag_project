import os
import streamlit as st

from src.config import ARTIFACTS_URL, LLM_API_BASE, LLM_API_KEY, LLM_API_MODEL
from src.engine import PubMedSearchEngine

st.set_page_config(page_title="PubMed Case Reports Search", layout="wide")
st.title("Поиск по клиническим случаям PubMed")
st.caption("5 922 статьи · Hybrid BM25 + IVF-INT8 MiniLM · Cross-Encoder Rerank · Опциональный RAG")


def get_setting(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return os.environ.get(key, default).strip()


@st.cache_resource(show_spinner="Загрузка индексов и моделей (при первом старте может занять 1–2 минуты)...")
def get_engine():
    return PubMedSearchEngine(
        artifacts_url=get_setting("ARTIFACTS_URL", ARTIFACTS_URL),
        llm_api_key=get_setting("LLM_API_KEY", LLM_API_KEY),
        llm_api_base=get_setting("LLM_API_BASE", LLM_API_BASE),
        llm_api_model=get_setting("LLM_API_MODEL", LLM_API_MODEL),
    )


try:
    engine = get_engine()
except Exception as e:
    st.error(f"Не удалось инициализировать поисковый движок: {e}")
    st.stop()

llm_enabled = engine.llm.mode != "disabled"

query = st.text_area(
    "Запрос (на английском)",
    value="What changes in vision have patients with giant cell arteritis experienced?",
    height=80,
)
col1, col2 = st.columns([1, 3])
use_hyde = col1.checkbox("HyDE", value=False, disabled=not llm_enabled)
use_rag = col2.checkbox("Сгенерировать ответ со ссылками [PMCID]", value=False, disabled=not llm_enabled)

if not llm_enabled:
    st.caption(
        "Сервис запущен на CPU: гибридный поиск и Cross-Encoder реранкинг работают полностью. "
        "Для HyDE и генерации ответа нужен GPU (локальный Qwen3.5-4B) или секрет `LLM_API_KEY`."
    )

if st.button("Найти", type="primary"):
    try:
        with st.spinner("Поиск и реранкинг..."):
            hits = engine.search(query, use_hyde=use_hyde)

        if use_rag:
            with st.spinner("Генерация ответа..."):
                ans = engine.answer(query, hits)
            st.info(ans)
            st.caption("ID статей проверены автоматически. Сверяйте медицинские утверждения с первоисточниками.")

        for i, r in enumerate(hits.itertuples(), 1):
            st.markdown(f"**{i}. [{r.title}]({r.url})**")
            st.caption(f"{r.pmcid} · {r.journal} · {r.publication_date} · score: {r.logit:.2f}")
            with st.expander("Фрагмент статьи"):
                st.write(r.text)
            st.divider()
    except Exception as e:
        st.error(f"Ошибка: {e}")
