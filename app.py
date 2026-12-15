import streamlit as st

from src.engine import PubMedSearchEngine

st.set_page_config(page_title="PubMed Case Reports Search", layout="wide")
st.title("Поиск по клиническим случаям PubMed")
st.caption("5 922 статьи · Hybrid BM25 + IVF-INT8 MiniLM · Cross-Encoder Rerank · Опциональный Qwen3.5-4B")


@st.cache_resource
def get_engine():
    return PubMedSearchEngine()


engine = get_engine()

query = st.text_area(
    "Запрос (на английском)",
    value="What changes in vision have patients with giant cell arteritis experienced?",
    height=80,
)
col1, col2 = st.columns([1, 3])
use_hyde = col1.checkbox("HyDE (Qwen3.5-4B)", value=False)
use_rag = col2.checkbox("Сгенерировать ответ со ссылками (Qwen3.5-4B)", value=False)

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
