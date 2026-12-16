import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import (
    ARTIFACTS_DIR,
    ARTIFACTS_URL,
    BM25_WEIGHT,
    CONTEXT_K,
    DATA_DIR,
    DENSE_WEIGHT,
    DEVICE,
    LLM_API_BASE,
    LLM_API_KEY,
    LLM_API_MODEL,
    N_PROBE,
    RERANKER_MODEL_ID,
    RERANKER_REVISION,
    RETRIEVE_DEPTH,
)
from src.data import ensure_artifacts
from src.index import bm25_search, encode_texts, load_dense_encoder, tokenize_bm25
from src.llm import QwenGenerator


def _minmax(x: np.ndarray) -> np.ndarray:
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else np.zeros_like(x)


class PubMedSearchEngine:
    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        artifacts_dir: Path = ARTIFACTS_DIR,
        device: str = DEVICE,
        artifacts_url: str = ARTIFACTS_URL,
        llm_api_key: str = LLM_API_KEY,
        llm_api_base: str = LLM_API_BASE,
        llm_api_model: str = LLM_API_MODEL,
    ):
        self.device = device
        ensure_artifacts(artifacts_url, data_dir=data_dir, artifacts_dir=artifacts_dir)

        self.articles = pd.read_parquet(
            data_dir / "documents.parquet",
            columns=["doc_id", "title", "pmcid", "journal", "publication_date"],
        ).set_index("doc_id")
        self.chunks = pd.read_parquet(
            artifacts_dir / "chunks.parquet",
            columns=["doc_id", "chunk_num", "text"],
        )
        self.texts = self.chunks["text"].tolist()

        self.docs, self.doc_index = np.unique(self.chunks["doc_id"], return_inverse=True)
        self.doc_rows = self.chunks.groupby("doc_id").indices

        with (artifacts_dir / "bm25.pkl").open("rb") as f:
            self.bm25_index = pickle.load(f)

        with np.load(artifacts_dir / "ivf_int8.npz", allow_pickle=False) as z:
            self.centroids = z["centroids"]
            self.ivf_ids = z["ids"]
            self.ivf_offsets = z["offsets"]
            self.int8_vecs = z["int8_vecs"]
            self.scales = z["scales"]

        self.encoder, self.encoder_tok = load_dense_encoder(device)
        self.ce_tok = AutoTokenizer.from_pretrained(RERANKER_MODEL_ID, revision=RERANKER_REVISION)
        self.ce = (
            AutoModelForSequenceClassification.from_pretrained(RERANKER_MODEL_ID, revision=RERANKER_REVISION)
            .to(device)
            .eval()
        )
        self.llm = QwenGenerator(
            device=device,
            api_key=llm_api_key,
            api_base=llm_api_base,
            api_model=llm_api_model,
        )

    def _search_ivf(self, query_emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dist = ((query_emb - self.centroids) ** 2).sum(axis=1)
        best_c = np.argsort(dist, kind="stable")[:N_PROBE]
        ids = np.concatenate([self.ivf_ids[self.ivf_offsets[i] : self.ivf_offsets[i + 1]] for i in best_c])

        scores = np.empty(len(ids), dtype=np.float32)
        for start in range(0, len(ids), 4096):
            part = slice(start, start + 4096)
            scores[part] = self.int8_vecs[ids[part]].astype(np.float32) @ query_emb
        return ids, scores * self.scales[ids]

    def _rerank(self, query: str, doc_ids: np.ndarray, batch_size: int = 32) -> pd.DataFrame:
        chunk_ids = [i for d in doc_ids for i in self.doc_rows[d]]
        scores = {}
        for start in range(0, len(chunk_ids), batch_size):
            batch = chunk_ids[start : start + batch_size]
            enc = self.ce_tok(
                [query] * len(batch),
                [self.texts[i] for i in batch],
                padding=True,
                truncation="only_second",
                max_length=512,
                return_tensors="pt",
            ).to(self.ce.device)
            with torch.inference_mode():
                logits = self.ce(**enc).logits.flatten().float().cpu().tolist()
            scores.update(zip(batch, logits))

        rows = []
        for d in doc_ids:
            best_i = max(self.doc_rows[d], key=scores.get)
            rows.append((d, scores[best_i], int(self.chunks.at[best_i, "chunk_num"])))
        return pd.DataFrame(rows, columns=["doc_id", "logit", "chunk_num"])

    def search(self, query: str, use_hyde: bool = False) -> pd.DataFrame:
        query = query.strip()
        if not query or not any(ch.isalnum() for ch in query):
            raise ValueError("Введите текст запроса на английском.")
        if len(self.ce_tok.encode(query)) > 192:
            raise ValueError("Сократите запрос до 192 токенов.")

        inputs = self.llm.generate_hyde(query) if use_hyde else []
        inputs = inputs or [query]

        q_emb = encode_texts(inputs, self.encoder, self.encoder_tok).mean(axis=0)
        q_emb /= max(np.linalg.norm(q_emb), 1e-12)

        bm_scores = bm25_search(self.bm25_index, tokenize_bm25(query))
        lexical = np.full(len(self.docs), -np.inf)
        np.maximum.at(lexical, self.doc_index, bm_scores)

        ids, dense_scores = self._search_ivf(q_emb)
        dense = np.full(len(self.docs), -np.inf)
        np.maximum.at(dense, self.doc_index[ids], dense_scores)
        valid = np.isfinite(dense)
        dense[valid] = _minmax(dense[valid])
        dense[~valid] = 0.0

        hybrid = BM25_WEIGHT * _minmax(lexical) + DENSE_WEIGHT * dense
        top_docs = self.docs[np.argsort(-hybrid, kind="stable")[:RETRIEVE_DEPTH]]

        hits = self._rerank(query, top_docs)
        hits = hits.sort_values(["logit", "doc_id"], ascending=[False, True]).head(CONTEXT_K)
        hits = hits.merge(
            self.chunks[["doc_id", "chunk_num", "text"]],
            on=["doc_id", "chunk_num"],
            validate="one_to_one",
        )
        hits = hits.join(self.articles[["title", "pmcid", "journal", "publication_date"]], on="doc_id")
        hits["url"] = "https://pmc.ncbi.nlm.nih.gov/articles/" + hits["pmcid"] + "/"
        return hits.reset_index(drop=True)

    def answer(self, query: str, hits: pd.DataFrame) -> str:
        return self.llm.answer_with_citations(query, hits)
