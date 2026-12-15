import math
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from transformers import AutoModel, AutoTokenizer

from src.config import DENSE_MODEL_ID, DENSE_REVISION, MODELS_DIR, SEED


def tokenize_bm25(text: str) -> list[str]:
    text = re.sub(r"[^\w\s']", "", text).lower()
    return re.sub(r"\s+", " ", text).split()


def build_bm25_index(texts: list[str], batch_size: int = 1024):
    postings: dict[str, dict[int, int]] = {}
    lengths = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        for offset, text in enumerate(batch):
            doc_id = start + offset
            words = tokenize_bm25(text)
            lengths.append(len(words))
            for word in words:
                bucket = postings.setdefault(word, {})
                bucket[doc_id] = bucket.get(doc_id, 0) + 1
    lengths_arr = np.array(lengths, dtype=np.int32)
    return postings, lengths_arr, float(lengths_arr.mean())


def bm25_search(index, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    postings, doc_lengths, avg_len = index
    n_docs = len(doc_lengths)
    scores = np.zeros(n_docs, dtype=np.float32)
    for word in query_tokens:
        cur_postings = postings.get(word)
        if not cur_postings:
            continue
        df = len(cur_postings)
        idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        for doc_id, tf in cur_postings.items():
            scores[doc_id] += idf * (k1 + 1) * tf / (tf + k1 * (1 - b + b * doc_lengths[doc_id] / avg_len))
    return scores


def load_dense_encoder(device: str, models_dir: Path = MODELS_DIR):
    torch.manual_seed(SEED)
    if device == "cpu":
        torch.set_num_threads(4)
    local = models_dir / "dense"
    source = str(local) if (local / "model.safetensors").is_file() else DENSE_MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(source, revision=DENSE_REVISION)
    model = AutoModel.from_pretrained(source, revision=DENSE_REVISION, use_safetensors=True)
    model.to(device).eval()
    return model, tokenizer


def encode_texts(texts: list[str], model, tokenizer, max_len: int = 512) -> np.ndarray:
    enc = tokenizer(
        texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt"
    ).to(model.device)
    with torch.inference_mode():
        token_emb = model(**enc)[0]
        mask = enc["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
        emb = (token_emb * mask).sum(1) / torch.clamp(mask.sum(1), min=1e-9)
    return F.normalize(emb, p=2, dim=1).cpu().numpy()


def encode_corpus_blocks(texts: list[str], model, tokenizer, cache_dir: Path, batch_size: int) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    blocks = []
    for start in range(0, len(texts), 1024):
        part = texts[start : start + 1024]
        block_path = cache_dir / f"{start:06d}.npy"
        emb = None
        if block_path.exists():
            try:
                emb = np.load(block_path, allow_pickle=False)
                valid = (
                    emb.shape == (len(part), 384)
                    and emb.dtype == np.float32
                    and np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
                )
                if not valid:
                    emb = None
            except (ValueError, EOFError, OSError):
                emb = None
        if emb is None:
            batches = [
                encode_texts(part[i : i + batch_size], model, tokenizer)
                for i in range(0, len(part), batch_size)
            ]
            emb = np.vstack(batches)
            assert emb.shape == (len(part), 384) and np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
            tmp = block_path.with_suffix(".tmp.npy")
            np.save(tmp, emb)
            tmp.replace(block_path)
        blocks.append(emb)
        print(f"Encoded {start + len(part)} / {len(texts)}", flush=True)
    return np.vstack(blocks)


def build_ivf_int8(database: np.ndarray):
    n_list = int(len(database) ** 0.5)
    with threadpool_limits(limits=3):
        kmeans = KMeans(n_clusters=n_list, init="k-means++", n_init=1, random_state=SEED)
        kmeans.fit(database)
    lists = [np.flatnonzero(kmeans.labels_ == i).astype(np.int32) for i in range(n_list)]
    offsets = np.cumsum([0] + [len(x) for x in lists], dtype=np.int64)
    ids = np.concatenate(lists)

    scales = np.maximum(np.abs(database).max(axis=1), 1e-12) / 127.0
    int8_vecs = np.clip(np.rint(database / scales[:, None]), -127, 127).astype(np.int8)
    return kmeans.cluster_centers_.astype(np.float32), ids, offsets, int8_vecs, scales.astype(np.float32)


def save_artifacts(artifacts_dir: Path, chunks: pd.DataFrame, bm25_index, ivf_data):
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    chunks.to_parquet(artifacts_dir / "chunks.parquet", index=False)
    with (artifacts_dir / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25_index, f, protocol=pickle.HIGHEST_PROTOCOL)
    centroids, ids, offsets, int8_vecs, scales = ivf_data
    np.savez(
        artifacts_dir / "ivf_int8.npz",
        centroids=centroids,
        ids=ids,
        offsets=offsets,
        int8_vecs=int8_vecs,
        scales=scales,
    )
