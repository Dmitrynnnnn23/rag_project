import gc
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from src.config import (
    CORPUS_SHA256,
    DATA_DIR,
    DATASET_FILE,
    DATASET_REPO,
    DATASET_REVISION,
    RAW_SHA256,
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def table_hash(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for row in df.itertuples(index=False, name=None):
        h.update(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build_corpus(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    data_dir.mkdir(parents=True, exist_ok=True)
    corpus_file = data_dir / "documents.parquet"
    if corpus_file.exists():
        corpus = pd.read_parquet(corpus_file)
        assert table_hash(corpus) == CORPUS_SHA256
        return corpus

    raw_path = data_dir / "raw" / "train.parquet"
    if not raw_path.exists():
        raw_path = Path(
            hf_hub_download(
                DATASET_REPO,
                repo_type="dataset",
                filename=DATASET_FILE,
                revision=DATASET_REVISION,
            )
        )

    assert file_sha256(raw_path) == RAW_SHA256
    cols = [
        "pmcid", "title", "body_text", "abstract",
        "journal", "publication_date", "article_link", "license",
    ]
    df = pq.read_table(raw_path, columns=cols).to_pandas()

    df["text_clean"] = df["body_text"].fillna("").str.strip()
    df["title"] = df["title"].fillna("").str.strip()
    df["words"] = df["text_clean"].apply(lambda x: len(x.split()))
    assert df["pmcid"].is_unique
    df = df[df["words"] > 0].copy()
    assert df["text_clean"].is_unique
    assert df["title"].ne("").all()

    lic = df["license"].fillna("").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    by = lic.str.contains(
        r"creative commons attribution license\b|\bcc by license\b|creative commons attribution \(cc by\) license"
    )
    nc = lic.str.contains(
        r"creative commons attribution non-commercial license\b|"
        r"creative commons attribution-noncommercial 4\.0 license|"
        r"creative commons attribution-noncommercial-4\.0 international license"
    )
    skip = lic.str.contains("deriv|share|by-nc-nd|by-nd|by-sa|by-nc-sa|no commercial use|rights reserved")
    keep = (by | nc) & ~skip

    ambiguous = keep & (
        lic.str.contains(r"same licen[cs]e|alike")
        | (by & lic.str.contains(r"non[- ]?commercial|by[- ]nc|not used for commercial"))
        | (nc & lic.str.contains("licenses/by/"))
        | (by & nc)
    )
    assert set(df.loc[ambiguous, "pmcid"]) == {"PMC6200618", "PMC6434350", "PMC8752925", "PMC5778678"}
    keep = keep & ~ambiguous

    df.loc[keep & by, "license_group"] = "CC BY"
    df.loc[keep & nc, "license_group"] = "CC BY-NC"
    df["license_truncated"] = lic.str.endswith("(")

    out_cols = [
        "pmcid", "title", "abstract", "journal", "publication_date",
        "article_link", "license", "license_group", "license_truncated",
    ]
    corpus = df.loc[keep, out_cols].copy()
    corpus["doc_id"] = corpus["pmcid"].str[3:].astype("int64")
    corpus["text"] = [t + "\n\n" + b for t, b in zip(corpus["title"], df.loc[keep, "text_clean"])]
    corpus["words"] = corpus["text"].apply(lambda x: len(x.split()))
    corpus = corpus[["doc_id", "text", "words"] + out_cols].reset_index(drop=True)

    assert len(corpus) == 5922
    assert table_hash(corpus) == CORPUS_SHA256
    corpus.to_parquet(corpus_file, index=False)
    del df
    gc.collect()
    return corpus


def sentence_chunk_offsets(doc: str, tokenizer, size: int, overlap: int) -> list[tuple[int, int, int, int]]:
    tokens = tokenizer(
        doc, add_special_tokens=False, return_offsets_mapping=True, verbose=False
    )["offset_mapping"]
    starts = np.array([x[0] for x in tokens])
    boundaries = []
    for m in re.finditer(r'[.!?][”")\]]*\s+(?=[A-Z0-9("])', doc):
        if re.search(
            r"\b(?:Dr|Mr|Mrs|Ms|Fig|Figs|vs|al|No|e\.g|i\.e)$",
            doc[max(0, m.start() - 10) : m.start()],
            flags=re.I,
        ):
            continue
        boundaries.append(m.end())

    ends = np.searchsorted(starts, boundaries)
    n_tokens = len(tokens)
    chunks, start = [], 0
    while start < n_tokens:
        end = min(start + size, n_tokens)
        if end < n_tokens:
            j = np.searchsorted(ends, end, side="right") - 1
            if j >= 0 and ends[j] > start + overlap:
                end = int(ends[j])
        chunks.append((start, end, tokens[start][0], tokens[end - 1][1]))
        if end == n_tokens:
            break
        start = end - overlap
    return chunks


def make_chunks(corpus: pd.DataFrame, tokenizer, size: int = 256, overlap: int = 25) -> pd.DataFrame:
    assert 0 <= overlap < size
    rows = []
    for doc, doc_id in zip(corpus["text"], corpus["doc_id"]):
        for i, (start, end, left, right) in enumerate(sentence_chunk_offsets(doc, tokenizer, size, overlap)):
            rows.append((len(rows), doc_id, start, end, left, right, i, end - start, doc[left:right]))
    chunks = pd.DataFrame(
        rows,
        columns=[
            "chunk_id", "doc_id", "token_start", "token_end",
            "char_start", "char_end", "chunk_num", "n_tokens", "text",
        ],
    )
    assert chunks["n_tokens"].between(1, size).all()
    assert chunks["doc_id"].nunique() == len(corpus)
    return chunks
