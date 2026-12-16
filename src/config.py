import os
from pathlib import Path
import torch

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

SEED = 20260605
DEVICE = os.environ.get("PUBMED_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = DATA_DIR / "artifacts"
MODELS_DIR = DATA_DIR / "models"

ARTIFACTS_URL = os.environ.get("ARTIFACTS_URL", "").strip()
ARTIFACTS_ARCHIVE = DATA_DIR / "pubmed_artifacts.zip"

LLM_API_KEY = os.environ.get("LLM_API_KEY", "").strip()
LLM_API_BASE = os.environ.get("LLM_API_BASE", "https://api.openai.com/v1").strip().rstrip("/")
LLM_API_MODEL = os.environ.get("LLM_API_MODEL", "gpt-4o-mini").strip()
ENABLE_CPU_LLM = os.environ.get("ENABLE_CPU_LLM", "0") == "1"

DATASET_REPO = "awinml/pubmed_case_reports"
DATASET_FILE = "data/train-00000-of-00001.parquet"
DATASET_REVISION = "4f89ea33655cd67bba46222e3765acc108a7d783"
RAW_SHA256 = "024a0d12cfc869d799402cb7c6cff48f82741ec73a183a75a01da2b8f1b4f3fa"
CORPUS_SHA256 = "f2e0eabea3ff87a83b7205df336d10406a91858617de4588818738a13934ceaa"

DENSE_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DENSE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

RERANKER_MODEL_ID = "cross-encoder/ms-marco-MiniLM-L12-v2"
RERANKER_REVISION = "7b0235231ca2674cb8ca8f022859a6eba2b1c968"

LLM_MODEL_ID = "Qwen/Qwen3.5-4B-Base"
LLM_REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"

CHUNK_SIZE = 256
CHUNK_OVERLAP = 25
N_PROBE = 24
RETRIEVE_DEPTH = 20
CONTEXT_K = 5
BM25_WEIGHT = 0.3
DENSE_WEIGHT = 0.7
