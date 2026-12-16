from src.config import ARTIFACTS_ARCHIVE, ARTIFACTS_DIR, CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR, DEVICE
from src.data import build_corpus, make_chunks, pack_artifacts
from src.index import build_bm25_index, build_ivf_int8, encode_corpus_blocks, load_dense_encoder, save_artifacts

print("1/5 Загрузка и проверка корпуса PubMed...")
corpus = build_corpus(DATA_DIR)
print(f"Статей в корпусе: {len(corpus)}")

print("2/5 Нарезка статей по предложениям...")
encoder, tokenizer = load_dense_encoder(DEVICE)
chunks = make_chunks(corpus, tokenizer, CHUNK_SIZE, CHUNK_OVERLAP)
assert len(chunks) == 71035, f"Ожидалось 71035 чанков, получено {len(chunks)}"

print(f"3/5 Кодирование {len(chunks)} чанков на {DEVICE}...")
batch_size = 128 if DEVICE.startswith("cuda") else 32
embeddings = encode_corpus_blocks(
    chunks["text"].tolist(), encoder, tokenizer, ARTIFACTS_DIR / "emb_cache", batch_size
)

print("4/5 Сборка BM25 и IVF-INT8...")
bm25_index = build_bm25_index(chunks["text"].tolist())
ivf_data = build_ivf_int8(embeddings)
save_artifacts(ARTIFACTS_DIR, chunks, bm25_index, ivf_data)

print("5/5 Упаковка архива для GitHub Releases...")
archive = pack_artifacts(ARTIFACTS_ARCHIVE, DATA_DIR, ARTIFACTS_DIR)
size_mb = archive.stat().st_size / (1024 * 1024)
print(f"Готово! Артефакты в {ARTIFACTS_DIR}, релизный архив: {archive} ({size_mb:.1f} MB)")
