import uuid
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_or_create_collection("omnimind")


def add_chunks(chunks):
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(texts, normalize_embeddings=True).tolist()
    collection.add(
        ids=[str(uuid.uuid4()) for _ in chunks],
        documents=texts,
        embeddings=embeddings,
        metadatas=[{"source": c["source"], "location": c["location"],
                    "type": c["type"]} for c in chunks],
    )


def search(query, k=5):
    n = collection.count()
    if n == 0:
        return []
    q_emb = model.encode([query], normalize_embeddings=True).tolist()
    res = collection.query(query_embeddings=q_emb, n_results=min(k, n))
    return [{"text": d, **m} for d, m in zip(res["documents"][0], res["metadatas"][0])]


def get_stats():
    data = collection.get(include=["metadatas"])
    metas = data["metadatas"] or []
    sources = {}
    for m in metas:
        sources.setdefault(m["source"], m.get("type", "pdf"))
    return {"chunks": len(metas), "sources": sources}


def reset_index():
    ids = collection.get()["ids"]
    if ids:
        collection.delete(ids=ids)