import os
import uuid
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer

from app.utils import load_pdf_as_documents, split_documents

PERSIST_DIR = "embeddings/chroma_db"
COLLECTION_NAME = "docs"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build(pdf_path):

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(pdf_path)

    print("📄 Loading PDF")
    docs = load_pdf_as_documents(pdf_path)
    chunks = split_documents(docs)
    print("✔ Chunks:", len(chunks))

    embedder = SentenceTransformer(EMBED_MODEL)

    texts = [c.page_content for c in chunks]
    embeddings = embedder.encode(texts).tolist()

    os.makedirs(PERSIST_DIR, exist_ok=True)
    client = PersistentClient(path=PERSIST_DIR)

    try:
        col = client.get_collection(COLLECTION_NAME)
        col.delete(where={})
    except:
        col = client.create_collection(
            COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

    col.add(
        ids=[str(uuid.uuid4()) for _ in texts],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {"chunk": i, "source": chunks[i].metadata["source"]}
            for i in range(len(texts))
        ]
    )

    print("🎉 DB Ready")


if __name__ == "__main__":
    import sys
    build(sys.argv[1])
