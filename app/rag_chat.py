import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from chromadb import PersistentClient
from sentence_transformers import SentenceTransformer

PERSIST_DIR = "embeddings/chroma_db"
COLLECTION_NAME = "docs"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

TOP_K = 4
SIM_THRESHOLD = 0.55
MAX_MEMORY = 5


device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(LLM)
model = AutoModelForCausalLM.from_pretrained(
    LLM,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
).to(device)

embedder = SentenceTransformer(EMBED_MODEL)


def embed(q):
    return embedder.encode([q])[0].tolist()


def collection():
    c = PersistentClient(path=PERSIST_DIR)
    return c.get_collection(COLLECTION_NAME)


def retrieve(query):
    col = collection()
    emb = embed(query)

    res = col.query(
        query_embeddings=[emb],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"]
    )

    docs = []
    for d,m,s in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        docs.append({
            "text": d,
            "meta": m,
            "dist": s
        })
    return docs


def is_oos(results):
    return not results or results[0]["dist"] > SIM_THRESHOLD


def answer(query, history):

    docs = retrieve(query)
    if is_oos(docs):
        return "Out of scope."

    context = "\n\n".join(
        f"[chunk {d['meta']['chunk']}] {d['text']}"
        for d in docs
    )

    mem = ""
    for m in history[-MAX_MEMORY:]:
        role = "User" if m["role"]=="user" else "Assistant"
        mem += f"{role}: {m['content']}\n"

    prompt = f"""
You are a helpful assistant.
Use ONLY the information in DOCUMENTS below.
If the information is missing, reply: Out of scope.

DOCUMENTS:
{context}

CHAT:
{mem}

Question: {query}
Answer:
"""

    tokens = tokenizer(prompt, return_tensors="pt").to(device)

    out = model.generate(
        **tokens,
        max_new_tokens=300,
        temperature=0.3,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,
    )

    text = tokenizer.decode(out[0], skip_special_tokens=True)
    return text.split("Answer:")[-1].strip()
