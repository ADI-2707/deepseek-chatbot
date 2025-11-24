# DeepSeek Local RAG Chatbot

This repository contains a small Retrieval-Augmented Generation (RAG) chatbot that runs locally using a sentence-transformer embedding model, a persistent Chroma vector store, and a local causal LLM (via Hugging Face `transformers`). The project provides a simple Streamlit UI to ask questions over ingested PDF documents.

**Location:** The main source files are in the `app/` folder and the UI is at `ui/streamlit_app.py`.

---

## Quick Overview

- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (via `sentence-transformers`).
- **Vector DB:** Chroma (persistent) stored under `embeddings/chroma_db`.
- **LLM (local):** `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` loaded with `transformers` (`AutoModelForCausalLM` + `AutoTokenizer`).
- **UI:** Streamlit app at `ui/streamlit_app.py`.

The system flow is:
1. Ingest a PDF -> split into chunks -> compute embeddings -> store embeddings + text chunks in Chroma.
2. Query: embed the query -> nearest neighbor search in Chroma -> build a context from top-k chunks.
3. Compose a prompt including retrieved documents and recent chat history -> generate an answer using the local LLM.

---

## Requirements

- Python 3.10+ recommended
- See `requirements.txt` for the package list. Core packages include:
  - `streamlit`, `torch`, `transformers`, `sentence-transformers`, `chromadb`, `pypdf`, `langchain-core`, `langchain-text-splitters`.

Install dependencies with:

```powershell
python -m pip install -r requirements.txt
```

If you have a CUDA-capable GPU and a suitable PyTorch build, the code will use CUDA automatically; otherwise it will run on CPU.

---

## Setup & Usage

1. Prepare the environment (install requirements as above).
2. Ingest documents (create/update the vector DB):

```powershell
python app/ingest.py path\to\your-document.pdf
```

This will:
- Load the PDF using utilities in `app/utils.py`.
- Split the text into chunks.
- Compute embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Create or replace the Chroma collection at `embeddings/chroma_db`.

3. Run the Streamlit UI:

```powershell
streamlit run ui/streamlit_app.py
```

4. In the UI, type a question and press `Send`. The app keeps a short chat history and shows replies inline.

---

## Files of Interest

- `app/ingest.py` — ingestion script. Usage: `python app/ingest.py <pdf_path>`; it creates/overwrites the Chroma collection with embeddings and metadata.
- `app/rag_chat.py` — retrieval and generation logic. Key parameters are defined at the top of the file:
  - `PERSIST_DIR = "embeddings/chroma_db"`
  - `COLLECTION_NAME = "docs"`
  - `EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"`
  - `LLM = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"`
  - `TOP_K = 4`, `SIM_THRESHOLD = 0.55`, `MAX_MEMORY = 5`
  - Model tokenization/forwarding is done with `transformers` on CPU or GPU depending on availability.
- `ui/streamlit_app.py` — minimal Streamlit front-end.
- `app/utils.py` — document loading and splitting utilities used by ingestion.

---

## How the Chatbot Decides When To Answer

- Retrieval: the ingestion step stores chunk texts and embeddings. A query is embedded and the top `TOP_K` nearest chunks are returned.
- Out-of-scope check: if there are no results or the top result distance is greater than `SIM_THRESHOLD`, the system returns `Out of scope.` rather than hallucinating.
- Prompting: retrieved chunks are concatenated with the most recent `MAX_MEMORY` chat turns and passed into the LLM in a prompt that instructs the model to only use the provided DOCUMENTS.

---

## Models & Parameters (from repo)

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (fast, small, good for semantic search).
- LLM: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` (loaded via `AutoModelForCausalLM` + `AutoTokenizer`).
- Retrieval: KNN via Chroma (`TOP_K=4`).
- Similarity threshold: `SIM_THRESHOLD=0.55` (distance threshold to detect out-of-scope queries).
- Memory window: `MAX_MEMORY=5` recent chat turns included in the prompt.

If you want to change models or parameters, edit them in `app/rag_chat.py` and `app/ingest.py` where the constants are defined.

---

## Troubleshooting

- Chroma DB path: ensure `embeddings/chroma_db` exists after running ingestion; `chroma.sqlite3` is stored there.
- GPU usage: verify `torch.cuda.is_available()` and that your PyTorch build supports your GPU.
- Large LLMs on CPU will be slow and memory-intensive; prefer a GPU for the `LLM` in `app/rag_chat.py`.
- If generation fails, check `transformers` and `torch` versions and ensure model weights are available or can be downloaded.
- If you see `Out of scope.` for many queries, consider increasing `TOP_K` or lowering `SIM_THRESHOLD`.

---

## Development Notes

- The code uses `sentence-transformers` for embeddings (embedding `.encode()` is used directly).
- `app/ingest.py` deletes existing data in the collection when re-running and then adds newly computed embeddings.
- The generator prompt forces the model to only use provided DOCUMENTS and to output `Out of scope.` when appropriate.

If you want help switching to OpenAI embeddings or a remote LLM (instead of a local `transformers` model), I can add an adapter layer.

---

## Example Commands

```powershell
# ingest PDF
python app/ingest.py data/my_manual.pdf

# run UI
streamlit run ui/streamlit_app.py
```

---