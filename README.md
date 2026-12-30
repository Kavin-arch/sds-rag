# SDS Intelligence

A local-first Safety Data Sheet workspace: upload SDS PDFs, browse your indexed library, and ask questions grounded in the document sections stored in Chroma. By default, embeddings and answer generation use Ollama on your computer.

## Project layout

```text
backend/       FastAPI app, SDS parser, and indexing CLI
frontend/      React + TypeScript + Vite application
sds/           Source PDFs and uploaded PDFs
chroma_db/     Existing local Chroma database
.env           Local model and optional provider settings (never commit this file)
```

The existing `sds/` PDFs and `chroma_db/` database remain at the project root. The backend uses paths anchored to the project directory, so it can be started from the root or `backend/`.

## Accounts and local storage

Create an account from the sign-in screen the first time you open the app. Passwords are hashed with Argon2 and login sessions use HttpOnly cookies. Accounts and sessions are stored in `chroma_db/auth.sqlite3`; Docker already mounts this directory persistently. The SDS collection is a shared local workspace for signed-in accounts. Set `AUTH_COOKIE_SECURE=true` when serving over HTTPS; leave it false for local HTTP development.

## Run locally

1. Copy `.env.example` to `.env`. Install Ollama and pull the local answer and embedding models:

   ```powershell
   ollama pull embeddinggemma
   ollama pull qwen2.5-coder:7b
   ```

   Local query expansion is off by default to avoid an extra model call for every question. Set `ENABLE_QUERY_EXPANSION=true` to try it. Ollama keeps a model loaded for up to 5 minutes by default (`OLLAMA_KEEP_ALIVE`), reducing reloads while limiting idle memory use. Gemini remains an optional embedding and answer provider; add `GEMINI_API_KEY` and set `EMBEDDING_PROVIDER=gemini` to use it for indexing and semantic retrieval.

2. Install backend requirements and start FastAPI from the project root:

   ```powershell
   .\venv\Scripts\python.exe -m pip install -r backend\requirements.txt
   .\venv\Scripts\python.exe -m uvicorn main:app --app-dir backend --reload
   ```

   The API is at `http://127.0.0.1:8000`; its interactive docs are at `/docs`.

3. Ollama must stay running while you index and query documents. Set `OLLAMA_BASE_URL` if it listens on a different address. When using Docker, the backend connects to the host Ollama service through `host.docker.internal`.

4. Optional hosted open-weight answer models are available through OpenRouter. Add an OpenRouter API key to `.env` as `OPENROUTER_API_KEY=...`; no model weights are downloaded or run on this computer. The model selector includes [Qwen3 235B A22B Instruct 2507](https://openrouter.ai/qwen/qwen3-235b-a22b-2507) and [DeepSeek R1](https://openrouter.ai/deepseek/deepseek-r1). You can override their model IDs with `OPENROUTER_QWEN_MODEL` and `OPENROUTER_DEEPSEEK_MODEL`, or change `OPENROUTER_BASE_URL` to another compatible endpoint that serves those IDs.

   These are large, general open-weight instruction/reasoning models; they are not fine-tuned on your SDS files. The RAG pipeline supplies retrieved SDS passages as context. A stronger generator can improve answer quality, but does not guarantee correctness. Hosted usage may incur provider charges. Hosted requests send the question and retrieved SDS passages to OpenRouter and its selected inference provider. Gemini and OpenRouter remain optional providers; local Ollama is the default answer provider in the app.

5. In another terminal, install and start the frontend:

   ```powershell
   cd frontend
   npm install
   npm run dev
   ```

   Open the local URL printed by Vite. Its development proxy forwards `/api` requests to FastAPI. For a separately hosted API, set `VITE_API_URL` to its base URL (including any prefix) before building.

## Run with Docker

1. Copy `.env.example` to `.env`. Pull the configured Ollama models on the host. Add `OPENROUTER_API_KEY` only if you want hosted answer-model choices.
2. From the project root, run:

   ```powershell
   docker compose up --build
   ```

3. Open `http://localhost:8080`. Both the web app and API are bound to localhost by default.

Compose mounts `sds/` and `chroma_db/` from the project into the backend container, so uploaded PDFs and the local index persist on your computer. Keep `.env` private; it is excluded from Git.
The backend container connects to an Ollama service on the host through `host.docker.internal`; set `OLLAMA_BASE_URL` in `.env` if needed. Pull both configured Ollama models on the host before indexing or asking questions.
OpenRouter is called directly by the backend container; hosted model keys remain server-side and are never sent to the browser.

The source library supports reindexing and removing documents. For PDFs uploaded through the app, citations can open the original PDF at the cited page. The welcome screen includes a comparison action that requires at least two selected SDS documents.

## Index PDFs from the CLI

From the project root, for example:

```powershell
python backend\embed_and_store.py sds\
```

The frontend library lists documents represented in Chroma; PDFs in `sds/` are not automatically indexed on startup.

## Rebuild the passage index

The current pipeline uses model-specific collections with overlapping passages and page metadata. Embeddings from different providers or models are kept separate. After switching embedding providers or models, reindex the PDFs into the selected collection. Existing Gemini-indexed documents remain in their original collection until reindexed with the local model:

```powershell
python backend\embed_and_store.py sds\
```

The same command can be run in Docker after starting Compose and ensuring Ollama is available:

```powershell
docker compose exec backend python backend/embed_and_store.py /app/sds
```

Reindexing updates passages for PDFs with the same filename and removes stale passages after successful embedding. Scanned PDFs need OCR before upload; the parser reports when no selectable text is available.

## Run backend checks

Install the development requirements and run the focused parser and citation checks:

```powershell
python -m pip install -r backend\requirements-dev.txt
python -m pytest backend\tests
```

## Evaluate retrieval quality

Keep a small, version-controlled set of representative questions with the SDS
filenames and GHS sections that should answer them. The benchmark measures
section hit rate and mean reciprocal rank (MRR) without calling a generation
model. Example dataset:

```json
[
  {"question": "What PPE is required?", "documents": ["solvent.pdf"], "expected_sections": [8]},
  {"question": "What are the first aid measures?", "expected_sections": [4]}
]
```

Run it against the currently configured Chroma collection and embedding
provider:

```powershell
python backend\evaluate_retrieval.py backend\evaluation\questions.json --mode hybrid --k 8
```

The checked-in example dataset is a template: replace its placeholder filename
with a local PDF name first. Keep the source PDFs available locally and indexed
before running the benchmark. The report includes per-question retrieved
sections, hit rate, and MRR.
