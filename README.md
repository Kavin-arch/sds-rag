# SDS Intelligence

A local-first workspace for searching Safety Data Sheets (SDS). Upload PDFs, search indexed documents, and ask questions grounded in page-aware passages from your library.

By default, embeddings and answer generation use [Ollama](https://ollama.com/) on your computer. Gemini embeddings and hosted OpenRouter answer models are optional.

> **Safety notice:** This project is an information retrieval aid, not a replacement for the original SDS, site procedures, or qualified safety advice. Verify safety-critical details in the source document before acting.

## Features

- Upload and index selectable-text SDS PDFs; inspect detected sections and page ranges.
- Search with dense, sparse (BM25), or hybrid retrieval.
- Review cited passages and open an uploaded PDF at the cited page.
- Compare selected SDS documents and reindex or remove library entries.
- Run locally with Ollama or configure optional hosted providers.

## Quick start

### Requirements

- Python 3.11 or newer
- Node.js 20 or newer
- [Ollama](https://ollama.com/download) for the default local embedding and answer models

Copy `.env.example` to `.env` and pull the configured models:

```powershell
Copy-Item .env.example .env
ollama pull embeddinggemma
ollama pull qwen2.5-coder:7b
```

Install and start the backend from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -m uvicorn main:app --app-dir backend --reload
```

In another terminal, start the frontend:

```powershell
cd frontend
npm ci
npm run dev
```

Open the local URL printed by Vite. The development server proxies API requests to `http://127.0.0.1:8000`. Create an account on first use. Add PDFs in the app, or index local files with:

```powershell
python backend\embed_and_store.py sds\
```

The API docs are at `http://127.0.0.1:8000/docs`.

### Docker

With Docker Compose and Ollama running on the host:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

Open `http://localhost:8080`. Compose binds the app to localhost and persists PDFs and databases under `sds/` and `chroma_db/`.

## Configuration

Settings are read from the root `.env` file. See [`.env.example`](.env.example) for all options.

| Setting | Purpose |
| --- | --- |
| `EMBEDDING_PROVIDER` | `ollama` (default) or `gemini` for indexing and semantic retrieval |
| `OLLAMA_BASE_URL` | Ollama API address; Compose defaults to `host.docker.internal` |
| `OLLAMA_EMBED_MODEL` | Local embedding model (default `embeddinggemma`) |
| `OLLAMA_MODEL` | Local answer and optional query expansion model |
| `ENABLE_QUERY_EXPANSION` | Enable local query reformulations; adds an Ollama call per question |
| `GEMINI_API_KEY` | Required for Gemini embedding or answer options |
| `OPENROUTER_API_KEY` | Enables hosted Qwen3 and DeepSeek answer options |
| `AUTH_COOKIE_SECURE` | Set `true` when serving over HTTPS |

Changing embedding provider or model requires reindexing PDFs into the matching collection. Hosted inference can incur charges and sends the question plus retrieved SDS passages to the selected provider.

## Data and privacy

Uploaded PDFs and Chroma data are stored locally under `sds/` and `chroma_db/`. Account and session records are in `chroma_db/auth.sqlite3`; passwords are hashed and the session cookie is HttpOnly. Accounts share the local SDS library. Do not expose the service to untrusted networks without reviewing its authentication and deployment model. Keep `.env` private and back up local data directories if needed.

Scanned PDFs need OCR before indexing. The parser requires selectable text and recognizable GHS section headings.

## Development

Run backend tests:

```powershell
python -m pip install -r backend\requirements-dev.txt
python -m pytest backend\tests
```

Build-check the frontend:

```powershell
cd frontend
npm ci
npm run build
```

### Retrieval evaluation

Use `backend/evaluation/questions.json` as a template. Replace the placeholder filename with an indexed local PDF and edit the questions and expected GHS sections:

```powershell
python backend\evaluate_retrieval.py backend\evaluation\questions.json --mode hybrid --k 8
```

The report includes section hit rate, mean reciprocal rank (MRR), and per-question results. It evaluates retrieval only and does not call an answer-generation model.

## Contributing

Bug reports and focused pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). Never commit `.env`, API keys, private SDS files, or local databases.

## License

No license has been added yet. Until the repository owner chooses and publishes a license, reuse and redistribution are not granted by this repository.
