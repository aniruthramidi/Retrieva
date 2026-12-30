# Retrieva

[![CI](https://github.com/aniruthramidi/Retrieva/actions/workflows/ci.yml/badge.svg)](https://github.com/aniruthramidi/Retrieva/actions/workflows/ci.yml)

A local-first RAG (retrieval-augmented generation) app. Upload documents,
search them by meaning and by keywords, and get answers that cite the exact
passages they came from — or an honest "not in your documents" when the
evidence isn't there.

- **Dense retrieval** finds passages by meaning (MiniLM sentence embeddings).
- **Sparse retrieval** finds passages by keywords (hashed term-frequency
  vectors, Unicode-aware, so non-English documents are searchable too).
- **Hybrid retrieval** fuses both rankings with weighted Reciprocal Rank Fusion.
- **Grounded answers** come from an LLM (Gemini or Grok) that may only use the retrieved passages. Every claim is cited as `[Source N]`, and the app says so when the documents don't contain the answer.

Supported files: `.txt`, `.md`, `.pdf` (text-based), `.docx` (including
tables).

## Features

- Upload by click or drag-and-drop; re-uploading the same content is
  idempotent (the document ID is a hash of its text) and replaces the old
  copy instead of duplicating chunks.
- Search all documents or scope to a single document.
- Three retrieval modes — hybrid, dense, sparse — with a side-by-side
  **Compare methods** view showing each passage's rank in all three.
- Answers with clickable citation chips that jump to the cited passage;
  retrieved-but-uncited passages are available under a disclosure.
- Retrieval diagnostics per passage: each branch's rank, raw score, RRF
  contribution and share.
- Insufficient-context handling: if nothing relevant is retrieved the LLM is
  not called at all; if the model reports insufficient context, no citations
  are returned.
- No account or login; embeddings run on your machine, so the only data that
  leaves it is the question plus the retrieved passages sent to the LLM —
  and only when you ask a question.

## Architecture

```
                         ┌────────────────────────────┐
  Browser (React + TS) ──│  FastAPI backend           │
        ▲   /api/*       │                            │
        │                │  loaders   txt/md/pdf/docx │
        └────────────────│  chunking  200 words,      │
     served by backend   │            40-word overlap │
     after `npm build`,  │  embeddings MiniLM (384-d) │
     or Vite dev server  │  sparse    hashed TF       │
                         │  store     Qdrant          │
                         │  search    dense+sparse    │
                         │  rrf       weighted fusion │
                         │  answer    LLM + citations │
                         └─────────────┬──────────────┘
                                       │ question + top passages
                                       ▼
                              Gemini or Grok API
```

### Ingestion

```
upload → validate name/type/size → extract text into sections
       (PDF pages, DOCX headings, table rows in document order)
       → normalize whitespace → chunk (200 words, 40 overlap)
       → dense vector + sparse vector per chunk → Qdrant
```

Each chunk is stored with its document ID, file name, chunk index, page
number and heading, so results can point back to where they came from.

## Tech stack

| Layer | Technology |
| --- | --- |
| Backend | Python 3.11–3.12, FastAPI, Uvicorn, Pydantic / pydantic-settings |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (384 dimensions, local) |
| Vector store | Qdrant (embedded local folder by default, or a Qdrant server) |
| Document parsing | pypdf, python-docx |
| LLM | Gemini or Grok via their OpenAI-compatible APIs (`openai` client) |
| Frontend | React 18, TypeScript, Vite, Tailwind CSS |
| Tests | pytest (backend), Vitest + Testing Library (frontend), Ruff (lint) |


## Setup

You need Python 3.11 or 3.12 and Node 18+.

```bash
pip install -e ".[dev]"
cp .env.example .env            # then add your LLM_API_KEY
uvicorn app.main:app --app-dir backend --reload
```

```bash
npm --prefix frontend install
npm --prefix frontend run dev   # open http://localhost:5173
```

The Vite dev server proxies `/api` to the backend on port 8000. The first
upload downloads the embedding model (about 90 MB) and takes a moment.

Prefer one process? Run `npm --prefix frontend run build` once, and the backend serves the UI at http://localhost:8000.

## Configuration

Everything is in `.env` (see `.env.example`). Invalid values fail fast at
startup with a clear error.

| Variable | Purpose | Default |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` or `grok` (case-insensitive) | `gemini` |
| `LLM_API_KEY` | Your Gemini or Grok key. Needed only for answers; upload and search work without it. | empty |
| `LLM_MODEL` | Optional model override. Only set it if the default model name is rejected. | provider default (`gemini-2.5-flash` / `grok-4`) |
| `QDRANT_PATH` | Local vector-data folder (used when `QDRANT_URL` is empty) | `./data/qdrant` |
| `QDRANT_URL` | Use a Qdrant server instead, e.g. `http://localhost:6333` | empty |
| `MAX_UPLOAD_MB` | Upload size cap in MB, 1–100 | `10` |

Embeddings run locally, so the LLM key is the only credential.

### Getting an API key

- **Gemini (free tier available):** open [Google AI Studio](https://aistudio.google.com/apikey), sign in with a Google account, click **Create API key**, and copy it.
- **Grok:** sign in at the [xAI console](https://console.x.ai), open **API Keys**, create a key, and copy it. xAI may require adding credit before the key works.

Then in `.env`:

```
LLM_PROVIDER=gemini     # or grok
LLM_API_KEY=your-key-here
```

If you see "has no model named …", model names change over time: copy a current name from the provider's docs into `LLM_MODEL`.

Tuning values (chunk size, RRF constant, weights) are plain constants in the code.

## How retrieval and answers work

```
upload -> extract text -> chunk (200 words, 40 overlap)
       -> dense vector + sparse vector per chunk -> Qdrant

question -> dense search (top 20) \
                                   >-- weighted RRF --> top passages -> LLM -> cited answer
         -> sparse search (top 20) /
```

- **RRF:** a chunk's score is the sum of `weight / (60 + rank)` over the two lists, with weight 1.5 for dense and 1.0 for sparse. Ties break on best rank, then chunk ID.
- **Sparse vectors:** text is tokenized by Unicode letter/number/mark
  categories (NFKC-normalized and case-folded, so Hindi/Tamil/Telugu text
  and accented words tokenize correctly), each token is hashed into a
  2^20-feature space and weighted `(k1+1)·tf / (k1+tf)` with `k1 = 1.2`.
  This is BM25-style term-frequency scoring without IDF or length
  normalization, not full BM25.
- **Answers:** the top passages (at most 8, within a 12,000-character
  context budget) are numbered and sent to the model with strict
  instructions: use only the context, cite every factual claim, treat the
  context as evidence rather than instructions. The reply's citation
  markers are checked against the sources actually supplied, with one
  retry if they are missing or invented; a second failure returns an error
  instead of an unverified answer. If nothing relevant is retrieved the
  model is not called. If the model says the context is insufficient, no
  citations are returned.
- **Retrieval details:** the UI can show matching passages in dense, sparse or hybrid mode, with each branch's rank, raw score and RRF contribution.

## API

All endpoints are under `/api`. Interactive OpenAPI docs are at
http://localhost:8000/docs while the backend is running.

| Method & path | Purpose |
| --- | --- |
| `GET /api/health` | Liveness check: `{"status": "ok"}` |
| `GET /api/ready` | Readiness check: pings the vector store; `503` if it is unreachable |
| `GET /api/documents` | List indexed documents (`document_id`, `file_name`, `chunk_count`) |
| `POST /api/documents` | Upload one file (multipart form field `file`); extracts, chunks, embeds and indexes it |
| `DELETE /api/documents/{document_id}` | Delete a document and all its chunks; returns `deleted_chunks` |
| `POST /api/search` | Search passages without calling the LLM |
| `POST /api/answer` | Retrieve passages and generate a cited answer |

`POST /api/search` body:

```json
{
  "query": "remote work policy",
  "mode": "hybrid",
  "limit": 5,
  "document_id": null
}
```

`POST /api/answer` takes the same fields with `question` instead of
`query`. `mode` is `hybrid` (default), `dense` or `sparse`; `limit` is
1–20 (default 5); `document_id` optionally scopes retrieval to one
document; queries/questions are capped at 2,000 characters and must not be
blank. Unknown fields are rejected.

Search results include the passage text plus diagnostics (`score`,
`dense_rank`, `dense_score`, `dense_rrf`, `sparse_rank`, `sparse_score`,
`sparse_rrf`, `page_number`, `heading`). Answer responses include
`answer`, `insufficient_context`, `cited_sources`, numbered `sources`, and
`context_truncated` (whether some retrieved passages did not fit the
context budget).

Error responses are JSON `{"detail": "..."}`:

| Status | When |
| --- | --- |
| `400` | Upload without a usable file name |
| `404` | Deleting a document that does not exist |
| `413` | Upload larger than `MAX_UPLOAD_MB` |
| `415` | Unsupported file type (only `.txt`, `.md`, `.pdf`, `.docx`) |
| `422` | Invalid request fields, empty/corrupt/encrypted/scanned document |
| `502` | LLM provider failed (missing/rejected key, unknown model, invalid citations) |
| `503` | Vector store unreachable (`/api/ready` and store-backed routes) |

Example:

```bash
curl -F "file=@policy.pdf" http://localhost:8000/api/documents
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "How many remote days are allowed?"}'
curl -X POST http://localhost:8000/api/answer \
  -H "Content-Type: application/json" \
  -d '{"question": "How many remote days are allowed?"}'
```

## Project layout

```
backend/app/
  main.py        app setup, service wiring, serves the built UI
  api.py         routes, upload validation, error mapping
  schemas.py     request and response models
  config.py      settings from .env, validated at startup
  loaders.py     txt / md / pdf / docx text extraction (incl. DOCX tables)
  chunking.py    normalization and chunking
  embeddings.py  dense embeddings (MiniLM, loaded lazily)
  sparse.py      sparse keyword vectors (Unicode tokenizer)
  store.py       Qdrant (local folder or server)
  indexing.py    upload -> chunks -> vectors -> store
  search.py      dense, sparse and hybrid search
  rrf.py         Reciprocal Rank Fusion
  answer.py      prompt, Gemini/Grok call, citation checks
  errors.py      shared exception types
backend/tests/   pytest suite (fake embedder and LLM; no key or model needed)
frontend/src/    React UI: documents, questions, answers, sources, compare
datasets/        sample PDFs for trying the app end to end
```

## Security notes

- There is no login. The app is meant for one person on their own machine, and `uvicorn` listens on `127.0.0.1` by default. If you expose it to a network, put authentication in front of it.
- Uploads are limited to four extensions and a size cap; the filename is
  reduced to a sanitized base name (path separators, control and
  bidi-override characters stripped, length capped); files are parsed from
  a temporary folder that is deleted afterwards; request fields are
  validated and unknown fields rejected.
- Your API key lives only in `.env`, which is git-ignored, and is never sent to the browser.

## Testing

```bash
pytest                          # backend
ruff check backend              # backend lint
npm --prefix frontend test      # frontend tests
npm --prefix frontend run build # frontend type-check + production build
```

Backend tests use a fake embedder and a fake LLM, so they need no API key
and do not download the embedding model. They cover ingestion (including
DOCX tables and corrupt/empty/scanned inputs), chunking, sparse encoding, RRF,
the vector store, citation verification, config validation, and the HTTP
API end to end. Frontend tests cover the app flows (upload, ask, compare,
error and insufficient-context states), the API client, and text helpers.

Two sample PDFs are in `datasets/sample-documents/`. Upload both, then try:

- "What is the initial response target for a P1 critical issue?"
- "What does the fusion layer do, and which document describes the support hours?"
- "What is the CEO's salary at Aster Labs?" (not in the documents, so you get the insufficient-context answer)

## Troubleshooting

- **"LLM_API_KEY is not set" (502 on Ask):** upload and search work without
  a key; answers need one in `.env` (see above). Restart the backend after
  editing `.env`.
- **"has no model named …":** set `LLM_MODEL` to a current model name from
  the provider's docs.
- **"PDF contains no extractable text":** the PDF is likely scanned images;
  Retrieva does not do OCR. Use a text-based PDF.
- **"Collection … uses a different embedding size":** the stored vectors
  were created with a different embedding model. Delete the data folder
  (`./data/qdrant` by default) and re-upload your documents.
- **Frontend cannot reach the API in dev:** make sure the backend is
  running on port 8000; the Vite dev server proxies `/api` there.
