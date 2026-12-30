# Contributing to Retrieva

Thanks for helping improve Retrieva. This guide covers local setup, the
checks CI runs, and what a good change looks like.

## Setup

You need Python 3.11 or 3.12 and Node 18+ (CI uses Node 20).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # then add your LLM_API_KEY
uvicorn app.main:app --app-dir backend --reload
```

```bash
npm --prefix frontend install
npm --prefix frontend run dev   # open http://localhost:5173
```

The first upload downloads the embedding model (about 90 MB). The test
suites do not need it, an API key, or network access: the backend tests use
a fake embedder and a fake LLM, and Qdrant runs in memory.

If you only work on the backend tests, you can skip installing
`sentence-transformers` (it pulls in PyTorch and is loaded lazily at
runtime). That is what CI does; see `.github/workflows/ci.yml` for the exact
light dependency set.

## Checks

Run these before opening a pull request; CI runs the same commands on every
push to `main` and every pull request.

```bash
ruff check backend              # backend lint
pytest                          # backend tests
npm --prefix frontend test      # frontend tests
npm --prefix frontend run build # frontend type-check + production build
```

## Making a change

- Keep each commit to one coherent change, with a conventional-commit style
  subject (`fix(search): ...`, `feat(answer): ...`, `docs: ...`, `ci: ...`)
  and a body explaining why, not just what.
- Bug fixes need a regression test that fails without the fix. New behavior
  needs tests for the edge cases, not only the happy path.
- Match the existing style: small modules under `backend/app/`, typed
  function signatures, docstrings that explain intent, and errors raised as
  the typed exceptions in `backend/app/errors.py` rather than bare
  exceptions leaking to the API.
- Validate input at the boundary (API schemas, settings, public functions)
  and fail with a clear message. Several past bugs came from values that
  were accepted silently and only failed later, somewhere confusing.
- Do not commit secrets. `.env` is git-ignored; new settings go in
  `.env.example` with a placeholder and a comment, and in the configuration
  table in `README.md`.
- Update `CHANGELOG.md` under **Unreleased** for anything user-visible.

## Pull requests

Describe what changed, why, and how you tested it. If the change affects
retrieval ranking, chunking, or citation handling, say how you verified the
behavior (the relevant test names are enough). Screenshots help for UI
changes.
