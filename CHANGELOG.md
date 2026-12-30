# Changelog

All notable changes to Retrieva are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Re-uploading a document no longer destroys the previously indexed copy
  when embedding fails: chunks are embedded before the stored copy is
  replaced.
- Answers citing sources with loosely written markers (`[source 1]`,
  `[ Source  1 ]`, `[Source 01]`) are accepted and normalized to
  `[Source N]` instead of failing citation validation.
- `Retriever.search` and reciprocal rank fusion reject non-integer `limit`
  (and RRF `k`) values with a clear `ValueError`; floats previously crashed
  result slicing and booleans were silently treated as 1.
- `CORS_ORIGINS` entries are validated and normalized at startup. A
  schemeless entry such as `retrieva.vercel.app`, or one with a path, now
  fails fast with a clear error instead of silently never matching a
  browser `Origin` header.
- UTF-8 byte-order marks are stripped during text normalization, so the
  same `.txt`/`.md` file with and without a BOM gets the same document ID
  instead of being indexed twice.
- `chunk_section` rejects boolean/float chunk sizes and a negative
  `starting_chunk_index`.

### Added

- GitHub Actions CI: backend lint (ruff) and tests (pytest on Python 3.11
  and 3.12) plus frontend tests (Vitest) and production build, on pushes to
  `main` and on pull requests.
- `CONTRIBUTING.md`, `SECURITY.md`, and this changelog.

## [0.1.0]

Initial release.

### Added

- Upload `.txt`, `.md`, `.pdf` (text-based) and `.docx` (including tables)
  documents; re-uploading the same content is idempotent and replaces the
  old copy.
- Hybrid retrieval: dense MiniLM embeddings plus Unicode-aware sparse
  keyword vectors in Qdrant, fused with weighted Reciprocal Rank Fusion,
  with per-branch rank/score diagnostics and a compare-methods view.
- Grounded answers from Gemini or Grok that cite retrieved passages as
  `[Source N]`, with citation verification and honest
  insufficient-context handling.
- Split-hosting support (`CORS_ORIGINS`, `VITE_API_URL`), a Dockerfile, a
  Render blueprint, and Vercel configuration for the frontend.
