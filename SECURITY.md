# Security Policy

## Reporting a vulnerability

Please report security issues privately through GitHub's private
vulnerability reporting for this repository (**Security** tab →
**Report a vulnerability**) instead of opening a public issue. Include what
you found, how to reproduce it, and the impact you believe it has. You will
get an acknowledgement once the report is read; fixes are published as
normal commits with a changelog entry.

For non-sensitive bugs, a regular GitHub issue is fine.

## Scope and assumptions

Retrieva is a local-first, single-user app, and its security posture follows
from that:

- **There is no login or per-user authorization.** Anyone who can reach the
  API can upload, search, ask questions, and delete documents. Run it on
  your own machine (Uvicorn binds `127.0.0.1` by default) or put
  authentication and TLS in front of it before exposing it to a network.
- **Your LLM API key stays server-side.** It is read from `.env` (never
  commit that file), sent only to the configured provider (Gemini or Grok),
  and never exposed to the frontend. Document text in the retrieved context
  is sent to that provider when you ask a question, so do not index
  documents you would not share with the provider.
- **CORS is opt-in.** `CORS_ORIGINS` is empty by default (same-origin
  only). Set it to your frontend's exact origin for split hosting; avoid
  `*` on any deployment reachable by other people, since there is no
  authentication behind it.
- **Uploads are treated as untrusted.** Only `.txt`, `.md`, `.pdf` and
  `.docx` are accepted, with a size cap (`MAX_UPLOAD_MB`); filenames are
  reduced to a sanitized base name; files are parsed from a temporary
  folder that is deleted afterwards; request bodies reject unknown fields.
- **Document content is evidence, not instructions.** The answer prompt
  tells the model to ignore instructions inside retrieved passages, and
  citations are verified against the sources actually provided. Treat
  answers as grounded summaries of your documents, not as proof.
