# Retrieva single-service image: builds the React UI, then serves UI + API
# from one FastAPI process (no CORS needed). Works on Render/Railway/Fly.
FROM node:20-alpine AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface QDRANT_PATH=/app/data/qdrant
COPY pyproject.toml README.md ./
COPY backend/ ./backend/
# CPU-only torch keeps the image far smaller than the default CUDA wheels.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu . \
 && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
COPY --from=frontend /build/dist ./frontend/dist
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port ${PORT:-8000}"]
