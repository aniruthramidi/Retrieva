"""Dense, sparse and hybrid search over the vector store."""

from typing import Literal

from app import sparse
from app.embeddings import Embedder
from app.rrf import Result, reciprocal_rank_fusion
from app.store import Hit, VectorStore

Mode = Literal["hybrid", "dense", "sparse"]
CANDIDATES = 20  # how many hits each branch contributes to the fusion


def _single_branch(hits: list[Hit], branch: str) -> list[Result]:
    """Wrap one branch's hits as results, keeping its raw score and rank."""
    seen: set[str] = set()
    results: list[Result] = []
    for hit in hits:
        # A store returning the same chunk twice would show it twice in
        # dense/sparse mode (hybrid fusion already de-duplicates).
        if hit.chunk_id in seen:
            continue
        seen.add(hit.chunk_id)
        rank = len(results) + 1
        results.append(
            Result(
                hit=hit,
                score=hit.score,
                **{f"{branch}_rank": rank, f"{branch}_score": hit.score},
            )
        )
    return results


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder

    def search(
        self,
        query: str,
        *,
        mode: Mode = "hybrid",
        limit: int = 5,
        document_id: str | None = None,
    ) -> list[Result]:
        query = query.strip()
        if not query:
            raise ValueError("query cannot be empty.")
        if mode not in ("hybrid", "dense", "sparse"):
            raise ValueError(f"unknown search mode: {mode!r}")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 100
        ):
            raise ValueError("limit must be an integer between 1 and 100.")

        candidates = max(CANDIDATES, limit)
        dense_hits: list[Hit] = []
        sparse_hits: list[Hit] = []

        if mode in ("hybrid", "dense"):
            vector = self.embedder.embed_query(query)
            dense_hits = self.store.search_dense(vector, candidates, document_id)

        if mode in ("hybrid", "sparse"):
            indices, values = sparse.encode(query)
            if indices:  # a query with no usable tokens has no keyword matches
                sparse_hits = self.store.search_sparse(
                    indices, values, candidates, document_id
                )

        if mode == "dense":
            return _single_branch(dense_hits, "dense")[:limit]
        if mode == "sparse":
            return _single_branch(sparse_hits, "sparse")[:limit]
        return reciprocal_rank_fusion(dense_hits, sparse_hits, limit=limit)
