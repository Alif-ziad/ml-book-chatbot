"""Hybrid retrieval: dense vectors (fastembed + FAISS) and keyword search (BM25), merged.

Why both: embeddings find paraphrases ("how sure is the model" -> calibration), while BM25 is
better at exact tokens that matter in this book ("k-NN", "0.45", "AUC", "Table A.1.1").
The two ranked lists are merged with reciprocal rank fusion. A table, figure or equation named
in the question ("Figure 7.1.1") is always put first.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .chunks import Chunk, build_chunks, labels_in, load_chunks, save_chunks
from .config import settings

# Raise this when extraction or the chunk format changes, so old saved indexes are rebuilt.
PIPELINE_VERSION = 2
log = logging.getLogger("bookbot")

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
STOP = set("""a an and are as at be by can do does for from how i if in into is it its of on or
that the their them then there these this to was what when where which who why will with
you your about between than book chapter section page""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.docs = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.docs)) / max(len(self.docs), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            norm = self.k1 * (1 - self.b + self.b * len(d) / self.avg)
            out[i] = sum(self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf)
        return out


@dataclass
class Hit:
    chunk: Chunk
    score: float        # fused score (higher is better)
    dense: float        # cosine similarity from the embedding model
    forced: bool = False


class Retriever:
    """Loads (or builds) the chunk list and the FAISS index, then answers search queries."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder):
        import faiss

        self.chunks = chunks
        self.embedder = embedder
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors.astype("float32"))
        self.bm25 = BM25([c.search_text for c in chunks])
        self.by_label = {c.label.lower(): c for c in chunks if c.label}

    # ------------------------------------------------------------------ building / loading
    @staticmethod
    def _embedder():
        from fastembed import TextEmbedding

        return TextEmbedding(model_name=settings.embedding_model, cache_dir=str(settings.model_cache))

    @staticmethod
    def expected_meta(pdf_path: Path, desc_path: Path) -> dict:
        """What a saved index must match to be reused: the book, the figure descriptions,
        the embedding model and the pipeline version."""
        return {"book_sha256": _sha256(pdf_path),
                "figure_descriptions_sha256": _sha256(desc_path) if desc_path.exists() else "",
                "embedding_model": settings.embedding_model,
                "pipeline_version": PIPELINE_VERSION}

    @classmethod
    def build(cls, pdf_path: Path | None = None, out_dir: Path | None = None,
              desc_path: Path | None = None, figures_dir: Path | None = None) -> "Retriever":
        from .extract import parse_document

        pdf_path = Path(pdf_path or settings.book_path)
        out_dir = Path(out_dir or settings.processed_dir)
        desc_path = Path(desc_path or settings.figure_descriptions)
        if not pdf_path.exists():
            raise RuntimeError(f"Book not found at {pdf_path}. Put the PDF there or set BOOK_PATH.")
        blocks = parse_document(pdf_path, figures_dir or settings.figures_dir)
        desc = {}
        if desc_path.exists():
            desc = {k: v for k, v in json.loads(desc_path.read_text(encoding="utf-8")).items()
                    if not k.startswith("_")}
        chunks = build_chunks(blocks, desc)
        embedder = cls._embedder()
        vectors = np.array(list(embedder.passage_embed([c.search_text for c in chunks])), dtype="float32")
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_chunks(chunks, out_dir / "chunks.json")
        np.save(out_dir / "vectors.npy", vectors)
        (out_dir / "index_meta.json").write_text(json.dumps({
            **cls.expected_meta(pdf_path, desc_path), "chunks": len(chunks),
            "vector_shape": list(vectors.shape)}, indent=1), encoding="utf-8")
        return cls(chunks, vectors, embedder)

    @staticmethod
    def _cache_agrees(chunks, vectors, meta: dict, embedder) -> bool:
        """Rows = chunks = the recorded count; the shape is the recorded vector_shape (rows and
        columns); the column count is what the embedding model produces; every value is finite."""
        if vectors.ndim != 2 or vectors.shape[1] < 1 or list(vectors.shape) != meta.get("vector_shape"):
            return False
        if not (len(chunks) == vectors.shape[0] == meta.get("chunks")) or any(c.id != i for i, c in enumerate(chunks)):
            return False
        if not np.isfinite(vectors).all():
            return False
        dim = len(next(iter(embedder.query_embed(["dimension check"]))))
        return vectors.shape[1] == dim

    @classmethod
    def load_or_build(cls, pdf_path: Path | None = None, out_dir: Path | None = None,
                      desc_path: Path | None = None, figures_dir: Path | None = None) -> "Retriever":
        """Reuse the saved index if it matches the book, the figure descriptions, the model and the
        pipeline version, and its files agree with each other; otherwise rebuild it."""
        pdf_path = Path(pdf_path or settings.book_path)
        d = Path(out_dir or settings.processed_dir)
        desc_path = Path(desc_path or settings.figure_descriptions)
        meta_p, chunks_p, vec_p = d / "index_meta.json", d / "chunks.json", d / "vectors.npy"
        if meta_p.exists() and chunks_p.exists() and vec_p.exists() and pdf_path.exists():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                expected = cls.expected_meta(pdf_path, desc_path)
                if all(meta.get(k) == v for k, v in expected.items()):
                    chunks, vectors = load_chunks(chunks_p), np.load(vec_p)
                    embedder = cls._embedder()
                    if cls._cache_agrees(chunks, vectors, meta, embedder):
                        return cls(chunks, vectors, embedder)
                    log.warning("saved index files do not agree with each other or with the embedding model; rebuilding")
                else:
                    log.info("book, figure descriptions, model or pipeline changed; rebuilding the index")
            except Exception as e:  # noqa: BLE001 - a corrupt cache is rebuilt, not fatal
                log.warning("saved index could not be read (%s); rebuilding", e)
        return cls.build(pdf_path, d, desc_path, figures_dir)

    # ------------------------------------------------------------------ searching
    def search(self, query: str, k: int | None = None) -> list[Hit]:
        k = k or settings.top_k
        qv = np.array(list(self.embedder.query_embed([query])), dtype="float32")
        qv /= np.linalg.norm(qv, axis=1, keepdims=True)
        dense_scores, dense_ids = self.index.search(qv, min(30, len(self.chunks)))
        dense = {int(i): float(s) for i, s in zip(dense_ids[0], dense_scores[0])}
        bm = self.bm25.scores(query)
        bm_rank = [int(i) for i in np.argsort(-bm)[:30] if bm[i] > 0]

        fused: dict[int, float] = {}
        for rank, i in enumerate(dense_ids[0]):
            fused[int(i)] = fused.get(int(i), 0) + 1 / (60 + rank)
        for rank, i in enumerate(bm_rank):
            fused[i] = fused.get(i, 0) + 1 / (60 + rank)

        all_dense = (self.index.reconstruct_n(0, len(self.chunks)) @ qv[0]) if fused else None
        hits = [Hit(self.chunks[i], s, float(all_dense[i])) for i, s in fused.items()]
        hits.sort(key=lambda h: -h.score)

        forced = []
        for lab in labels_in(query):
            c = self.by_label.get(lab.lower())
            if c is not None:
                forced.append(Hit(c, 1.0, float(all_dense[c.id]), forced=True))
        forced_ids = {h.chunk.id for h in forced}
        return forced + [h for h in hits if h.chunk.id not in forced_ids][: max(k - len(forced), 2)]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
