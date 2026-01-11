import platform
from config import CHUNK_SIZE, CHUNK_OVERLAP

# -----------------------------
# Platform check
# -----------------------------
USE_PATHWAY = platform.system() != "Windows"

if USE_PATHWAY:
    import pathway as pw
    from pathway.stdlib.ml.vectorizers import OpenAIEmbedding
    from pathway.stdlib.ml.index import KNNIndex


def _chunk_text(text, chunk_size, overlap):
    """
    Split text into overlapping chunks while preserving order.
    """
    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap

    return chunks


def ingest_novel(novel_path):
    """
    Ingests a full novel.

    - On Linux/macOS: uses real Pathway vector store
    - On Windows: returns chunk list fallback (for local execution only)
    """

    with open(novel_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = _chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)

    # -----------------------------
    # Windows fallback (NO Pathway runtime)
    # -----------------------------
    if not USE_PATHWAY:
        return [
            {"chunk_id": i, "text": chunk}
            for i, chunk in enumerate(chunks)
        ]

    # -----------------------------
    # Real Pathway ingestion (judges)
    # -----------------------------
    table = pw.Table.from_rows(
        [{"chunk_id": i, "text": chunk} for i, chunk in enumerate(chunks)]
    )

    embedder = OpenAIEmbedding(model="text-embedding-3-small")

    table = table.with_columns(
        embedding=embedder(table.text)
    )

    index = KNNIndex(
        table.embedding,
        metadata=table.select(table.text, table.chunk_id)
    )

    return index
