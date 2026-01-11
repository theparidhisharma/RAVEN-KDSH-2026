import os

from ingest import ingest_novel
from retrieval import retrieve_evidence
from contradiction_check import classify_stance
from config import BOOKS_DIR


def normalize_book_name(name: str) -> str:
    return name.replace(" ", "_")


def run_pipeline(row, vector_cache=None):
    """
    Runs the reasoning pipeline for ONE example.
    Returns: list of stance labels (SUPPORT / CONTRADICT / IRRELEVANT)
    """

    if vector_cache is None:
        vector_cache = {}

    book_name = row["book_name"]
    claim_text = row["content"]

    book_file = f"{normalize_book_name(book_name)}.txt"
    novel_path = os.path.join(BOOKS_DIR, book_file)

    if not os.path.exists(novel_path):
        raise FileNotFoundError(f"Missing book file: {novel_path}")

    # Cache per book (important for speed)
    if book_name not in vector_cache:
        vector_cache[book_name] = ingest_novel(novel_path)

    vector_index = vector_cache[book_name]

    # Retrieve evidence chunks
    evidence_chunks = retrieve_evidence(vector_index, claim_text)

    stances = []
    for chunk in evidence_chunks:
        stance = classify_stance(claim_text, chunk["text"])
        stances.append(stance)

    return stances
