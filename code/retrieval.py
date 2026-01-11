from config import TOP_K


def retrieve_evidence(vector_index, claim_text):
    """
    Retrieves evidence chunks for a claim.

    - If vector_index is a list (Windows fallback):
      returns first TOP_K chunks.
    - If vector_index is a Pathway KNNIndex:
      performs semantic retrieval.
    """

    # -----------------------------
    # Windows fallback mode
    # -----------------------------
    if isinstance(vector_index, list):
        return vector_index[:TOP_K]

    # -----------------------------
    # Real Pathway retrieval
    # -----------------------------
    results = vector_index.query(
        claim_text,
        k=TOP_K
    )

    evidence = []
    for row in results:
        evidence.append({
            "text": row["text"],
            "chunk_id": row["chunk_id"]
        })

    return evidence
