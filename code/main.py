import os
import pandas as pd

from ingest import ingest_novel
from retrieval import retrieve_evidence
from contradiction_check import classify_stance
from decision import make_final_decision
from config import BOOKS_DIR, TEST_CSV, OUTPUT_CSV


def normalize_book_name(name: str) -> str:
    """
    Normalizes book names to match filenames.
    Example: 'The Count of Monte Cristo' -> 'The_Count_of_Monte_Cristo'
    """
    return name.replace(" ", "_")


def main():
    # ---- Safety check ----
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not set in environment.")

    print("[INFO] Starting KDSH Track A pipeline (test set)...")

    # Load test CSV
    test_df = pd.read_csv(TEST_CSV)
    results = []

    # Cache vector stores so each book is embedded once
    vector_cache = {}

    for _, row in test_df.iterrows():
        claim_id = row["id"]
        book_name = row["book_name"]
        backstory_claim = row["content"]

        book_file = f"{normalize_book_name(book_name)}.txt"
        novel_path = os.path.join(BOOKS_DIR, book_file)

        if not os.path.exists(novel_path):
            raise FileNotFoundError(f"Missing book file: {novel_path}")

        print(f"[INFO] Processing id={claim_id} | book='{book_name}'")

        # Ingest (cached per book)
        if book_name not in vector_cache:
            vector_cache[book_name] = ingest_novel(novel_path)
        vector_store = vector_cache[book_name]

        # Single-claim evaluation (dataset rows are atomic)
        contradictions = []
        evidence_chunks = retrieve_evidence(vector_store, backstory_claim)

        for chunk in evidence_chunks:
            stance = classify_stance(backstory_claim, chunk["text"])
            if stance == "CONTRADICT":
                contradictions.append(chunk)

        prediction = make_final_decision(contradictions)

        results.append({
            "story_id": claim_id,
            "prediction": prediction,
            "rationale": (
                "Contradiction with established narrative constraints"
                if prediction == 0
                else "No contradiction found in the narrative"
            )
        })

    # Write results.csv
    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False)
    print(f"[INFO] Done. Wrote {OUTPUT_CSV} with {len(results)} rows.")


if __name__ == "__main__":
    main()
