import os
import pandas as pd

from ingest import ingest_novel
from claim_extraction import extract_claims
from retrieval import retrieve_evidence
from contradiction_check import classify_stance
from decision import make_final_decision
from config import (
    NOVEL_PATH,
    BACKSTORY_PATH,
    STORY_ID,
    OUTPUT_CSV
)


def main():
    print("[INFO] Starting KDSH Track A pipeline...")

    # 1. Load novel
    print("[INFO] Ingesting novel...")
    vector_store = ingest_novel(NOVEL_PATH)

    # 2. Load backstory
    print("[INFO] Loading backstory...")
    with open(BACKSTORY_PATH, "r", encoding="utf-8") as f:
        backstory_text = f.read()

    # 3. Extract atomic claims
    print("[INFO] Extracting claims from backstory...")
    claims = extract_claims(backstory_text)

    # 4. For each claim, retrieve evidence and classify stance
    all_contradictions = []

    for claim in claims:
        print(f"[INFO] Processing claim: {claim}")

        evidence_chunks = retrieve_evidence(vector_store, claim)

        for chunk in evidence_chunks:
            stance = classify_stance(claim, chunk["text"])

            if stance == "CONTRADICT":
                all_contradictions.append({
                    "claim": claim,
                    "evidence": chunk["text"]
                })

    # 5. Global decision (NO LLM HERE)
    prediction = make_final_decision(all_contradictions)

    # 6. Write results.csv
    print("[INFO] Writing results.csv...")
    df = pd.DataFrame([{
        "story_id": STORY_ID,
        "prediction": prediction,
        "rationale": (
            "Contradiction detected between backstory and later narrative events"
            if prediction == 0
            else "No narrative constraints violated by the proposed backstory"
        )
    }])

    df.to_csv(OUTPUT_CSV, index=False)

    print("[INFO] Pipeline complete.")
    print(df)


if __name__ == "__main__":
    main()
