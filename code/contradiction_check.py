import os
import openai

openai.api_key = os.getenv("OPENAI_API_KEY")

USE_LLM = os.getenv("USE_LLM", "0") == "1"

SYSTEM_PROMPT = """
Classify the relationship between a CLAIM and a PASSAGE as:
- SUPPORT
- CONTRADICT
- IRRELEVANT

Return only the label.
"""


def heuristic_stance(claim: str, passage: str) -> str:
    """
    Deterministic fallback for local runs (no API calls).
    Conservative by design.
    """
    claim_words = set(claim.lower().split())
    passage_words = set(passage.lower().split())

    overlap = claim_words & passage_words

    # Very conservative: never assert contradiction locally
    if len(overlap) >= 4:
        return "SUPPORT"

    return "IRRELEVANT"


def classify_stance(claim: str, passage: str) -> str:
    """
    Uses LLM only if USE_LLM=1 is set in environment.
    Otherwise falls back to deterministic heuristic.
    """

    if not USE_LLM:
        return heuristic_stance(claim, passage)

    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"CLAIM:\n{claim}\n\nPASSAGE:\n{passage}"
            },
        ],
        temperature=0.0,
    )

    label = response.choices[0].message.content.strip().upper()
    if label not in {"SUPPORT", "CONTRADICT", "IRRELEVANT"}:
        return "IRRELEVANT"

    return label
