from config import (
    STRONG_CONTRADICTION_THRESHOLD,
    WEAK_CONTRADICTION_THRESHOLD
)


def make_final_decision(contradictions):
    """
    Determines final consistency label based on detected contradictions.

    Args:
        contradictions: list of dicts containing contradiction evidence

    Returns:
        1 -> Backstory is consistent
        0 -> Backstory is inconsistent
    """

    num_contradictions = len(contradictions)

    # Strong contradiction rule:
    # Any clear contradiction invalidates the backstory
    if num_contradictions >= STRONG_CONTRADICTION_THRESHOLD:
        return 0

    # Weak contradiction accumulation rule (future extensibility)
    if num_contradictions >= WEAK_CONTRADICTION_THRESHOLD:
        return 0

    # Otherwise, no constraints violated
    return 1
