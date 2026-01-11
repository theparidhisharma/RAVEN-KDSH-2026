def extract_features(stances):
    """
    Convert stance labels into numeric, trainable features.

    Input:
        stances: List[str]
            Example: ["SUPPORT", "IRRELEVANT", "CONTRADICT", "SUPPORT"]

    Output:
        dict of feature_name -> value
    """

    total = len(stances)

    n_support = stances.count("SUPPORT")
    n_contradict = stances.count("CONTRADICT")
    n_irrelevant = stances.count("IRRELEVANT")

    features = {
        "n_support": n_support,
        "n_contradict": n_contradict,
        "n_irrelevant": n_irrelevant,
        "support_ratio": n_support / total if total > 0 else 0.0,
        "contradict_ratio": n_contradict / total if total > 0 else 0.0,
        "has_contradiction": 1 if n_contradict > 0 else 0,
    }

    return features
