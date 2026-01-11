# =============================
# DATA PATHS
# =============================

BOOKS_DIR = "data/books"
TEST_CSV = "data/test.csv"
OUTPUT_CSV = "results.csv"


# =============================
# CHUNKING (LONG CONTEXT)
# =============================

# Number of characters per chunk (safe for long novels)
CHUNK_SIZE = 2500

# Overlap to preserve narrative continuity
CHUNK_OVERLAP = 300


# =============================
# RETRIEVAL
# =============================

# Number of chunks retrieved per claim
TOP_K = 7


# =============================
# DECISION LOGIC
# =============================

# Any contradiction invalidates the backstory
STRONG_CONTRADICTION_THRESHOLD = 1

# Reserved for future use
WEAK_CONTRADICTION_THRESHOLD = 2
