"""Every fixed choice of the benchmark, in one place. Nothing here was tuned on the results."""

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Data: FinQA (Chen et al., EMNLP 2021), MIT licence, read at a fixed commit.
# Every file is checked against its SHA-256 before it is used.
FINQA_REPO = "https://github.com/czyssrs/FinQA"
FINQA_COMMIT = "0f16e2867befa6840783e58be38c9efb9229d742"
FINQA_FILES = {
    "train": ("dataset/train.json", "49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6"),
    "dev": ("dataset/dev.json", "a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51"),
    "test": ("dataset/test.json", "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc"),
}
FINQA_LICENCE_FILE = ("LICENSE", "92c0e67bd762c15c07ba60de09558338315a8ebf99aac4f51f487179809ac087")
SPLITS = ("train", "dev", "test")

# Where downloads and stored vectors go. Both are git-ignored.
CACHE_DIR = "cache"
RESULTS_DIR = "results"
SMOKE_DIR = "output-smoke"

# The primary question set. The other splits are a replication: no model is
# trained and nothing is tuned, so their questions are as unseen as the test
# questions, but the primary claims rest on the test split alone.
PRIMARY_SPLIT = "test"


# ---------------------------------------------------------------------------
# Embedding model.
@dataclass(frozen=True)
class Embedder:
    key: str
    repo: str
    revision: str  # a commit of the model repository on Hugging Face
    query_prefix: str
    passage_prefix: str
    max_seq_length: int = 512


EMBEDDERS = [
    Embedder(
        "e5-small",
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        query_prefix="query: ",
        passage_prefix="passage: ",
    ),
    Embedder(
        "e5-base",
        "intfloat/multilingual-e5-base",
        "d128750597153bb5987e10b1c3493a34e5a4502a",
        query_prefix="query: ",
        passage_prefix="passage: ",
    ),
]
DEFAULT_EMBEDDER = "e5-small"

# ---------------------------------------------------------------------------
# Chunking. The budget counts tokens of the embedding model's own tokenizer,
# without special tokens and without the "passage: " prefix.
BUDGETS = (256, 128)
OVERLAP_SHARE = 8  # overlap = budget // 8 tokens (32 at 256, 16 at 128) for the fixed and recursive splitters
CONTEXT_SHARE = 4  # the sentence before a table is cut to at most budget // 4 tokens when attached

# The recursive splitter's separators, tried in this order: paragraph, line, sentence, word.
SEPARATORS = ("\n\n", "\n", ". ", " ")

# The chunkers, in the order of the tables. "structure" is the chunker the
# question is about; "structure+context" adds the sentence before the table.
CHUNKERS = ("fixed", "recursive", "structure", "structure+context")

# The comparisons decided before the run: (A, B), always A - B.
COMPARISONS = (
    ("structure", "fixed"),
    ("structure", "recursive"),
    ("structure+context", "structure"),
)
# Added after the first results were seen, and marked so in every table: the context
# sentence helped, so the full structure-aware chunker is also compared with the
# recursive splitter directly.
EXTRA_COMPARISONS = (("structure+context", "recursive"),)
COMPARISON_METRICS = ("recall@5", "intact@5", "ndcg@10")
PRIMARY_METRIC = "recall@5"

# ---------------------------------------------------------------------------
# Retrieval and statistics.
KS = (1, 3, 5, 10)
SEED = 42
ENCODE_BATCH_SIZE = 32
SEARCH_BATCH_SIZE = 256  # queries scored at once, to keep the score matrix small
BOOTSTRAP_SAMPLES = 10_000
PERMUTATIONS = 10_000

# Speed figures are reported only if the CPU was at most this busy (percent,
# over 2 s) just before encoding started.
TIMING_MAX_CPU_BUSY_PERCENT = 25

# The smoke run (CI): a few test questions, their pages and some distractor pages.
SMOKE_QUESTIONS = 8
SMOKE_DISTRACTOR_PAGES = 24


def embedder(key: str) -> Embedder:
    return next(e for e in EMBEDDERS if e.key == key)


def overlap(budget: int) -> int:
    return budget // OVERLAP_SHARE


def config_name(chunker: str, budget: int) -> str:
    return f"{chunker}-{budget}"
