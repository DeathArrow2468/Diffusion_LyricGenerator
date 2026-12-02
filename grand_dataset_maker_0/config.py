"""Edit this file, then run dataset_playground.py or main.py. Python 3.10+."""
from pathlib import Path

BASE = Path(__file__).resolve().parent
SOURCE_CSV = BASE / "song_lyrics.csv"
BENCHMARK_CSV = BASE / "benchmark_100.csv"
MODE = "benchmark"                 # "benchmark" or "full"
ROW_LIMIT = 100                     # Eligible rows selected, not raw rows. None = all.
SAMPLE_SIZE = 100
SAMPLE_SEED = 42

LANGUAGE_COLUMN = "language"
LANGUAGE_VALUE = "en"
LYRICS_COLUMN = "lyrics"
# All original columns are preserved in results. Only these metadata columns
# are sent to the LLM when present. Missing optional columns are reported.
PROMPT_METADATA_COLUMNS = ("tag", "features")#"description", "theme", "mood")

MODEL = "qwen3:14b"                         # REQUIRED: exact installed Ollama model tag.
OLLAMA_URL = "http://localhost:11435"
CONCURRENCY = 4                     # Client requests; server parallelism is separate.
OPTIONS = {"temperature": 0.2, "seed": 42, "num_ctx": 8192, "num_predict": 512}
THINK = False                       # Omit by default; set only if model supports it.
KEEP_ALIVE = "30m"
REQUEST_TIMEOUT_SECONDS = 600
MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 2
WARMUP = True                      # Dummy request timed separately; not a sample song.

WRITE_BATCH_ROWS = 25              # Atomic CSV shards; bounded buffered rows.
WRITE_BATCH_BYTES = 2_000_000       # Also flush at approximately this many UTF-8 bytes.
FLUSH_INTERVAL_SECONDS = 5
MAX_CSV_FIELD_CHARS = 2_000_000     # Fail loudly if a source field exceeds this.
MAX_INPUT_CHARS = 24_000            # Reject oversized model inputs, never silently slice.
MAX_RESPONSE_BYTES = 2_000_000
RUN_NAME = "qwen3_14b_trail_03_02"               # Change for a fresh repeat with the same model.
OUTPUT_ROOT = BASE / "outputs"
TOTAL_ELIGIBLE_ROWS = None          # Optional exact full-dataset count for an estimate.
