# Diffusion Lyrics dataset pipeline — reviewable first version

Four Python files, Python 3.10 or newer, no third-party Python dependencies.
The dataset and Ollama model are not bundled. This code has been tested with
synthetic CSV data and a local simulated HTTP server, not your GPU or real songs.

## Review in this order

1. `config.py`: input locations, language column, exact model tag, row limit,
   concurrency, context/output limits, metadata fields, and write settings.
2. `system_prompt.py`: the proposed descriptive-prompt instructions. Review these
   before spending compute. This is a starter prompt, not an approved annotation rubric.
3. `dataset_playground.py`: CSV inspection, exact language/usable counts, and
   reproducible reservoir sampling. No model calls.
4. `main.py`: request construction, bounded workers, retry rules, CSV writer,
   resume index, and timing summaries.

No file starts processing just by being imported. Only the two files with a
`__main__` block run work when executed directly.

## Decisions implemented

- Keep every original source column in output, including song ID and lyrics.
- Send lyrics and only configured, present metadata columns to the model.
  Defaults include `tag`, `description`, `theme`, and `mood`, but absent fields
  are reported and omitted. The actual dataset schema has not been inspected.
- Generate one descriptive writing prompt. No separate inferred theme, mood,
  opinion, or quality-score fields.
- Filter by the configured language label and require nonempty lyrics. A label
  of `en` is a dataset annotation, not a new guarantee of language purity.
- Save a fixed random sample once; use exactly that CSV across models.
- Keep client concurrency bounded; one writer saves atomic small CSV shards.
- Retain a disk-backed index for completed rows, not a huge Python set.
- Preserve successful shards across restarts; failed rows can be retried on a
  subsequent run. Pending, unsaved work may be recomputed after interruption.

## Configure before running

Set `SOURCE_CSV` to your downloaded grand dataset and `MODEL` to an exact installed
Ollama tag. It intentionally defaults to an empty string so it cannot choose an
unapproved model for you. Parameter count alone (16B, 32B, 64B) is not a model tag;
record the actual model and quantization used.

Default `MODE = "benchmark"` reads `BENCHMARK_CSV`. `ROW_LIMIT = 100` selects
the first 100 eligible records from that fixed shuffled sample. `None` selects
all eligible records in the chosen input. The limit includes previously saved
records on resume; it is not an instruction to add another 100 each time.
Failures do not cause replacement songs to be selected beyond the limit.

`PROMPT_METADATA_COLUMNS` determines what reaches the LLM, independently of
which columns are preserved. Inspect source columns before editing this tuple.

`CONCURRENCY` controls simultaneous client HTTP requests. Ollama must also be
configured to process concurrent requests; client concurrency does not change
server parallelism. Its `OLLAMA_NUM_PARALLEL` server setting and available GPU
memory affect actual parallelism. Use the same server settings when comparing
models, or record differing settings as separate experiments.

Keep context size, output-token cap, thinking mode, prompt, and sample consistent
for comparisons. `THINK = None` leaves the model's default unchanged; different
models may have different defaults. Set it explicitly only after checking the
selected model's supported values. More compute does not by itself establish
annotation quality: inspect the 100-song outputs before the full run.

## Commands, when you are ready

From this directory:

```bash
python dataset_playground.py --preview 5
python dataset_playground.py --prepare-sample
python main.py
```

The preview shows truncated text only on the console. Saved songs are intact.
Sample preparation scans the full CSV once, counts usable rows, and keeps only
`SAMPLE_SIZE` songs in memory. It saves `benchmark_100.csv` and a `.stats.json`
file beside the original source. It refuses to overwrite an existing sample.
The stats record original logical CSV row numbers in the sample's saved order.
Logical row numbers count CSV records, including quoted multiline lyrics correctly.

For another model, change `MODEL` and rerun `main.py`; model outputs use separate
directories. For a fresh repeat of the same model, change `RUN_NAME`. Reusing
the same run name resumes completed work, so it is not a fresh benchmark.

For all songs, set `MODE = "full"`, `ROW_LIMIT = None`, and a new `RUN_NAME`.
You do not need to enter 3.3 million manually. If you prefer an explicit cap,
use the exact `eligible_rows` count produced by the playground.

The default writes favor small review samples. For a full run, increase
`WRITE_BATCH_ROWS` (for example, 1000), `WRITE_BATCH_BYTES`, and optionally
`FLUSH_INTERVAL_SECONDS` to avoid creating excessive tiny files. Longer flush
intervals increase the amount of work that might need repeating after a crash.

## Outputs and timing

Each model/run directory contains:

| File | Purpose |
|---|---|
| `results_0000001.csv`, etc. | Original columns plus generated prompt and per-song timing |
| `summary_<session>.csv` | Single-row run timing summary, convenient for comparison |
| `summary_<session>.json` | Same summary in machine-readable form |
| `failures_<session>.jsonl` | Source row, original song ID, attempts, duration, and error |
| `manifest.json` | Input identity, prompt, model, and generation settings |
| `resume_index.sqlite3` | Derived on-disk success index, rebuilt from CSV shards |

Generated columns start with `pipeline_`. Source columns with that prefix are
rejected to prevent overwriting existing metadata.

- `pipeline_request_seconds`: one song's worker time, including retries and backoff;
  excludes waiting for the writer.
- `pipeline_last_attempt_seconds`: HTTP round-trip duration of the final attempt.
- Ollama duration columns: server-reported total and model-load durations, converted
  from nanoseconds. These are not summed to estimate concurrent wall-clock time.
- `warmup_seconds`: a separate dummy warm-up request. This is not necessarily a
  cold model load: the server might already have the model resident.
- `processing_wall_seconds`: the processing phase through final result-shard
  persistence, including inference, failed attempts, and writes, excluding warm-up.
- `total_wall_seconds`: invocation elapsed time through final result persistence,
  including setup/resume scanning and warm-up. It excludes writing the small
  summary files themselves.
- `saved_songs_per_minute`: newly saved songs / processing wall time × 60.
- `estimated_full_hours`: exact eligible count / observed saved-song throughput,
  when the matching stats file or `TOTAL_ELIGIBLE_ROWS` supplies the count.

That estimate is an extrapolation, not a guarantee. A 100-song sample may miss
long tails, changing server load, or problematic songs. Failures must be resolved;
a run with errors is marked `complete_with_failures`. A resumed run reports only
the new session's work and also lists how many rows were already saved.

CSV shards contain completion order, not original order. Use the original ID or
`pipeline_source_row` for alignment. In benchmark mode that row is the row in the
fixed sample; in full mode it is the row in the original source CSV.

## Resume, memory, and limitations to review

The main thread is the only writer. At most `CONCURRENCY` model tasks are pending,
and a batch flushes on row count, approximate bytes, or elapsed time. A single
large row can exceed the approximate byte threshold before it is flushed. Each
CSV field is bounded by `MAX_CSV_FIELD_CHARS`; malformed or oversized source CSV
records fail loudly. Result publication uses a temporary file, fsync, and rename.
Already published shards are treated as immutable.

On restart the index is rebuilt by streaming saved shards, then the source is
rescanned to skip successes. This bounds memory but takes time for large runs.
Input identity uses path, size, and modification time rather than hashing the
entire huge dataset. Keep source data, model weights behind a tag, and result
shards immutable within a run. Changed prompt/model settings require a new run.

One process may use a run directory at a time. After a forced termination, remove
`RUNNING.lock` only after confirming the previous process has stopped. A normal
Ctrl+C may wait for in-flight HTTP requests to finish or time out; it does not
promise cancellation of inference already accepted by Ollama.

`MAX_INPUT_CHARS` is a coarse guard, not a tokenizer-based context guarantee.
The code never slices lyrics to fit, but the backend may truncate inputs that
exceed its token context. Check long songs against the actual model tokenizer
and adjust context or handling before production. Responses ending at the output
token limit are recorded as failures, not accepted as completed annotations.
Validation checks completion and nonempty text, not semantic prompt quality.

The pipeline does not download Kaggle data, install models, configure Slurm,
start Ollama, or change GPU/server settings. Those depend on your environment.

## Verification performed

Synthetic-data/local-HTTP checks covered sampling and counts, language filtering,
post-filter row limits, concurrent requests, retry after HTTP 503, preserving
multiline lyrics and arbitrary metadata, timing summaries, restart without
duplicate requests, rebuilding a lost index, zero-row behavior, and rejecting
resumption after a prompt change. No actual model quality, GPU throughput, or
full-dataset memory benchmark has been measured here.

API references used:
- https://docs.ollama.com/api/chat
- https://docs.ollama.com/faq
