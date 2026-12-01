"""Stream CSV -> bounded concurrent Ollama requests -> atomic small CSV files.

Standard library only. Run one process per output directory. Completed CSV shards
are authoritative; a disk-backed SQLite index is rebuilt from them on resume.
At most CONCURRENCY requests plus one bounded write batch are retained in memory.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import sqlite3
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import config as C
from system_prompt import SYSTEM_PROMPT

PREFIX = "pipeline_"
EXTRA = [PREFIX + x for x in (
    "source_row", "model", "prompt", "request_seconds", "last_attempt_seconds",
    "attempts", "ollama_total_seconds", "ollama_load_seconds",
    "input_tokens", "output_tokens", "done_reason", "finished_utc")]


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def header(path):
    csv.field_size_limit(C.MAX_CSV_FIELD_CHARS)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        names = next(csv.reader(f), [])
    if not names or len(set(names)) != len(names):
        raise ValueError("CSV must have a nonempty header with unique names")
    for key in (C.LANGUAGE_COLUMN, C.LYRICS_COLUMN):
        if key not in names:
            raise ValueError(f"Missing required column: {key}; available: {names}")
    if any(x.startswith(PREFIX) for x in names):
        raise ValueError(f"Source uses reserved column prefix {PREFIX}")
    return names


def rows(path):
    """Yield logical CSV record number, row. Handles quoted multiline lyrics."""
    csv.field_size_limit(C.MAX_CSV_FIELD_CHARS)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        for number, row in enumerate(csv.DictReader(f), 1):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Malformed CSV record {number}")
            yield number, row


def eligible(row):
    return (row[C.LANGUAGE_COLUMN].strip().lower() == C.LANGUAGE_VALUE.lower()
            and bool(row[C.LYRICS_COLUMN].strip()))


def selected_rows(path):
    usable = ((number, row) for number, row in rows(path) if eligible(row))
    yield from itertools.islice(usable, C.ROW_LIMIT)


def chat(messages, options=None):
    body = {"model": C.MODEL, "messages": messages, "stream": False,
            "keep_alive": C.KEEP_ALIVE, "options": options or C.OPTIONS}
    if C.THINK is not None:
        body["think"] = C.THINK
    req = Request(C.OLLAMA_URL.rstrip("/") + "/api/chat",
                  data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=C.REQUEST_TIMEOUT_SECONDS) as response:
        raw = response.read(C.MAX_RESPONSE_BYTES + 1)
    if len(raw) > C.MAX_RESPONSE_BYTES:
        raise ValueError("Response exceeds MAX_RESPONSE_BYTES")
    result = json.loads(raw)
    if result.get("error"):
        raise ValueError(str(result["error"]))
    return result


def process(number, row):
    started = time.perf_counter()
    attempts = 0
    last_seconds = 0.0
    try:
        data = {"metadata": {k: row[k] for k in C.PROMPT_METADATA_COLUMNS
                             if row.get(k)}, "lyrics": row[C.LYRICS_COLUMN]}
        content = json.dumps(data, ensure_ascii=False)
        if len(content) + len(SYSTEM_PROMPT) > C.MAX_INPUT_CHARS:
            raise ValueError("Input exceeds MAX_INPUT_CHARS; inspect context size")
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": content}]
        for attempt in range(1, C.MAX_ATTEMPTS + 1):
            attempts = attempt
            tick = time.perf_counter()
            try:
                response = chat(messages)
                last_seconds = time.perf_counter() - tick
                break
            except (HTTPError, URLError, TimeoutError, ConnectionError) as exc:
                last_seconds = time.perf_counter() - tick
                retryable = not isinstance(exc, HTTPError) or exc.code in (408, 429) or exc.code >= 500
                if not retryable or attempt == C.MAX_ATTEMPTS:
                    raise
                time.sleep(C.RETRY_BACKOFF_SECONDS * 2 ** (attempt - 1))
        prompt = response.get("message", {}).get("content", "").strip()

        message = response.get("message", {})
        print("RESPONSE DEBUG:", json.dumps({
            "done": response.get("done"),
            "done_reason": response.get("done_reason"),
            "input_tokens": response.get("prompt_eval_count"),
            "output_tokens": response.get("eval_count"),
            "thinking_chars": len(message.get("thinking") or ""),
            "answer_chars": len(message.get("content") or ""),
        }), flush=True)

        if not response.get("done") or not prompt:
            raise ValueError("Incomplete or empty model response")
        if response.get("done_reason") == "length":
            raise ValueError("Output hit token limit; increase num_predict")
        result = dict(row)
        values = [number, C.MODEL, prompt, time.perf_counter() - started,
                  last_seconds, attempts, response.get("total_duration", 0) / 1e9,
                  response.get("load_duration", 0) / 1e9,
                  response.get("prompt_eval_count", ""), response.get("eval_count", ""),
                  response.get("done_reason", ""), utc()]
        result.update(zip(EXTRA, values))
        return True, result
    except Exception as exc:
        return False, {"source_row": number, "song_id": row.get("id", ""),
                       "attempts": attempts, "seconds": time.perf_counter() - started,
                       "error": f"{type(exc).__name__}: {exc}", "utc": utc()}


class Writer:
    def __init__(self, directory, columns):
        self.directory, self.columns = directory, columns + EXTRA
        self.db = sqlite3.connect(directory / "resume_index.sqlite3")
        self.db.execute("PRAGMA cache_size=-4096")
        self.db.execute("CREATE TABLE IF NOT EXISTS done (row_no INTEGER PRIMARY KEY)")
        self.db.execute("DELETE FROM done")
        shards = sorted(directory.glob("results_*.csv"))
        self.part = 0
        # Rebuild after a crash between atomic CSV publication and index commit.
        for shard in shards:
            self.part = max(self.part, int(shard.stem.split("_")[-1]))
            with shard.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != self.columns:
                    raise ValueError(f"Unexpected result schema: {shard}")
                self.db.executemany("INSERT INTO done VALUES (?)",
                                    ((int(r[PREFIX + "source_row"]),) for r in reader))
            self.db.commit()
        self.db.commit()
        self.existing = self.db.execute("SELECT count(*) FROM done").fetchone()[0]
        self.buffer, self.bytes = [], 0
        self.saved = 0
        self.last_flush = time.perf_counter()

    def contains(self, number):
        return self.db.execute("SELECT 1 FROM done WHERE row_no=?", (number,)).fetchone() is not None

    def add(self, row):
        self.buffer.append(row)
        self.bytes += sum(len(str(v).encode("utf-8")) for v in row.values())
        self.flush_if_due()

    def flush_if_due(self):
        if self.buffer and (len(self.buffer) >= C.WRITE_BATCH_ROWS or
                            self.bytes >= C.WRITE_BATCH_BYTES or
                            time.perf_counter() - self.last_flush >= C.FLUSH_INTERVAL_SECONDS):
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        self.part += 1
        dest = self.directory / f"results_{self.part:07d}.csv"
        tmp = dest.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as f:
            out = csv.DictWriter(f, fieldnames=self.columns)
            out.writeheader()
            out.writerows(self.buffer)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        self.db.executemany("INSERT INTO done VALUES (?)",
                            ((r[PREFIX + "source_row"],) for r in self.buffer))
        self.db.commit()
        self.saved += len(self.buffer)
        self.buffer.clear()
        self.bytes = 0
        self.last_flush = time.perf_counter()


def run():
    start = time.perf_counter()
    if not C.MODEL.strip():
        raise ValueError("Set MODEL in config.py to an exact installed Ollama tag")
    if C.MODE not in ("benchmark", "full"):
        raise ValueError("MODE must be benchmark or full")
    if C.ROW_LIMIT is not None and (type(C.ROW_LIMIT) is not int or C.ROW_LIMIT < 0):
        raise ValueError("ROW_LIMIT must be None or a nonnegative integer")
    for name in ("CONCURRENCY", "WRITE_BATCH_ROWS", "WRITE_BATCH_BYTES", "MAX_ATTEMPTS",
                 "REQUEST_TIMEOUT_SECONDS", "FLUSH_INTERVAL_SECONDS", "MAX_INPUT_CHARS"):
        if getattr(C, name) <= 0:
            raise ValueError(f"{name} must be positive")
    source = Path(C.BENCHMARK_CSV if C.MODE == "benchmark" else C.SOURCE_CSV).resolve()
    columns = header(source)
    missing = [k for k in C.PROMPT_METADATA_COLUMNS if k not in columns]
    if missing:
        print(f"Optional metadata not present (will not invent it): {missing}", flush=True)
    safe_model = re.sub(r"[^a-zA-Z0-9_.-]", "_", C.MODEL)
    model_hash = hashlib.sha256(C.MODEL.encode()).hexdigest()[:8]
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", C.RUN_NAME) or C.RUN_NAME in (".", ".."):
        raise ValueError("RUN_NAME must be a simple directory name")
    directory = Path(C.OUTPUT_ROOT) / f"{safe_model}_{model_hash}" / C.RUN_NAME
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / "RUNNING.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise RuntimeError(f"Run lock exists: {lock}. If the prior process is dead, remove this stale lock.")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    writer = None
    try:
        identity = {"source": str(source), "size": source.stat().st_size,
                    "mtime_ns": source.stat().st_mtime_ns, "model": C.MODEL,
                    "mode": C.MODE, "options": C.OPTIONS, "think": C.THINK,
                    "system_prompt": SYSTEM_PROMPT,
                    "metadata_columns": list(C.PROMPT_METADATA_COLUMNS),
                    "language_column": C.LANGUAGE_COLUMN, "language_value": C.LANGUAGE_VALUE,
                    "lyrics_column": C.LYRICS_COLUMN, "columns": columns,
                    "max_input_chars": C.MAX_INPUT_CHARS, "ollama_url": C.OLLAMA_URL}
        manifest = directory / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != identity:
            raise ValueError("Input/model/prompt settings changed. Use a new RUN_NAME.")
        atomic_json(manifest, identity)
        writer = Writer(directory, columns)
        print(f"Existing saved songs: {writer.existing}; output: {directory}", flush=True)
        setup_seconds = time.perf_counter() - start
        warmup_seconds = 0.0
        iterator = ((n, r) for n, r in selected_rows(source) if not writer.contains(n))
        first = next(iterator, None)
        if first is not None and C.WARMUP:
            tick = time.perf_counter()
            chat([{"role": "user", "content": "Reply with OK."}])
            warmup_seconds = time.perf_counter() - tick
            print(f"Warm-up request: {warmup_seconds:.2f}s", flush=True)
        items = itertools.chain([first], iterator) if first is not None else iter(())
        tick = time.perf_counter()
        failed = completed = 0
        status = "complete"
        session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        try:
            with (directory / f"failures_{session}.jsonl").open("w", encoding="utf-8") as errors:
                with ThreadPoolExecutor(max_workers=C.CONCURRENCY) as pool:
                    pending = set()
                    exhausted = False
                    while pending or not exhausted:
                        while not exhausted and len(pending) < C.CONCURRENCY:
                            item = next(items, None)
                            if item is None:
                                exhausted = True
                                break
                            pending.add(pool.submit(process, *item))
                        if not pending:
                            break
                        done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                        for future in done:
                            ok, result = future.result()
                            completed += 1
                            if ok:
                                writer.add(result)
                            else:
                                failed += 1
                                errors.write(json.dumps(result, ensure_ascii=False) + "\n")
                                errors.flush()
                            if completed % 10 == 0:
                                elapsed = time.perf_counter() - tick
                                rate = writer.saved / elapsed if elapsed else 0
                                print(f"Finished={completed} saved={writer.saved} buffered={len(writer.buffer)} "
                                      f"failed={failed} wall={elapsed:.1f}s saved/min={rate * 60:.2f}", flush=True)
                        writer.flush_if_due()
        except BaseException:
            status = "interrupted_or_error"
            raise
        finally:
            writer.flush()
            if status == "complete" and failed:
                status = "complete_with_failures"
            processing_seconds = time.perf_counter() - tick
            rate = writer.saved / processing_seconds if processing_seconds else 0
            # When benchmarking, estimate against the full count created by the playground.
            total = C.TOTAL_ELIGIBLE_ROWS
            stats_path = Path(C.SOURCE_CSV).with_suffix(".stats.json")
            if total is None and stats_path.exists() and Path(C.SOURCE_CSV).exists():
                stats = json.loads(stats_path.read_text())
                stat = Path(C.SOURCE_CSV).stat()
                if (stats.get("source") == str(Path(C.SOURCE_CSV).resolve()) and
                    stats.get("size") == stat.st_size and stats.get("mtime_ns") == stat.st_mtime_ns and
                    stats.get("language_column") == C.LANGUAGE_COLUMN and
                    stats.get("language_value") == C.LANGUAGE_VALUE and
                    stats.get("lyrics_column") == C.LYRICS_COLUMN):
                    total = stats.get("eligible_rows")
            summary = {"session": session, "status": status, "model": C.MODEL,
                       "concurrency": C.CONCURRENCY, "row_limit": C.ROW_LIMIT,
                       "previously_saved": writer.existing, "newly_saved": writer.saved,
                       "failed": failed, "setup_seconds": setup_seconds,
                       "warmup_seconds": warmup_seconds,
                       "processing_wall_seconds": processing_seconds,
                       "total_wall_seconds": time.perf_counter() - start,
                       "saved_songs_per_minute": rate * 60,
                       "estimated_full_hours": total / rate / 3600 if total and rate else None,
                       "estimate_caveat": "Extrapolation; requires representative lengths, same server load and settings. Failures need review.",
                       "options": C.OPTIONS, "think": C.THINK}
            atomic_json(directory / f"summary_{session}.json", summary)
            with (directory / f"summary_{session}.csv").open("w", encoding="utf-8", newline="") as f:
                out = csv.DictWriter(f, fieldnames=summary)
                out.writeheader()
                out.writerow(summary)
            print(json.dumps(summary, indent=2), flush=True)
        return directory
    finally:
        if writer is not None:
            writer.db.close()
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    run()
