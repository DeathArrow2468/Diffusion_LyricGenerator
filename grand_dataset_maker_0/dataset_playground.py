"""Inspect/count without loading the whole CSV; optionally save a fixed sample.

python dataset_playground.py --preview 5
python dataset_playground.py --prepare-sample
The second command scans the full source exactly once and also saves statistics.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import random
import time

import config as C
from main import atomic_json, eligible, header, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=int, default=0)
    parser.add_argument("--prepare-sample", action="store_true")
    args = parser.parse_args()
    names = header(C.SOURCE_CSV)
    print("Columns:", names)
    if args.preview:
        for number, row in rows(C.SOURCE_CSV):
            # Truncation is for console preview only, never for saved data.
            print(number, json.dumps({k: v[:300] for k, v in row.items()}, ensure_ascii=False))
            if number >= args.preview:
                break
    if not args.prepare_sample:
        return
    destination = Path(C.BENCHMARK_CSV)
    if destination.exists():
        raise FileExistsError("Fixed benchmark already exists; choose a new BENCHMARK_CSV to resample")
    if C.SAMPLE_SIZE <= 0:
        raise ValueError("SAMPLE_SIZE must be positive")
    rng = random.Random(C.SAMPLE_SEED)
    sample, languages = [], Counter()
    count = english = usable = empty = total_chars = 0
    shortest, longest = None, 0
    started = time.perf_counter()
    for count, row in rows(C.SOURCE_CSV):
        language = row[C.LANGUAGE_COLUMN].strip().lower()
        languages[language] += 1
        english += language == C.LANGUAGE_VALUE.lower()
        empty += not bool(row[C.LYRICS_COLUMN].strip())
        if eligible(row):
            usable += 1
            length = len(row[C.LYRICS_COLUMN])
            total_chars += length
            shortest = length if shortest is None else min(shortest, length)
            longest = max(longest, length)
            if len(sample) < C.SAMPLE_SIZE:
                sample.append((count, row))
            else:
                index = rng.randrange(usable)
                if index < C.SAMPLE_SIZE:
                    sample[index] = (count, row)
        if count % 100_000 == 0:
            print(f"Scanned {count:,}; eligible {usable:,}", flush=True)
    if not sample:
        raise ValueError("No eligible rows; check language/lyrics configuration")
    rng.shuffle(sample)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(row for _, row in sample)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, destination)
    source = Path(C.SOURCE_CSV).resolve()
    stats = {"source": str(source), "size": source.stat().st_size,
             "mtime_ns": source.stat().st_mtime_ns,
             "language_column": C.LANGUAGE_COLUMN, "language_value": C.LANGUAGE_VALUE,
             "lyrics_column": C.LYRICS_COLUMN, "total_rows": count,
             "language_matched_rows": english, "eligible_rows": usable,
             "empty_lyrics_all_languages": empty, "language_counts": dict(languages),
             "min_eligible_lyric_chars": shortest, "max_eligible_lyric_chars": longest,
             "mean_eligible_lyric_chars": total_chars / usable,
             "sample_size": len(sample), "sample_seed": C.SAMPLE_SEED,
             "sample_source_rows": [n for n, _ in sample],
             "sample_lyric_chars": [len(r[C.LYRICS_COLUMN]) for _, r in sample],
             "scan_seconds": time.perf_counter() - started}
    atomic_json(source.with_suffix(".stats.json"), stats)
    print(json.dumps(stats, indent=2))
    print(f"Fixed sample saved: {destination}")


if __name__ == "__main__":
    main()
