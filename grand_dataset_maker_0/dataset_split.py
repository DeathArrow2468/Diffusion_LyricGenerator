"""Run once from the pipeline folder: python split_songs.py song_lyrics.csv"""
import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import config as C
from main import eligible, header, rows


def split(source):
    target = Path("song_halves")
    if target.exists():
        raise SystemExit("song_halves already exists. Reuse the existing split.")
    columns = header(source)
    counts = [0, 0]
    with TemporaryDirectory(dir=".", prefix=".split-") as stage:
        ready = Path(stage) / "song_halves"
        ready.mkdir()
        with ExitStack() as stack:
            writers = []
            for part in (1, 2):
                f = stack.enter_context((ready / f"part{part}.csv").open(
                    "w", newline="", encoding="utf-8"))
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writers.append(writer)
            index = 0
            for _, row in rows(source):
                if eligible(row):
                    writers[index].writerow(row)
                    counts[index] += 1
                    index = 1 - index
        if min(counts) == 0:
            raise SystemExit("Need at least two eligible songs. Check input and language settings.")
        ready.rename(target)
    print(f"Part 1: {counts[0]:,} songs. Part 2: {counts[1]:,} songs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=C.SOURCE_CSV)
    split(parser.parse_args().source)