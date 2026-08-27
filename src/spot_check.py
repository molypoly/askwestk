"""
spot_check.py — WestKelownaBot

Prints real chunk content so counts can be sanity-checked against actual
text, not just numbers. Run after parse.py.

Run: python3 spot_check.py
"""

import json
import os
import random

CHUNKS_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "chunks.json")

# The two outliers flagged from the last parse.py run -- confirm whether
# their high chunk counts are real content density or an over-splitting bug.
OUTLIER_FILES = [
    "0249-works-and-services.pdf",
    "phase-1-upper-glenrosa-area-plan_appendices.pdf",
]


def show_chunks(chunks: list[dict], filename: str, n: int = 12):
    file_chunks = [c for c in chunks if c["source_file"] == filename]
    print(f"\n{'=' * 70}")
    print(f"{filename} — {len(file_chunks)} total chunks, showing {min(n, len(file_chunks))}")
    print("=" * 70)
    sample_indices = sorted(random.sample(range(len(file_chunks)), min(n, len(file_chunks))))
    for i in sample_indices:
        c = file_chunks[i]
        preview = c["text"][:150].replace("\n", " | ")
        print(f"[{i}] header={c['header']!r}")
        print(f"     text={preview!r}")


def main():
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Loaded {len(chunks)} total chunks")

    for filename in OUTLIER_FILES:
        show_chunks(chunks, filename, n=15)

    # Also grab a general random sample across the whole corpus, same
    # spot-check pattern used on KelownaBot/KamloopsBot before trusting a
    # fresh parse run.
    print(f"\n{'=' * 70}")
    print("Random sample across full corpus")
    print("=" * 70)
    sample = random.sample(chunks, min(15, len(chunks)))
    for c in sample:
        preview = c["text"][:150].replace("\n", " | ")
        print(f"[{c['source_file']}] header={c['header']!r}")
        print(f"     text={preview!r}")


if __name__ == "__main__":
    main()