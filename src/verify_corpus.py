"""
verify_corpus.py — WestKelownaBot

Cross-checks every PDF in docs/ against data/chunks.json to catch the
failure modes spot-checking by hand would miss on a 139-file corpus:
  - A PDF that produced zero chunks (silent total parse failure --
    e.g. a scanned/image-only PDF that PyMuPDF can't extract text from,
    or a corrupted download)
  - A PDF with a suspiciously low chunk count relative to its file size
    (may indicate partial extraction failure)
  - Any chunk with missing or whitespace-only text
  - Any chunk with an empty source_url (means source_urls.json didn't
    have an entry for that file when parse.py ran)
  - Any PDF on disk that never even attempted to open (a real fitz.open()
    error, not just a low chunk count)

This does NOT re-check parsing quality (header detection, section
splitting) -- that's what spot_check.py is for. This only answers "did
every file make it into the corpus at all, with real text and a URL."

Run: python3 verify_corpus.py
"""

import os
import json
import fitz  # PyMuPDF

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")
CHUNKS_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "chunks.json")

# Below this many chunks for a PDF over 1 page, flag it as worth a
# manual look -- not necessarily broken, but suspicious enough to check.
MIN_CHUNKS_PER_PAGE_WARNING = 0.15


def load_chunks() -> list[dict]:
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        return json.load(f)


def get_pdf_page_count(filepath: str) -> int | None:
    try:
        doc = fitz.open(filepath)
        count = doc.page_count
        doc.close()
        return count
    except Exception:
        return None


def main():
    if not os.path.isdir(DOCS_DIR):
        print(f"No docs/ directory found at {DOCS_DIR}")
        return

    pdf_files = sorted(f for f in os.listdir(DOCS_DIR) if f.lower().endswith(".pdf"))
    chunks = load_chunks()

    chunks_by_file: dict[str, list[dict]] = {}
    for chunk in chunks:
        chunks_by_file.setdefault(chunk["source_file"], []).append(chunk)

    problems = {
        "unopenable": [],       # fitz couldn't even open the file
        "zero_chunks": [],      # PDF exists on disk but produced no chunks at all
        "low_density": [],      # suspiciously few chunks relative to page count
        "empty_text": [],       # a chunk with blank/whitespace-only text
        "missing_url": [],      # a chunk with no source_url
        "orphaned_chunks": [],  # chunks referencing a source_file no longer in docs/
    }

    print(f"Checking {len(pdf_files)} PDFs in docs/ against {len(chunks)} chunks in chunks.json...\n")

    for filename in pdf_files:
        filepath = os.path.join(DOCS_DIR, filename)
        page_count = get_pdf_page_count(filepath)

        if page_count is None:
            problems["unopenable"].append(filename)
            continue

        file_chunks = chunks_by_file.get(filename, [])

        if not file_chunks:
            problems["zero_chunks"].append(filename)
            continue

        if page_count > 1:
            density = len(file_chunks) / page_count
            if density < MIN_CHUNKS_PER_PAGE_WARNING:
                problems["low_density"].append((filename, len(file_chunks), page_count))

        for chunk in file_chunks:
            if not chunk.get("text", "").strip():
                problems["empty_text"].append(filename)
                break

        if not file_chunks[0].get("source_url", "").strip():
            problems["missing_url"].append(filename)

    known_files = set(pdf_files)
    for source_file in chunks_by_file:
        if source_file not in known_files:
            problems["orphaned_chunks"].append(source_file)

    # ── Report ────────────────────────────────────────────────────────

    total_problems = sum(len(v) for v in problems.values())

    if problems["unopenable"]:
        print(f"UNOPENABLE ({len(problems['unopenable'])}) -- fitz couldn't open these at all, likely corrupted downloads:")
        for f in problems["unopenable"]:
            print(f"  {f}")
        print()

    if problems["zero_chunks"]:
        print(f"ZERO CHUNKS ({len(problems['zero_chunks'])}) -- parsed with no error, but produced nothing (check for scanned/image-only PDFs):")
        for f in problems["zero_chunks"]:
            print(f"  {f}")
        print()

    if problems["low_density"]:
        print(f"LOW CHUNK DENSITY ({len(problems['low_density'])}) -- worth a manual look, may indicate partial extraction failure:")
        for f, n_chunks, n_pages in problems["low_density"]:
            print(f"  {f}: {n_chunks} chunks over {n_pages} pages")
        print()

    if problems["empty_text"]:
        print(f"EMPTY TEXT CHUNKS ({len(problems['empty_text'])}) -- these files have at least one blank chunk:")
        for f in problems["empty_text"]:
            print(f"  {f}")
        print()

    if problems["missing_url"]:
        print(f"MISSING source_url ({len(problems['missing_url'])}) -- source_urls.json had no entry for these when parse.py last ran:")
        for f in problems["missing_url"]:
            print(f"  {f}")
        print()

    if problems["orphaned_chunks"]:
        print(f"ORPHANED CHUNKS ({len(problems['orphaned_chunks'])}) -- chunks.json references files no longer in docs/ (stale, re-run parse.py):")
        for f in problems["orphaned_chunks"]:
            print(f"  {f}")
        print()

    if total_problems == 0:
        print(f"All clear. {len(pdf_files)} PDFs, {len(chunks)} chunks, every file has real text and a source_url.")
    else:
        print(f"Found {total_problems} issue(s) across the categories above.")


if __name__ == "__main__":
    main()