"""
embed.py — WestKelownaBot

Reads data/chunks.json (produced by parse.py) and embeds every chunk into
a local ChromaDB collection via Cohere's embed-english-v3.0.

Known fixes baked in from day one (found the hard way on KelownaBot/
KamloopsBot, no reason to rediscover them here):
  - CHROMA_SETTINGS(anonymized_telemetry=False) shared and reused for
    every PersistentClient() call in this codebase (query.py, app.py will
    need to match) -- prevents a real "instance of Chroma already exists
    with different settings" crash when two parts of the app touch the
    same on-disk collection with different client settings.
  - Deterministic per-chunk IDs (source_file + running index), not
    content-hash IDs -- makes --reset idempotent and avoids accidental
    duplicate embedding on reruns.

Usage:
  python3 embed.py --reset     # wipe and rebuild the whole collection
  python3 embed.py             # incremental: only embeds chunks whose
                                # ID isn't already in the collection
"""

import os
import sys
import json
import argparse
import cohere
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

load_dotenv()

CHUNKS_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "chunks.json")
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma")
COLLECTION_NAME = "westkelowna_bylaws"

COHERE_API_KEY = os.environ.get("COHERE_API_KEY")
if not COHERE_API_KEY:
    print("ERROR: COHERE_API_KEY not set (check your .env file)")
    sys.exit(1)

# Shared across every file in this codebase that touches ChromaDB --
# see module docstring for why this matters.
CHROMA_SETTINGS = Settings(anonymized_telemetry=False)

BATCH_SIZE = 90  # Cohere's embed endpoint accepts up to 96 texts per call


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR, settings=CHROMA_SETTINGS)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def load_chunks() -> list[dict]:
    with open(CHUNKS_FILE, encoding="utf-8") as f:
        return json.load(f)


def make_chunk_id(source_file: str, index: int) -> str:
    # Deterministic, not content-hash-based -- stable across reruns as
    # long as parse.py's chunk order for a given file doesn't change,
    # and simple to reason about when debugging a specific document.
    base = source_file.rsplit(".", 1)[0]
    return f"{base}__{index}"


def embed_batch(co: cohere.Client, texts: list[str]) -> list[list[float]]:
    response = co.embed(
        texts=texts,
        model="embed-english-v3.0",
        input_type="search_document",
    )
    return response.embeddings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="Wipe and rebuild the entire collection")
    args = parser.parse_args()

    co = cohere.Client(COHERE_API_KEY)
    client = chromadb.PersistentClient(path=CHROMA_DIR, settings=CHROMA_SETTINGS)

    if args.reset:
        try:
            client.delete_collection(name=COLLECTION_NAME)
            print(f"Deleted existing collection '{COLLECTION_NAME}'")
        except Exception:
            pass  # collection didn't exist yet, nothing to delete

    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from {CHUNKS_FILE}")

    # Assign IDs, tracking a per-file running index so re-parses that
    # add/remove chunks from one file don't silently collide with another.
    file_counters: dict[str, int] = {}
    ids, texts, metadatas = [], [], []
    for chunk in chunks:
        source_file = chunk["source_file"]
        idx = file_counters.get(source_file, 0)
        file_counters[source_file] = idx + 1

        chunk_id = make_chunk_id(source_file, idx)
        ids.append(chunk_id)
        texts.append(chunk["text"])
        metadatas.append({
            "source_file": source_file,
            "doc_title": chunk.get("doc_title", ""),
            "header": chunk.get("header", ""),
            "page": chunk.get("page", 0),
            "source_url": chunk.get("source_url", ""),
        })

    if not args.reset:
        existing_ids = set(collection.get(ids=ids)["ids"]) if ids else set()
        new_indices = [i for i, cid in enumerate(ids) if cid not in existing_ids]
        if not new_indices:
            print("Nothing new to embed -- collection is already up to date.")
            return
        print(f"{len(new_indices)} new chunks to embed (skipping {len(ids) - len(new_indices)} already present)")
        ids = [ids[i] for i in new_indices]
        texts = [texts[i] for i in new_indices]
        metadatas = [metadatas[i] for i in new_indices]

    total = len(texts)
    embedded_count = 0
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        batch_texts = texts[start:end]
        batch_ids = ids[start:end]
        batch_metadatas = metadatas[start:end]

        try:
            embeddings = embed_batch(co, batch_texts)
        except Exception as e:
            print(f"  ERROR embedding batch {start}-{end}: {e}")
            continue

        collection.add(
            ids=batch_ids,
            embeddings=embeddings,
            documents=batch_texts,
            metadatas=batch_metadatas,
        )
        embedded_count += len(batch_texts)
        print(f"  Embedded {embedded_count}/{total}")

    print(f"\nDone. {embedded_count} chunks embedded into '{COLLECTION_NAME}'.")
    print(f"Collection now has {collection.count()} total chunks.")


if __name__ == "__main__":
    main()