"""
embed_provincial.py — WestKelownaBot

Fetches every known BC act and regulation via parse_provincial.py and
embeds their chunks into the SAME ChromaDB collection used for municipal
bylaws (westkelowna_bylaws), tagged with jurisdiction="provincial" in
their metadata so query.py can distinguish municipal from provincial
sources. Incremental by design -- no --reset flag, since the whole point
is adding this layer on top of an already-embedded municipal corpus
without disturbing it.

Known fix baked in from day one: calls check_provincial_updates() at the
end to establish data/provincial_hashes.json as a baseline. Skipping this
was a real bug found on KamloopsBot -- without an established baseline,
every future `main.py --update` run treated all provincial content as
"changed" and wastefully re-embedded everything, even when nothing had
actually changed upstream.

Run: python3 embed_provincial.py
"""

import os
import sys
import cohere
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))
import parse_provincial as pp

load_dotenv()

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma")
COLLECTION_NAME = "westkelowna_bylaws"

COHERE_API_KEY = os.environ.get("COHERE_API_KEY")
if not COHERE_API_KEY:
    print("ERROR: COHERE_API_KEY not set (check your .env file)")
    sys.exit(1)

CHROMA_SETTINGS = Settings(anonymized_telemetry=False)
BATCH_SIZE = 90  # matches embed.py -- Cohere's embed endpoint limit

co = cohere.Client(COHERE_API_KEY)


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR, settings=CHROMA_SETTINGS)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def embed_batch(texts: list[str]) -> list[list[float]]:
    response = co.embed(
        texts=texts,
        model="embed-english-v3.0",
        input_type="search_document",
    )
    return response.embeddings


def embed_chunks(collection, chunks: list[dict], label: str):
    if not chunks:
        return 0

    ids = [c["id"] for c in chunks]
    existing_ids = set(collection.get(ids=ids)["ids"])
    new_chunks = [c for c in chunks if c["id"] not in existing_ids]

    if not new_chunks:
        print(f"  {label}: already up to date, nothing new")
        return 0

    print(f"  {label}: {len(new_chunks)} new chunks to embed (skipping {len(chunks) - len(new_chunks)} already present)")

    total_embedded = 0
    for start in range(0, len(new_chunks), BATCH_SIZE):
        batch = new_chunks[start:start + BATCH_SIZE]
        texts = [c["text"] for c in batch]
        batch_ids = [c["id"] for c in batch]
        metadatas = [c["metadata"] for c in batch]

        try:
            embeddings = embed_batch(texts)
        except Exception as e:
            print(f"    ERROR embedding batch: {e}")
            continue

        collection.add(
            ids=batch_ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        total_embedded += len(batch)

    return total_embedded


def main():
    collection = get_collection()
    print(f"Connected to collection '{COLLECTION_NAME}' ({collection.count()} chunks currently)")

    total_new = 0

    print("\nActs:")
    for name in pp.KNOWN_ACTS:
        chunks = pp.parse_known_act(name)
        total_new += embed_chunks(collection, chunks, name)

    print("\nRegulations:")
    for name in pp.KNOWN_REGULATIONS:
        chunks = pp.parse_known_regulation(name)
        total_new += embed_chunks(collection, chunks, name)

    print(f"\nDone. {total_new} new provincial chunks embedded.")
    print(f"Collection now has {collection.count()} total chunks.")

    # Establish the update-check baseline now, as a cheap side effect --
    # fetches and hashes each act/regulation again (no embedding), so a
    # later `main.py --update` has something real to compare against
    # instead of treating everything as changed on its first run.
    print("\nEstablishing provincial update-check baseline...")
    pp.check_provincial_updates()
    print("Baseline saved to data/provincial_hashes.json")


if __name__ == "__main__":
    main()