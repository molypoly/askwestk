"""
app.py — WestKelownaBot

FastAPI backend: serves the frontend, streams answers over SSE via
query.query_stream(), and exposes /sources built from the live ChromaDB
collection rather than a hand-maintained list -- avoids the real staleness
bug found on KelownaBot, where a static bylaw list silently went out of
sync with what was actually indexed.

Run: uvicorn app:app --reload --port 8002
"""

import os
import json
import sys

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.dirname(__file__))
import query as q

app = FastAPI()

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

# Simple in-memory per-process session history, keyed by a client-supplied
# session id. Fine for a single-instance deployment (moyer); would need a
# real store for multi-instance.
SESSIONS: dict[str, list[dict]] = {}


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/sources")
def sources():
    """Built live from the ChromaDB collection's metadata, not a static
    list -- so a newly-indexed bylaw always shows up here automatically,
    and a removed one disappears without needing a manual edit."""
    collection = q.get_collection()
    all_metadata = collection.get()["metadatas"]

    seen = {}
    for meta in all_metadata:
        title = meta.get("doc_title", "Unknown")
        if title not in seen:
            seen[title] = {
                "source_file": meta.get("source_file", ""),
                "source_url": meta.get("source_url", ""),
                "jurisdiction": meta.get("jurisdiction", "municipal"),
            }

    doc_list = sorted(
        [{"doc_title": title, **info} for title, info in seen.items()],
        key=lambda d: d["doc_title"],
    )
    return {"documents": doc_list, "count": len(doc_list)}


@app.post("/ask")
async def ask(request: Request):
    body = await request.json()
    question = body.get("question", "").strip()
    session_id = body.get("session_id", "default")

    if not question:
        def empty_stream():
            yield f"data: {json.dumps({'type': 'done', 'sources': []})}\n\n"
        return StreamingResponse(empty_stream(), media_type="text/event-stream")

    history = SESSIONS.get(session_id, [])

    def event_stream():
        for event in q.query_stream(question, history):
            yield f"data: {json.dumps(event)}\n\n"
        SESSIONS[session_id] = history

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Serve frontend assets (CSS/JS/images if split out later) under /assets
assets_dir = os.path.join(FRONTEND_DIR, "assets")
if os.path.isdir(assets_dir):
    app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")