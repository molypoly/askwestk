"""
app.py — WestKelownaBot

FastAPI backend: serves the frontend, streams answers over SSE via
query.query_stream(), and exposes /sources built from the live ChromaDB
collection rather than a hand-maintained list -- avoids the real staleness
bug found on KelownaBot, where a static bylaw list silently went out of
sync with what was actually indexed.

Also serves an HTTP Basic Auth-protected admin page at an unlisted slug
(ADMIN_PREFIX below) showing corpus stats and the redacted query log.

Run: uvicorn app:app --reload --port 8002
"""

import os
import json
import sys
import secrets

from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.security import HTTPBasic, HTTPBasicCredentials

sys.path.insert(0, os.path.dirname(__file__))
import query as q

app = FastAPI()

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")

# Unlisted, not linked from the main site -- security-through-obscurity
# on the URL itself, with real HTTP Basic Auth as the actual protection.
# Fixed (not regenerated on restart), matching KamloopsBot's admin slug
# pattern -- a slug that changes every restart would be useless.
ADMIN_PREFIX = "/wkb-admin-4127"

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD")

security = HTTPBasic()


def require_admin(credentials: HTTPBasicCredentials = Depends(security)):
    if not ADMIN_USERNAME or not ADMIN_PASSWORD:
        raise HTTPException(status_code=503, detail="Admin access not configured (ADMIN_USERNAME/ADMIN_PASSWORD not set)")
    # secrets.compare_digest avoids a timing-attack side channel on the
    # comparison itself -- minor, but costs nothing to do right.
    valid_user = secrets.compare_digest(credentials.username, ADMIN_USERNAME)
    valid_pass = secrets.compare_digest(credentials.password, ADMIN_PASSWORD)
    if not (valid_user and valid_pass):
        raise HTTPException(status_code=401, detail="Invalid credentials", headers={"WWW-Authenticate": "Basic"})
    return credentials.username


def _load_all_log_entries() -> list[dict]:
    """Chronological (oldest first, matching file order). Returns an
    empty list, not an error, if the log doesn't exist yet -- a brand
    new deployment with zero queries logged is a normal state."""
    if not os.path.isfile(q.QUERY_LOG_FILE):
        return []

    entries = []
    with open(q.QUERY_LOG_FILE, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # skip a corrupted line rather than fail the whole read
    return entries


def read_query_log(
    search: str = "",
    start_date: str = "",
    end_date: str = "",
    min_confidence: int | None = None,
    limit: int = 100,
) -> list[dict]:
    """Most-recent-first, with optional filters. start_date/end_date are
    plain 'YYYY-MM-DD' strings compared against the date portion of each
    entry's ISO timestamp. min_confidence excludes entries with no
    confidence recorded at all (an older entry from before this field
    existed, or a case where retrieval found nothing) rather than
    treating a missing value as passing every threshold."""
    entries = _load_all_log_entries()
    entries.reverse()

    if search:
        search_lower = search.lower()
        entries = [e for e in entries if search_lower in e.get("question", "").lower()]

    if start_date:
        entries = [e for e in entries if e.get("timestamp", "")[:10] >= start_date]

    if end_date:
        entries = [e for e in entries if e.get("timestamp", "")[:10] <= end_date]

    if min_confidence is not None:
        entries = [e for e in entries if e.get("confidence") is not None and e["confidence"] >= min_confidence]

    return entries[:limit]


def most_cited_sources(limit: int = 10) -> list[dict]:
    """Aggregated purely from sources already recorded per log entry --
    no separate tracking needed."""
    entries = _load_all_log_entries()
    counts: dict[str, int] = {}
    for e in entries:
        for s in e.get("sources", []):
            title = s.get("doc_title", "")
            if title:
                counts[title] = counts.get(title, 0) + 1

    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    return [{"doc_title": title, "count": count} for title, count in ranked[:limit]]


def usage_by_day() -> list[dict]:
    """Aggregated purely from each entry's existing timestamp -- no
    separate daily counter needed."""
    entries = _load_all_log_entries()
    counts: dict[str, int] = {}
    for e in entries:
        day = e.get("timestamp", "")[:10]
        if day:
            counts[day] = counts.get(day, 0) + 1

    ranked = sorted(counts.items(), key=lambda kv: kv[0], reverse=True)
    return [{"date": day, "count": count} for day, count in ranked]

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
        for event in q.query_stream(question, history, session_id):
            yield f"data: {json.dumps(event)}\n\n"
        SESSIONS[session_id] = history

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Serve frontend assets (CSS/JS/images if split out later) under /assets
assets_dir = os.path.join(FRONTEND_DIR, "assets")
if os.path.isdir(assets_dir):
    app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")


@app.get(ADMIN_PREFIX)
def admin_page(username: str = Depends(require_admin)):
    return FileResponse(os.path.join(FRONTEND_DIR, "admin.html"))


@app.get(ADMIN_PREFIX + "/api/stats")
def admin_stats(username: str = Depends(require_admin)):
    collection = q.get_collection()
    all_metadata = collection.get()["metadatas"]

    municipal_chunks = sum(1 for m in all_metadata if m.get("jurisdiction", "municipal") != "provincial")
    provincial_chunks = len(all_metadata) - municipal_chunks

    all_logs = _load_all_log_entries()
    last_query_time = max((e["timestamp"] for e in all_logs), default=None)

    return {
        "municipal_chunks": municipal_chunks,
        "provincial_chunks": provincial_chunks,
        "total_chunks": len(all_metadata),
        "total_queries_logged": len(all_logs),
        "last_query_time": last_query_time,
        "most_cited_sources": most_cited_sources(limit=10),
        "usage_by_day": usage_by_day(),
    }


@app.get(ADMIN_PREFIX + "/api/logs")
def admin_logs(
    search: str = "",
    start_date: str = "",
    end_date: str = "",
    min_confidence: int | None = None,
    limit: int = 100,
    username: str = Depends(require_admin),
):
    return {"entries": read_query_log(
        search=search,
        start_date=start_date,
        end_date=end_date,
        min_confidence=min_confidence,
        limit=limit,
    )}