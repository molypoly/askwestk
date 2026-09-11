"""
query.py — WestKelownaBot

The core RAG loop: embed the user's question, retrieve the most relevant
chunks from the ChromaDB collection, and have Claude generate a plain-
language answer grounded in those chunks.

Scope for this first version: municipal bylaw Q&A only. No zoning/GIS
address lookup and no provincial law layer yet -- both KelownaBot and
KamloopsBot added those as separate, later steps, and this file follows
the same order rather than trying to build everything at once.

Known fixes baked in from day one:
  - CHROMA_SETTINGS(anonymized_telemetry=False), matching embed.py, so
    this file and embed.py never collide with different client settings
    on the same on-disk collection.
  - No `temperature` param anywhere -- Anthropic is deprecating it on
    newer models (Opus 4.7+, Sonnet 5), and both KelownaBot and
    KamloopsBot hit real production crashes from it before removing it.
    If retrieval consistency becomes a real problem later, that's worth
    revisiting deliberately -- not assuming it's needed preemptively.

Run: python3 query.py   (interactive CLI loop, for testing)
"""

import os
import re
import sys
import json
from datetime import datetime, timezone, timedelta
import cohere
import chromadb
import requests
from chromadb.config import Settings
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma")
QUERY_LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "query_log.jsonl")
ERROR_LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "error_log.jsonl")

# Shown to real users when generation fails, for ANY reason -- never
# the raw exception text. Confirmed via batch_test.py that a real
# Anthropic billing error ("Your credit balance is too low...") was
# leaking verbatim to end users; that's both unhelpful to them and
# exposes internal account/billing details that are none of their
# business.
GENERIC_ERROR_MESSAGE = (
    "Sorry, something went wrong generating an answer just now. "
    "Please try again in a moment, or contact the City of West Kelowna "
    "directly if you need an answer right away."
)

# BC adopted permanent year-round DST (UTC-7, no seasonal clock changes)
# starting March 8, 2026 -- a fixed offset is safe to hardcode for any
# timestamp after that date, same fact already established for
# KelownaBot/KamloopsBot's logging.
BC_TZ = timezone(timedelta(hours=-7))
COLLECTION_NAME = "westkelowna_bylaws"

COHERE_API_KEY = os.environ.get("COHERE_API_KEY")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
# Optional -- confirmed working via test_zoning_lookup.py (geocoding +
# live ArcGIS zoning query), but the bot should still run fine without
# it. If unset, is_zoning_question()'s gate simply never fires a lookup.
ESRI_API_KEY = os.environ.get("ESRI_API_KEY")

if not COHERE_API_KEY:
    print("ERROR: COHERE_API_KEY not set (check your .env file)")
    sys.exit(1)
if not ANTHROPIC_API_KEY:
    print("ERROR: ANTHROPIC_API_KEY not set (check your .env file)")
    sys.exit(1)
if not ESRI_API_KEY:
    print("WARNING: ESRI_API_KEY not set -- live zoning lookup by address will be disabled.")

CHROMA_SETTINGS = Settings(anonymized_telemetry=False)

TOP_K = 8

REWRITE_MODEL = "claude-haiku-4-5-20251001"
ANSWER_MODEL = "claude-sonnet-4-6"

co = cohere.Client(COHERE_API_KEY)
anthropic_client = Anthropic(api_key=ANTHROPIC_API_KEY)

GEOCODE_URL = "https://geocode-api.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates"
ZONING_QUERY_URL = "https://gis.westkelownacity.ca/arcgis/rest/services/Public/ZoningBylaw320/MapServer/224/query"

# Only trigger the live zoning lookup when the question shows real
# zoning intent -- a question that merely mentions a street address for
# an unrelated reason (e.g. a noise complaint at that address) shouldn't
# get routed into zoning-only handling. This is the same gating bug
# class KamloopsBot hit for real: an address mentioned in an unrelated
# question was wrongly triggering zoning-restricted retrieval.
ZONING_INTENT_KEYWORDS = [
    "zone", "zoning", "zoned", "setback", "permitted use", "allowed use",
    "can i build", "build a", "subdivide", "subdivision", "density",
    "height limit", "lot coverage", "what can i do with", "rezone",
]

# Matches a plausible civic address: a house number followed by a street
# name ending in a common street-type word. Deliberately permissive on
# the street name itself (any words) since West Kelowna street names
# vary widely -- the number + street-type suffix is the real signal.
ADDRESS_RE = re.compile(
    r"\d+\s+[A-Za-z0-9][A-Za-z0-9\s\.]*?"
    r"(?:Road|Rd|Street|St|Avenue|Ave|Drive|Dr|Highway|Hwy|Boulevard|Blvd|"
    r"Lane|Ln|Way|Court|Crt|Ct|Place|Pl|Crescent|Cres)\b",
    re.IGNORECASE,
)

# Legal land descriptions (e.g. "Lot 23, DL 506, ODYD, Plan 29377") --
# the same kind of identifying-property-location info as a civic
# address, just in the other format BC land records use. Seen for real
# in the corpus itself (Part 14's P2 site-specific exception).
LEGAL_LAND_RE = re.compile(
    r"Lot\s+\d+[A-Za-z]?,?\s+(?:DL\s+\d+,?\s+)?[A-Za-z]*,?\s*Plan\s+\d+",
    re.IGNORECASE,
)


def compute_confidence(top_distance: float) -> int:
    """A rough, eyeball-only confidence heuristic (0-100) from the best-
    matching chunk's ChromaDB distance -- NOT a calibrated probability.
    ChromaDB's default L2 distance on normalized embeddings roughly
    ranges 0 (identical) to ~2 (unrelated), so this treats 0 as 100%
    and 2+ as 0%, clamped either direction. Good enough for spotting
    "this answer was probably a weak match" in the admin log at a
    glance; not meant to be more precise than that."""
    return round(max(0, min(100, (1 - top_distance / 2) * 100)))


def redact_pii(text: str) -> str:
    """Returns a copy of text with addresses and legal land descriptions
    replaced by a placeholder -- for the LOGGED copy only. Never applied
    to the text used for the live answer or the zoning lookup itself;
    those need the real address to actually work. This function exists
    solely so query logs don't end up holding a property-identifying
    history of who asked about what address."""
    text = ADDRESS_RE.sub("[address redacted]", text)
    text = LEGAL_LAND_RE.sub("[legal description redacted]", text)
    return text


def bc_now() -> str:
    return datetime.now(BC_TZ).isoformat()


def log_error(question: str, error: Exception, session_id: str = "") -> None:
    """Logs the REAL error details server-side -- this is the one place
    the raw exception text is allowed to appear, since it never reaches
    the user. Written both to a file (for later review) and to stderr
    (so it shows up immediately in `journalctl -u askwestk` without
    needing to go find the file)."""
    try:
        entry = {
            "timestamp": bc_now(),
            "session_id": session_id,
            "question": redact_pii(question),
            "error_type": type(error).__name__,
            "error_message": str(error),
        }
        print(f"[ERROR] {entry['timestamp']} -- {entry['error_type']}: {entry['error_message']}", flush=True)
        os.makedirs(os.path.dirname(ERROR_LOG_FILE), exist_ok=True)
        with open(ERROR_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass  # logging the error should never itself crash the request


def log_query(question: str, answer: str, sources: list[dict], session_id: str = "", confidence: int | None = None) -> None:
    """Appends one redacted log entry to data/query_log.jsonl. Fails
    silently on any error -- a logging failure should never break the
    actual answer being served to a real user."""
    try:
        entry = {
            "timestamp": bc_now(),
            "session_id": session_id,
            "question": redact_pii(question),
            "answer": redact_pii(answer),
            "confidence": confidence,
            "sources": [
                {"doc_title": s.get("doc_title", ""), "jurisdiction": s.get("jurisdiction", "municipal")}
                for s in sources
            ],
        }
        os.makedirs(os.path.dirname(QUERY_LOG_FILE), exist_ok=True)
        with open(QUERY_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def is_zoning_question(question: str) -> bool:
    lower = question.lower()
    return any(kw in lower for kw in ZONING_INTENT_KEYWORDS)


def extract_address(question: str) -> str | None:
    match = ADDRESS_RE.search(question)
    return match.group(0).strip() if match else None


def geocode_address(address: str) -> tuple[float, float] | None:
    """Returns (longitude, latitude) in WGS84, or None if no match or
    the geocoder isn't available (no key, network error, etc.) --
    callers treat None as "couldn't look this up," not a hard failure."""
    if not ESRI_API_KEY:
        return None

    full_address = f"{address}, West Kelowna, BC"
    params = {
        "SingleLine": full_address,
        "f": "json",
        "outFields": "*",
        "maxLocations": 1,
        "token": ESRI_API_KEY,
    }
    try:
        resp = requests.get(GEOCODE_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return None

    candidates = data.get("candidates", [])
    if not candidates:
        return None

    location = candidates[0]["location"]
    return location["x"], location["y"]


def query_zone(longitude: float, latitude: float) -> dict | None:
    """Queries West Kelowna's live zoning layer for the polygon
    containing this point. Returns {"zone": ..., "description": ...} or
    None if nothing was found or the service is unreachable."""
    geometry = {"x": longitude, "y": latitude, "spatialReference": {"wkid": 4326}}
    params = {
        "geometry": str(geometry).replace("'", '"'),
        "geometryType": "esriGeometryPoint",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "Zone,Description,Status",
        "returnGeometry": "false",
        "f": "json",
    }
    try:
        resp = requests.get(ZONING_QUERY_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return None

    if "error" in data:
        return None

    features = data.get("features", [])
    if not features:
        return None

    attrs = features[0]["attributes"]
    return {"zone": attrs.get("Zone"), "description": attrs.get("Description")}


def lookup_zoning(question: str) -> dict | None:
    """Full address -> zone pipeline for a question, gated on zoning
    intent. Returns {"address": ..., "zone": ..., "description": ...}
    or None if the question isn't zoning-related, no address was found,
    or the lookup failed at any step -- always fails soft, since a
    zoning-lookup miss should never block the rest of the answer."""
    if not is_zoning_question(question):
        return None

    address = extract_address(question)
    if not address:
        return None

    coords = geocode_address(address)
    if not coords:
        return None

    zone_info = query_zone(*coords)
    if not zone_info:
        return None

    return {"address": address, **zone_info}


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR, settings=CHROMA_SETTINGS)
    return client.get_collection(name=COLLECTION_NAME)


def rewrite_question(question: str, history: list[dict]) -> str:
    """Rewrite a possibly-vague follow-up question into a standalone
    query, using recent conversation history for context. Falls back to
    the original question on any error rather than blocking the whole
    pipeline over a rewrite failure."""
    if not history:
        return question

    context_lines = []
    for turn in history[-3:]:
        context_lines.append(f"Q: {turn['question']}")
        context_lines.append(f"A: {turn['answer'][:300]}")
    context = "\n".join(context_lines)

    prompt = f"""Given this recent conversation about City of West Kelowna bylaws, decide whether the latest question is already a complete, self-contained question, or whether it depends on the prior conversation to be understood.

Only rewrite it if it genuinely can't stand alone -- e.g. it uses a pronoun with no clear antecedent ("what about that?"), is a sentence fragment ("and on weekends?"), or is an ellipsis that omits the actual subject ("what's the fee for it?"). In those cases, rewrite it into a standalone question that fills in what's missing from the conversation.

If the latest question already reads as a complete, well-formed question on its own -- even if it's topically related to what was just discussed -- leave it EXACTLY as written. Do not add scope, qualifiers, or context it didn't ask for. A general question asked right after a narrower one is not automatically about that narrower topic; treat it as its own question unless it clearly isn't.

Reply with ONLY the question (rewritten or unchanged), nothing else.

Conversation:
{context}

Latest question: {question}"""

    try:
        response = anthropic_client.messages.create(
            model=REWRITE_MODEL,
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}],
        )
        rewritten = response.content[0].text.strip()
        return rewritten if rewritten else question
    except Exception as e:
        print(f"  (rewrite failed, using original question: {e})")
        return question


def retrieve_chunks(question: str, top_k: int = TOP_K) -> list[dict]:
    embed_response = co.embed(
        texts=[question],
        model="embed-english-v3.0",
        input_type="search_query",
    )
    query_embedding = embed_response.embeddings[0]

    collection = get_collection()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        })

    # Confirmed via check_weather_distances.py on real production data:
    # every chunk for a genuinely off-topic question ("what's the weather
    # like today?") scored 24-33% confidence, while every chunk for two
    # genuinely on-topic questions scored 46%+ -- a clean gap. Filtering
    # here (not just from the displayed sources list) keeps context and
    # citations consistent, so a dropped chunk can never leave a
    # dangling "Source N" reference in the answer.
    MIN_SOURCE_CONFIDENCE = 40
    chunks = [c for c in chunks if compute_confidence(c["distance"]) >= MIN_SOURCE_CONFIDENCE]

    return chunks


def label_source(metadata: dict) -> str:
    """Build a jurisdiction-aware label for a chunk's source, so the
    model (and eventually the UI) can distinguish a City of West Kelowna
    bylaw from BC provincial law rather than presenting both as generic
    "sources" -- the same distinction KelownaBot's citations make."""
    doc_title = metadata.get("doc_title", "Unknown source")
    jurisdiction = metadata.get("jurisdiction", "municipal")

    if jurisdiction == "provincial":
        regnum = metadata.get("regnum")
        if regnum:
            return f"Provincial Regulation: {doc_title} (B.C. Reg. {regnum})"
        return f"Provincial Act: {doc_title}"

    return f"City of West Kelowna Bylaw: {doc_title}"


def build_context_and_sources(chunks: list[dict]) -> tuple[str, list[dict]]:
    """Builds the prompt context AND the deduplicated, numbered source
    list from the same pass over chunks -- the two are returned together
    on purpose. Numbering chunks by raw index (1, 2, 3...) would give
    each chunk its own number even when several chunks come from the
    same document, so the model might cite "Source 4" for a chunk whose
    document only appears once in the deduplicated list shown to the
    user -- the citation and the pill list would refer to different
    numbering schemes and drift out of sync. Numbering by document
    instead (first-occurrence order) means every chunk from the same
    bylaw shares one number, and that number is guaranteed to match its
    position in the returned source list."""
    doc_number: dict[str, int] = {}
    unique_sources: list[dict] = []
    parts = []

    for chunk in chunks:
        metadata = chunk["metadata"]
        title = metadata.get("doc_title", "Unknown source")

        if title not in doc_number:
            doc_number[title] = len(unique_sources) + 1
            unique_sources.append({
                "doc_title": title,
                "source_file": metadata.get("source_file", ""),
                "jurisdiction": metadata.get("jurisdiction", "municipal"),
                "source_url": metadata.get("source_url", ""),
            })

        number = doc_number[title]
        label = label_source(metadata)
        parts.append(f"[Source {number}: {label}]\n{chunk['text']}")

    context = "\n\n".join(parts)
    return context, unique_sources


def generate_answer(question: str, context: str) -> str:
    prompt = f"""You are answering questions about City of West Kelowna, BC bylaws and, where relevant, BC provincial law for a member of the public. Use ONLY the excerpts below to answer. If the excerpts don't contain enough information to answer, say so clearly rather than guessing.

The excerpts are labeled by source -- some are City of West Kelowna bylaws, others are BC provincial Acts or Regulations. Cite which specific source(s) your answer draws from, and be clear about which level of government each rule comes from (the City vs. the Province) since they're enforced differently. Use plain, non-legal language where possible, but don't lose accuracy for the sake of simplicity.

This is an independent, unofficial tool -- not an official City of West Kelowna resource. Make that clear if the question suggests the person might think otherwise.

When a question has a direct yes-or-no answer, work through the relevant rule first, then state your conclusion clearly at the end -- don't open with a verdict before you've laid out the reasoning behind it. A conclusion stated before the supporting facts risks not matching them once you get there.

Excerpts:
{context}

Question: {question}"""

    response = anthropic_client.messages.create(
        model=ANSWER_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


def query(question: str, history: list[dict]) -> tuple[str, list[dict]]:
    rewritten = rewrite_question(question, history)
    if rewritten != question:
        print(f"  (rewritten as: {rewritten})")

    zoning_info = lookup_zoning(rewritten)
    retrieval_query = rewritten
    if zoning_info:
        print(f"  (live zoning for {zoning_info['address']}: {zoning_info['zone']})")
        retrieval_query = f"{rewritten} zoned {zoning_info['zone']} {zoning_info['description']}"

    chunks = retrieve_chunks(retrieval_query)

    if zoning_info:
        chunks.insert(0, {
            "text": (
                f"The property at {zoning_info['address']} is zoned "
                f"{zoning_info['zone']} — {zoning_info['description']}, "
                f"according to the City of West Kelowna's live zoning map. "
                f"This is real-time, authoritative zoning data for this "
                f"specific address, current as of right now."
            ),
            "metadata": {
                "doc_title": "Live Zoning Lookup (City of West Kelowna GIS)",
                "source_file": "",
                "jurisdiction": "municipal",
                "source_url": "https://experience.arcgis.com/experience/050158d326d24f46bd2056eaf20cebde/",
            },
        })

    if not chunks:
        answer = "I couldn't find anything relevant in the indexed bylaws for that question."
        history.append({"question": question, "answer": answer})
        return answer, history

    context, _sources = build_context_and_sources(chunks)
    answer = generate_answer(rewritten, context)

    history.append({"question": question, "answer": answer})
    return answer, history


def query_stream(question: str, history: list[dict], session_id: str = ""):
    """Generator version of query(), for app.py's SSE endpoint. Yields
    dicts describing what happened at each step:
      {"type": "status", "text": "..."}          -- progress messages
      {"type": "token", "text": "..."}            -- one streamed answer token
      {"type": "done", "sources": [...]}          -- final event, always sent

    A "done" event is always yielded, even on the no-chunks-found and
    error paths -- the CLI's query() had a real bug once where early-
    return paths skipped output entirely (a print()-vs-return mismatch);
    this generator avoids that class of bug by always reaching one
    terminal yield no matter which branch is taken.
    """
    rewritten = rewrite_question(question, history)
    if rewritten != question:
        yield {"type": "status", "text": f"Rewritten as: {rewritten}"}

    zoning_info = lookup_zoning(rewritten)
    retrieval_query = rewritten
    if zoning_info:
        yield {"type": "status", "text": f"Found live zoning for {zoning_info['address']}: {zoning_info['zone']}..."}
        # Augmenting the retrieval query with the actual zone code and
        # description (rather than just the raw question) means semantic
        # search naturally surfaces the matching Zoning Bylaw Part --
        # e.g. a "P2" result pulls Part 14 (Parks and Institutional)
        # content -- without needing a hardcoded zone-code-to-Part
        # mapping, which would need separate upkeep as zones change.
        retrieval_query = f"{rewritten} zoned {zoning_info['zone']} {zoning_info['description']}"

    yield {"type": "status", "text": "Searching West Kelowna bylaws and BC law..."}
    chunks = retrieve_chunks(retrieval_query)
    confidence = compute_confidence(chunks[0]["distance"]) if chunks else None

    if zoning_info:
        # Prepended as an ordinary chunk (not a special case) so it
        # flows through build_context_and_sources' existing numbering
        # and dedup logic unchanged, and always lands as Source 1.
        chunks.insert(0, {
            "text": (
                f"The property at {zoning_info['address']} is zoned "
                f"{zoning_info['zone']} — {zoning_info['description']}, "
                f"according to the City of West Kelowna's live zoning map. "
                f"This is real-time, authoritative zoning data for this "
                f"specific address, current as of right now."
            ),
            "metadata": {
                "doc_title": "Live Zoning Lookup (City of West Kelowna GIS)",
                "source_file": "",
                "jurisdiction": "municipal",
                "source_url": "https://experience.arcgis.com/experience/050158d326d24f46bd2056eaf20cebde/",
            },
        })

    if not chunks:
        answer = "I couldn't find anything relevant in the indexed bylaws for that question."
        yield {"type": "token", "text": answer}
        history.append({"question": question, "answer": answer})
        yield {"type": "done", "sources": []}
        return

    context, unique_sources = build_context_and_sources(chunks)

    # Counted from unique_sources (the deduplicated document list), not
    # raw chunks -- counting raw chunks here was a real, confirmed bug:
    # several chunks can come from the same document (e.g. three chunks
    # from Part 3), so "Found 8 source(s)" in the status line didn't
    # match the 5 actual source pills shown once duplicates collapsed.
    municipal_count = sum(1 for s in unique_sources if s.get("jurisdiction", "municipal") != "provincial")
    provincial_count = len(unique_sources) - municipal_count
    if provincial_count:
        yield {"type": "status", "text": f"Found {municipal_count} bylaw and {provincial_count} provincial law source(s) — generating answer..."}
    else:
        yield {"type": "status", "text": f"Found {municipal_count} relevant source(s) — generating answer..."}

    prompt = f"""You are answering questions about City of West Kelowna, BC bylaws and, where relevant, BC provincial law for a member of the public. Use ONLY the excerpts below to answer. If the excerpts don't contain enough information to answer, say so clearly rather than guessing.

The excerpts are labeled by source -- some are City of West Kelowna bylaws, others are BC provincial Acts or Regulations. Cite which specific source(s) your answer draws from, and be clear about which level of government each rule comes from (the City vs. the Province) since they're enforced differently. Use plain, non-legal language where possible, but don't lose accuracy for the sake of simplicity.

This is an independent, unofficial tool -- not an official City of West Kelowna resource. Make that clear if the question suggests the person might think otherwise.

When a question has a direct yes-or-no answer, work through the relevant rule first, then state your conclusion clearly at the end -- don't open with a verdict before you've laid out the reasoning behind it. A conclusion stated before the supporting facts risks not matching them once you get there.

Excerpts:
{context}

Question: {rewritten}"""

    full_answer = ""
    try:
        with anthropic_client.messages.stream(
            model=ANSWER_MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            for text in stream.text_stream:
                full_answer += text
                yield {"type": "token", "text": text}
    except Exception as e:
        log_error(question, e, session_id)
        yield {"type": "token", "text": GENERIC_ERROR_MESSAGE}
        full_answer = GENERIC_ERROR_MESSAGE

    history.append({"question": question, "answer": full_answer})
    log_query(question, full_answer, unique_sources, session_id, confidence)

    yield {"type": "done", "sources": unique_sources}


def main():
    print("WestKelownaBot -- interactive query test (Ctrl+C to exit)")
    print(f"Connected to collection '{COLLECTION_NAME}'\n")

    history: list[dict] = []
    while True:
        try:
            question = input("Ask a question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not question:
            continue

        answer, history = query(question, history)
        print(f"\n{answer}\n")
        print("-" * 70)


if __name__ == "__main__":
    main()