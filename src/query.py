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
import sys
import cohere
import chromadb
from chromadb.config import Settings
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "chroma")
COLLECTION_NAME = "westkelowna_bylaws"

COHERE_API_KEY = os.environ.get("COHERE_API_KEY")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")

if not COHERE_API_KEY:
    print("ERROR: COHERE_API_KEY not set (check your .env file)")
    sys.exit(1)
if not ANTHROPIC_API_KEY:
    print("ERROR: ANTHROPIC_API_KEY not set (check your .env file)")
    sys.exit(1)

CHROMA_SETTINGS = Settings(anonymized_telemetry=False)

TOP_K = 8

REWRITE_MODEL = "claude-haiku-4-5-20251001"
ANSWER_MODEL = "claude-sonnet-4-6"

co = cohere.Client(COHERE_API_KEY)
anthropic_client = Anthropic(api_key=ANTHROPIC_API_KEY)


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

    prompt = f"""Given this recent conversation about City of West Kelowna bylaws, rewrite the latest question into a standalone question that includes any context needed to understand it on its own (e.g. resolve pronouns, carry forward a topic). If the question is already standalone, return it unchanged. Reply with ONLY the rewritten question, nothing else.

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


def build_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        label = label_source(chunk["metadata"])
        parts.append(f"[Source {i}: {label}]\n{chunk['text']}")
    return "\n\n".join(parts)


def generate_answer(question: str, context: str) -> str:
    prompt = f"""You are answering questions about City of West Kelowna, BC bylaws and, where relevant, BC provincial law for a member of the public. Use ONLY the excerpts below to answer. If the excerpts don't contain enough information to answer, say so clearly rather than guessing.

The excerpts are labeled by source -- some are City of West Kelowna bylaws, others are BC provincial Acts or Regulations. Cite which specific source(s) your answer draws from, and be clear about which level of government each rule comes from (the City vs. the Province) since they're enforced differently. Use plain, non-legal language where possible, but don't lose accuracy for the sake of simplicity.

This is an independent, unofficial tool -- not an official City of West Kelowna resource. Make that clear if the question suggests the person might think otherwise.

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

    chunks = retrieve_chunks(rewritten)
    if not chunks:
        answer = "I couldn't find anything relevant in the indexed bylaws for that question."
        history.append({"question": question, "answer": answer})
        return answer, history

    context = build_context(chunks)
    answer = generate_answer(rewritten, context)

    history.append({"question": question, "answer": answer})
    return answer, history


def query_stream(question: str, history: list[dict]):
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

    chunks = retrieve_chunks(rewritten)
    if not chunks:
        answer = "I couldn't find anything relevant in the indexed bylaws for that question."
        yield {"type": "token", "text": answer}
        history.append({"question": question, "answer": answer})
        yield {"type": "done", "sources": []}
        return

    context = build_context(chunks)
    prompt = f"""You are answering questions about City of West Kelowna, BC bylaws and, where relevant, BC provincial law for a member of the public. Use ONLY the excerpts below to answer. If the excerpts don't contain enough information to answer, say so clearly rather than guessing.

The excerpts are labeled by source -- some are City of West Kelowna bylaws, others are BC provincial Acts or Regulations. Cite which specific source(s) your answer draws from, and be clear about which level of government each rule comes from (the City vs. the Province) since they're enforced differently. Use plain, non-legal language where possible, but don't lose accuracy for the sake of simplicity.

This is an independent, unofficial tool -- not an official City of West Kelowna resource. Make that clear if the question suggests the person might think otherwise.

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
        error_msg = f"Something went wrong generating an answer: {e}"
        yield {"type": "token", "text": error_msg}
        full_answer = error_msg

    history.append({"question": question, "answer": full_answer})

    sources = []
    seen_titles = set()
    for chunk in chunks:
        title = chunk["metadata"].get("doc_title", "Unknown source")
        if title not in seen_titles:
            seen_titles.add(title)
            sources.append({
                "doc_title": title,
                "source_file": chunk["metadata"].get("source_file", ""),
                "jurisdiction": chunk["metadata"].get("jurisdiction", "municipal"),
                "source_url": chunk["metadata"].get("source_url", ""),
            })

    yield {"type": "done", "sources": sources}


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