"""
debug_fence_context.py — WestKelownaBot (diagnostic, not part of the app)

Retrieval was confirmed correct (both real "3.12 FENCES" chunks ranked
#1 and #2, well within TOP_K). This prints the EXACT context string
build_context_and_sources() produces for the fence question -- i.e.
character-for-character what the model actually received -- to check
whether something (extraction garbling, truncation, formatting) made
the real fence-height numbers hard for the model to use even though
they were present.

Run: python3 debug_fence_context.py
"""

import sys
sys.path.insert(0, ".")
import query as q

QUESTION = "How tall can my fence be?"

chunks = q.retrieve_chunks(QUESTION, top_k=q.TOP_K)
context, sources = q.build_context_and_sources(chunks)

print("=== EXACT CONTEXT SENT TO THE MODEL ===\n")
print(context)
print("\n=== SOURCES LIST ===")
for s in sources:
    print(f"  {s['doc_title']}")