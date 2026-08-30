"""
debug_fence_retrieval.py — WestKelownaBot (diagnostic, not part of the app)

Runs the real retrieve_chunks() against the fence-height question with a
much larger top_k than production (TOP_K=8), to see:
  1. What actually got retrieved in the real top 8 (what the bot saw)
  2. Where the real "3.12 FENCES" chunk ranked among a wider pool --
     tells us whether this is a TOP_K sizing problem (it ranked #9-20,
     just missed the cutoff) or a deeper relevance problem (it ranked
     much lower, meaning the embedding genuinely doesn't see it as
     similar to the question as phrased).

Run: python3 debug_fence_retrieval.py
"""

import sys
sys.path.insert(0, ".")
import query as q

QUESTION = "How tall can my fence be?"
WIDE_TOP_K = 25

results = q.retrieve_chunks(QUESTION, top_k=WIDE_TOP_K)

print(f"Question: {QUESTION!r}")
print(f"Retrieved top {WIDE_TOP_K} chunks (production TOP_K is normally {q.TOP_K})\n")

for i, chunk in enumerate(results, 1):
    source = chunk["metadata"].get("source_file", "")
    header = chunk["metadata"].get("header", "")
    distance = chunk["distance"]
    is_real_fence_chunk = source == "part-3-general-regulations.pdf" and "FENCES" in header.upper()
    marker = " <<< REAL FENCE-HEIGHT CHUNK" if is_real_fence_chunk else ""
    in_production_cutoff = " (within production TOP_K)" if i <= q.TOP_K else " (would be CUT OFF in production)"
    print(f"#{i:2d}  distance={distance:.4f}  [{source}] {header!r}{marker}{in_production_cutoff}")