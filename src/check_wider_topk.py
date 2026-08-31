"""
check_wider_topk.py — WestKelownaBot (diagnostic, not part of the app)

Checks whether the real "Noise Regulations" section content (confirmed
to exist in 0151-good-neighbour-consolidated.pdf via its own Table of
Contents, but absent from the top 8 results for "what are the noise
rules...") is sitting just beyond production's TOP_K=8 cutoff, or is
ranked too far down for a modest TOP_K increase to realistically help.

Run: python3 check_wider_topk.py
"""

import sys
sys.path.insert(0, ".")
import query as q

WIDE_TOP_K = 15

results = q.retrieve_chunks("What are the noise rules in the City of West Kelowna?", top_k=WIDE_TOP_K)

print(f"Retrieved top {WIDE_TOP_K} chunks (production TOP_K is normally {q.TOP_K})\n")

for i, c in enumerate(results, 1):
    text_preview = c["text"][:60].replace("\n", " ")
    in_cutoff = " (within production TOP_K)" if i <= q.TOP_K else " (would be CUT OFF in production)"
    print(f"#{i:2d}  distance={c['distance']:.4f}  [{c['metadata'].get('source_file')}]  {text_preview!r}{in_cutoff}")