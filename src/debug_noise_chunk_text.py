"""
debug_noise_chunk_text.py — WestKelownaBot (diagnostic, not part of the app)

Prints the FULL text (not just headers) of the top retrieved chunks for
"what are the noise rules in the City of West Kelowna?" -- specifically
to check whether chunks labeled generically ("CONSOLIDATED FOR
CONVENIENCE TO INCLUDE", "TABLE OF CONTENTS") actually contain real
noise-regulation content in their body text, or are genuinely just
boilerplate with nothing useful.

Run: python3 debug_noise_chunk_text.py
"""

import sys
sys.path.insert(0, ".")
import query as q

QUESTION = "What are the noise rules in the City of West Kelowna?"

results = q.retrieve_chunks(QUESTION, top_k=8)

for i, c in enumerate(results, 1):
    print(f"{'=' * 70}")
    print(f"#{i}  distance={c['distance']:.4f}  [{c['metadata'].get('source_file')}]")
    print(f"{'=' * 70}")
    print(c["text"])
    print()