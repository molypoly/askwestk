"""
find_real_noise_chunk.py — WestKelownaBot (diagnostic, not part of the app)

Directly locates the actual noise-regulations chunk(s) in
0151-good-neighbour-consolidated.pdf by looking for real regulatory
content (construction hours, section "7.2", etc.) rather than by
semantic search -- since we've now confirmed search isn't finding it
for "noise rules" phrasing. Once located, we can see its real header
and content to understand why it embeds poorly for that phrasing.

Run: python3 find_real_noise_chunk.py
"""

import json

chunks = json.load(open("../data/chunks.json"))
gnb_chunks = [c for c in chunks if c["source_file"] == "0151-good-neighbour-consolidated.pdf"]

print(f"{len(gnb_chunks)} total chunks in Good Neighbour Bylaw\n")

# Look for chunks with actual noise-regulation content: mentions of
# construction hours, "7.2", decibel, or similar real regulatory
# language rather than just the word "noise" (which the TOC and
# definitions chunks already contain without being the real section).
candidates = [
    c for c in gnb_chunks
    if any(kw in c["text"].lower() for kw in ["construction", "7.2", "decibel", "quiet", "disturb"])
]

print(f"{len(candidates)} candidate chunks with real noise-regulation-like content:\n")
for c in candidates:
    print(f"{'=' * 70}")
    print(f"Header: {c['header']!r}")
    print(f"{'=' * 70}")
    print(c["text"])
    print()