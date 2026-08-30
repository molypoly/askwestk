"""
debug_noise_followup.py — WestKelownaBot (diagnostic, not part of the app)

Reproduces the exact conversation that produced a weak noise-rules
answer: a home-business-licence question, followed by "what are the
noise rules?" as a bare follow-up. Prints what rewrite_question()
actually turned the follow-up into, then compares retrieve_chunks()
results for that rewritten version against the plain original question
-- to see whether the rewrite over-narrowed the search away from the
real Good Neighbour Bylaw noise content (already confirmed to work
fine when asked standalone).

Run: python3 debug_noise_followup.py
"""

import sys
sys.path.insert(0, ".")
import query as q

history = [{
    "question": "Do I need a business licence for a home-based business?",
    "answer": (
        "Based on the excerpts available, the City of West Kelowna's zoning "
        "bylaw sets out detailed rules about how a home-based business may "
        "operate, but the excerpts don't explicitly state whether a business "
        "licence is required specifically for home-based businesses."
    ),
}]

follow_up = "what are the noise rules?"

rewritten = q.rewrite_question(follow_up, history)
print(f"Original follow-up: {follow_up!r}")
print(f"Rewritten to:        {rewritten!r}\n")

print("=" * 70)
print("RETRIEVAL WITH THE REWRITTEN (context-narrowed) QUERY")
print("=" * 70)
narrowed_results = q.retrieve_chunks(rewritten, top_k=8)
for i, c in enumerate(narrowed_results, 1):
    print(f"#{i}  distance={c['distance']:.4f}  [{c['metadata'].get('source_file')}] {c['metadata'].get('header')!r}")

print()
print("=" * 70)
print("RETRIEVAL WITH A PLAIN, STANDALONE VERSION OF THE SAME QUESTION")
print("=" * 70)
plain_results = q.retrieve_chunks("what are the noise bylaw hours?", top_k=8)
for i, c in enumerate(plain_results, 1):
    print(f"#{i}  distance={c['distance']:.4f}  [{c['metadata'].get('source_file')}] {c['metadata'].get('header')!r}")