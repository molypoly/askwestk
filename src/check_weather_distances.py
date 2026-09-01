"""
check_weather_distances.py — AskWestK (diagnostic, not part of the app)

Checks the real per-chunk distances for a completely off-topic question,
to pick an evidence-based cutoff for filtering irrelevant sources out of
what gets shown to the user -- confirmed via three separate batch_test.py
runs that "what's the weather like today?" consistently returns 6 clearly
unrelated bylaw sources even while correctly declining to answer.

Run: python3 check_weather_distances.py
"""

import sys
sys.path.insert(0, ".")
import query as q

QUESTIONS = [
    "What's the weather like today?",           # confirmed off-topic, low confidence
    "What are the noise bylaw hours?",           # confirmed genuinely on-topic
    "How tall can my fence be?",                 # confirmed genuinely on-topic, high quality answer
]

for question in QUESTIONS:
    print(f"=== {question!r} ===")
    chunks = q.retrieve_chunks(question, top_k=8)
    for i, c in enumerate(chunks, 1):
        distance = c["distance"]
        confidence = q.compute_confidence(distance)
        print(f"  #{i}  distance={distance:.4f}  confidence={confidence}%  [{c['metadata'].get('doc_title')}]")
    print()