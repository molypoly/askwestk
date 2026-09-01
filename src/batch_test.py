"""
batch_test.py — AskWestK

Runs a curated set of realistic test questions against the LIVE production
site (not a local import), the same way a real user actually would, and
reports each answer's confidence score plus a preview -- so a quick scan
can flag anything worth reading in full before reaching out to the City.

Run: python3 batch_test.py
"""

import json
import time
import requests

BASE_URL = "https://askwestk.digitizeokanagan.com"

# Spans the main categories a real user would ask about, plus a few
# deliberate edge cases (out-of-scope, vague, provincial-only) to check
# the tool is honest about what it doesn't know rather than guessing.
TEST_QUESTIONS = [
    # Zoning / property
    "What zone is 3731 Old Okanagan Highway in?",
    "How tall can my fence be?",
    "What's the setback for a residential zone near agricultural land?",
    "Can I build a secondary suite on my property?",
    "What's the maximum building height in a commercial zone?",

    # Business / licensing
    "Do I need a business licence for a home-based business?",
    "How much does a business licence cost?",
    "Can I run a short-term rental in West Kelowna?",

    # Noise / nuisance
    "What are the noise bylaw hours?",
    "Can my neighbour run a lawnmower at 6am?",
    "What are the rules about barking dogs?",

    # Animals
    "How many dogs can I own?",
    "What are the rules for keeping backyard chickens?",
    "Do I need to license my dog?",

    # Parking / traffic
    "Can I park my RV on the street overnight?",
    "What's the speed limit on a residential road?",

    # Parks / property maintenance
    "Can I have a fire pit in my backyard?",
    "What are the rules about unsightly premises?",

    # Provincial law (should clearly distinguish from municipal)
    "How much notice does my landlord need to give for a rent increase?",
    "What are the rules for ending a tenancy?",

    # Edge cases -- should honestly say it doesn't know, not guess
    "What's the population of West Kelowna?",
    "Can I get a permit to sell fireworks?",
    "What's the weather like today?",
]


def ask_question(question: str, session_id: str) -> dict:
    """POSTs to the live /ask endpoint and collects the full SSE
    response, same as a real browser session would. Returns the final
    answer text, confidence, and sources."""
    resp = requests.post(
        f"{BASE_URL}/ask",
        json={"question": question, "session_id": session_id},
        stream=True,
        timeout=60,
    )

    full_answer = ""
    sources = []

    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        event = json.loads(line[6:])
        if event["type"] == "token":
            full_answer += event["text"]
        elif event["type"] == "done":
            sources = event.get("sources", [])

    return {"answer": full_answer, "sources": sources}


def main():
    print(f"Testing {len(TEST_QUESTIONS)} questions against {BASE_URL}\n")

    results = []
    for i, question in enumerate(TEST_QUESTIONS, 1):
        print(f"[{i}/{len(TEST_QUESTIONS)}] {question}")
        try:
            result = ask_question(question, session_id=f"batch-test-{i}")
            preview = result["answer"][:150].replace("\n", " ")
            source_titles = [s.get("doc_title", "?") for s in result["sources"]]
            print(f"    -> {preview}...")
            print(f"    sources: {source_titles}")
            results.append({"question": question, **result})
        except Exception as e:
            print(f"    FAILED: {e}")
            results.append({"question": question, "error": str(e)})
        time.sleep(1)  # polite delay between requests to your own live site
        print()

    with open("batch_test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nDone. Full results written to batch_test_results.json")
    print("Check the admin panel's query log for confidence scores on each of these.")


if __name__ == "__main__":
    main()