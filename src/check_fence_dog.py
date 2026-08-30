import json
import re

chunks = json.load(open('../data/chunks.json'))

# Whole-word match this time, not a substring that catches "offence"
fence_re = re.compile(r'\bfence\b', re.IGNORECASE)

print("=== Whole-word 'fence' matches in Part 3 General Regulations ===")
part3 = [c for c in chunks if c['source_file'] == 'part-3-general-regulations.pdf' and fence_re.search(c['text'])]
print(f"{len(part3)} chunks")
for c in part3:
    print(f"  {c['header']!r} -> {c['text'][:200]!r}")

print()
print("=== Whole-word 'fence' matches in Good Neighbour Bylaw ===")
gnb = [c for c in chunks if c['source_file'] == '0151-good-neighbour-consolidated.pdf' and fence_re.search(c['text'])]
print(f"{len(gnb)} chunks")
for c in gnb:
    print(f"  {c['header']!r} -> {c['text'][:200]!r}")

print()
print("=== All whole-word 'fence' matches, any file ===")
all_fence = [c for c in chunks if fence_re.search(c['text'])]
print(f"{len(all_fence)} total chunks corpus-wide")
for c in all_fence:
    print(f"  [{c['source_file']}] {c['header']!r}")