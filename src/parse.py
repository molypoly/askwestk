"""
parse.py — WestKelownaBot

Parses every PDF in docs/ into section-aware chunks, written to
data/chunks.json for embed.py to pick up.

Adapted from KelownaBot's parser. West Kelowna's PDFs are simple,
single-topic documents (like Kelowna's originals) rather than KAMPLAN's
messier multi-column CivicWeb exports, so no ligature-space workaround
is expected to be needed here -- flagged as a TODO to verify against
real chunk samples rather than assumed safe.

Known fixes baked in from day one (each was found the hard way on
KelownaBot and/or KamloopsBot, no reason to rediscover them here):
  - is_toc_page(): skips table-of-contents pages (dot-leader detection)
    so bare page-number listings don't get embedded as bogus sections
  - split_into_sections(): does NOT silently drop consecutive
    header-triggering lines with no body text between them
  - extract_header_label(): truncates long numbered clauses
    ("13.43 Where required...") to just the number, flowing the rest
    into body text, instead of using the whole sentence as the header
  - detect_running_footer(): auto-detects a per-document repeating
    footer/letterhead (e.g. "CITY OF WEST KELOWNA") and strips it,
    rather than letting it get misread as a real section header
  - min_page_count floor is 2, not 3+, so short bylaws aren't skipped

Run: python3 parse.py
"""

import os
import re
import json
import fitz  # PyMuPDF

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "chunks.json")
SOURCE_URLS_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "source_urls.json")

MAX_CHUNK_CHARS = 1800
MIN_CHUNK_CHARS = 80

# Boilerplate that shows up mid-document and should never itself become
# section content or be mistaken for a real header.
NAV_PATTERNS = [
    re.compile(r"^CITY OF WEST KELOWNA$", re.IGNORECASE),
    re.compile(r"^BYLAW NO\.?\s*\d+", re.IGNORECASE),
    re.compile(r"^PAGE \d+ OF \d+$", re.IGNORECASE),
    re.compile(r"^\d+\s*$"),  # bare page numbers on their own line
]

# A line made mostly of a title followed by dot-leaders and a page number
# (the classic table-of-contents pattern) -- e.g. "Part 3 - General
# Regulations .......... 12"
TOC_LINE_RE = re.compile(r"\.{4,}\s*\d+\s*$")

# ALL-CAPS section headers (e.g. "GENERAL REGULATIONS"), 3-80 chars, no
# trailing period (to avoid matching sentences that happen to be capitalized).
ALLCAPS_HEADER_RE = re.compile(r"^[A-Z][A-Z0-9 ,\-&/()]{2,79}$")

# Numbered clause headers (e.g. "3.2", "13.43", "3.2.1"). Requires at
# least one dot -- real clause numbers in these bylaws are always
# multi-segment (X.Y or X.Y.Z). A bare single integer ("185", "1") is
# almost always a table value or measurement, not a section number, and
# was confirmed misfiring on real spec-table rows in 0249-works-and-
# services.pdf ("185 – 300 m", "1 in 100 yr" both became bogus headers).
NUMBERED_HEADER_RE = re.compile(r"^(\d+(?:\.\d+)+)\s+(.*)$")

# A decimal measurement ("10.0 m", "4.5 m (14.8 ft)", "700 m2", "50%")
# has the exact same digit.digit shape as a real clause number ("3.2"),
# so NUMBERED_HEADER_RE alone can't tell them apart. Confirmed on real
# data: zoning setback/dimension tables throughout the corpus (Part 14's
# P2 zone regulations among them) were getting fragmented into one tiny
# chunk per measurement ("10.0 m (32.8 ft)" as its own header with no
# body), destroying the semantic content of what should have stayed one
# cohesive block of siting/development regulations. The distinguishing
# signal is what follows the number: a real header is followed by words
# ("Purpose", "Setbacks"); a measurement is followed by a unit.
UNIT_REMAINDER_RE = re.compile(
    r"^(m|ft|m2|ft2|ha|km|mm|cm|%|\$)\b", re.IGNORECASE
)

# Some PDFs (confirmed on 0151-good-neighbour-consolidated.pdf) put a
# clause number alone on its own line, with the title on the NEXT line
# -- e.g. "7.1" then "General Prohibitions" as two separate lines,
# rather than "7.1 General Prohibitions" combined like the Zoning Bylaw
# and Works and Services use. Without handling this, every clause in an
# affected document falls through as body text under whatever generic
# header came before it (confirmed: all of 0151's real "Noise
# Regulations" content was landing under the boilerplate header
# "CONSOLIDATED FOR CONVENIENCE TO INCLUDE", which carries none of the
# topical signal a real header like "7.2 Specific Prohibitions" would
# give the embedding). Requires at least one decimal segment, same
# safety reasoning as NUMBERED_HEADER_RE -- a bare single integer like
# "47" is far more likely to be a stray page number than a real clause
# marker split across lines.
BARE_NUMBER_RE = re.compile(r"^(\d+(?:\.\d+)+)\.?$")


def is_toc_page(text: str) -> bool:
    """A page is a table of contents if a large fraction of its lines
    end in dot-leaders + a page number."""
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) < 4:
        return False
    toc_lines = sum(1 for l in lines if TOC_LINE_RE.search(l))
    return toc_lines / len(lines) > 0.4


def strip_nav_boilerplate(text: str) -> str:
    lines = text.split("\n")
    kept = [l for l in lines if not any(p.match(l.strip()) for p in NAV_PATTERNS)]
    return "\n".join(kept)


def detect_running_footer(pages: list[str], min_page_count: int = 2) -> str | None:
    """If the same short line appears as the last non-empty line on most
    pages, treat it as a running footer and return it for stripping.
    Returns None if there aren't enough pages to detect reliably, or if
    no consistent footer is found."""
    if len(pages) < min_page_count:
        return None

    last_lines = []
    for page_text in pages:
        lines = [l.strip() for l in page_text.split("\n") if l.strip()]
        if lines:
            last_lines.append(lines[-1])

    if not last_lines:
        return None

    counts: dict[str, int] = {}
    for line in last_lines:
        if 2 <= len(line) <= 60:  # plausible footer length
            counts[line] = counts.get(line, 0) + 1

    if not counts:
        return None

    candidate, count = max(counts.items(), key=lambda kv: kv[1])
    if count / len(pages) >= 0.6:
        return candidate
    return None


def extract_header_label(line: str) -> tuple[str, str]:
    """Given a line that looks like a numbered clause header, return
    (short_label, remaining_body_text). Long verbose headers get
    truncated to just the number, with the rest flowed into body text
    instead of becoming an unwieldy section title."""
    match = NUMBERED_HEADER_RE.match(line.strip())
    if not match:
        return line.strip(), ""
    number, rest = match.groups()
    if len(rest) > 50:
        return number, rest
    return f"{number} {rest}".strip(), ""


def is_real_allcaps_header(line: str) -> bool:
    """True if this line is a genuine ALL-CAPS section header rather than
    a short drawing-label abbreviation. Multi-word ALL-CAPS phrases
    ("GENERAL PROVISIONS") are almost always real headers regardless of
    length. A single unspaced token needs to be at least 5 characters --
    confirmed on real content that 3-letter tokens like "CWK" (a
    recurring drawing-caption abbreviation in 0249-works-and-
    services.pdf) were otherwise being read as section headers on every
    standard-detail-drawing page."""
    if not ALLCAPS_HEADER_RE.match(line) or line.endswith("."):
        return False
    if " " in line:
        return True
    return len(line) >= 5


def split_into_sections(text: str) -> list[dict]:
    """Split a document's full text into (header, body) sections.
    Consecutive NUMBERED header-triggering lines with no body text
    between them are each kept as their own section marker, not silently
    dropped -- a real bug found in KelownaBot where e.g. a numbered list
    with no prose in between lost every entry but the first.

    Consecutive ALL-CAPS header lines are handled differently: they're
    merged into a single header instead. A long title that PDF text
    extraction wraps across two physical lines (e.g. "DESIGN AND
    CONSTRUCTION STANDARDS FOR WORKS AND" / "SERVICES") would otherwise
    each independently trigger the header rule and get split into one
    real section plus one bogus empty one -- confirmed on a real chunk
    from 0249-works-and-services.pdf.

    A bare clause number sitting alone on its own line (e.g. "7.1" with
    "General Prohibitions" on the next line) is looked ahead and merged
    into one header line before the usual checks run -- confirmed
    necessary on 0151-good-neighbour-consolidated.pdf, see
    BARE_NUMBER_RE's comment for why."""
    lines = text.split("\n")
    sections: list[dict] = []
    current_header = "Preamble"
    current_header_type = "preamble"  # "preamble" | "allcaps" | "numbered"
    current_body: list[str] = []

    def flush():
        body_text = "\n".join(current_body).strip()
        if body_text or current_header != "Preamble":
            sections.append({"header": current_header, "body": body_text})

    i = 0
    n = len(lines)
    while i < n:
        raw_line = lines[i]
        line = raw_line.strip()

        if not line:
            current_body.append("")
            i += 1
            continue

        # Look ahead: a bare clause number alone on this line, with a
        # real title on the next line, gets merged into one combined
        # line before the normal header checks run.
        bare_match = BARE_NUMBER_RE.match(line)
        if bare_match and i + 1 < n and lines[i + 1].strip():
            next_line = lines[i + 1].strip()
            combined = f"{line} {next_line}"
            combined_match = NUMBERED_HEADER_RE.match(combined)
            if (
                combined_match
                and len(combined_match.group(2)) < 80
                and not UNIT_REMAINDER_RE.match(combined_match.group(2).strip())
            ):
                line = combined
                i += 1  # consume the title line too, it's part of this header now

        is_allcaps_header = is_real_allcaps_header(line)
        numbered_match = NUMBERED_HEADER_RE.match(line)
        is_numbered_header = (
            bool(numbered_match)
            and len(numbered_match.group(2)) < 80
            and not UNIT_REMAINDER_RE.match(numbered_match.group(2).strip())
        )

        if is_allcaps_header:
            if current_header_type == "allcaps" and not current_body:
                # continuation of a wrapped title -- merge, don't flush
                current_header = f"{current_header} {line}"
            else:
                flush()
                current_header = line
                current_header_type = "allcaps"
                current_body = []
        elif is_numbered_header:
            flush()
            label, remainder = extract_header_label(line)
            current_header = label
            current_header_type = "numbered"
            current_body = [remainder] if remainder else []
        else:
            current_body.append(line)

        i += 1

    flush()
    return sections


def chunk_section(header: str, body: str, source_file: str, page_hint: int) -> list[dict]:
    """Split a section's body into chunks no larger than MAX_CHUNK_CHARS,
    breaking on paragraph boundaries where possible. Very short sections
    (below MIN_CHUNK_CHARS) are still kept -- short standalone bylaws
    shouldn't lose real content just for being brief."""
    body = body.strip()
    if not body:
        return [{
            "header": header,
            "text": header,
            "source_file": source_file,
            "page": page_hint,
        }]

    if len(body) <= MAX_CHUNK_CHARS:
        return [{
            "header": header,
            "text": f"{header}\n{body}",
            "source_file": source_file,
            "page": page_hint,
        }]

    paragraphs = [p for p in body.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 > MAX_CHUNK_CHARS and current:
            chunks.append(current.strip())
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current.strip():
        chunks.append(current.strip())

    return [
        {
            "header": header,
            "text": f"{header}\n{c}",
            "source_file": source_file,
            "page": page_hint,
        }
        for c in chunks
    ]


def derive_doc_title(filename: str) -> str:
    """Turn a filename like '0086-building-regulations.pdf' or
    'part-5-establishment-of-zones.pdf' into a readable title. Not meant
    to be perfect -- just good enough for citations, refined by hand
    later the same way KamloopsBot's bylaw_urls.json was."""
    name = filename.rsplit(".", 1)[0]
    name = re.sub(r"^b?0*(\d{2,4})-", "", name, flags=re.IGNORECASE)  # strip leading bylaw number
    name = name.replace("_", " ").replace("-", " ")
    return name.strip().title()


def load_source_urls() -> dict:
    if os.path.isfile(SOURCE_URLS_FILE):
        with open(SOURCE_URLS_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def parse_pdf(filepath: str, source_urls: dict) -> list[dict]:
    filename = os.path.basename(filepath)
    doc_title = derive_doc_title(filename)
    source_url = source_urls.get(filename, "")

    doc = fitz.open(filepath)
    page_texts = []
    for page in doc:
        text = page.get_text()
        if not is_toc_page(text):
            page_texts.append(text)
        else:
            page_texts.append("")  # keep page indices aligned, but drop TOC content
    doc.close()

    footer = detect_running_footer([p for p in page_texts if p])
    if footer:
        page_texts = [p.replace(footer, "") for p in page_texts]

    full_text = "\n".join(page_texts)
    full_text = strip_nav_boilerplate(full_text)

    sections = split_into_sections(full_text)

    all_chunks = []
    for section in sections:
        chunks = chunk_section(section["header"], section["body"], filename, page_hint=0)
        for chunk in chunks:
            chunk["doc_title"] = doc_title
            chunk["source_url"] = source_url
            all_chunks.append(chunk)

    return all_chunks


def main():
    if not os.path.isdir(DOCS_DIR):
        print(f"No docs/ directory found at {DOCS_DIR}")
        return

    source_urls = load_source_urls()
    if not source_urls:
        print(f"WARNING: no source_urls.json found at {SOURCE_URLS_FILE} -- chunks will have empty source_url. Run scraper.py first.")

    pdf_files = sorted(f for f in os.listdir(DOCS_DIR) if f.lower().endswith(".pdf"))
    print(f"Found {len(pdf_files)} PDFs in docs/")

    all_chunks = []
    errors = []
    for filename in pdf_files:
        filepath = os.path.join(DOCS_DIR, filename)
        try:
            chunks = parse_pdf(filepath, source_urls)
            all_chunks.extend(chunks)
            print(f"  {filename}: {len(chunks)} chunks")
        except Exception as e:
            errors.append((filename, str(e)))
            print(f"  {filename}: ERROR ({e})")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"\nDone. {len(pdf_files)} PDFs processed, {len(all_chunks)} total chunks, {len(errors)} errors.")
    if errors:
        print("Errors:")
        for filename, err in errors:
            print(f"  {filename}: {err}")
    print(f"Written to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()