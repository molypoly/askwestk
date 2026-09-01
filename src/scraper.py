"""
scraper.py — WestKelownaBot

Fetches West Kelowna's bylaw listing pages and downloads every linked PDF
into docs/. Unlike KamloopsBot (CivicWeb portal, blocked by robots.txt,
manual download only), West Kelowna hosts bylaws as plain, directly-linkable
PDFs on two domains, so a real automated scraper works here.

Source pages:
  - Alphabetical bylaw listing (most standalone bylaws)
  - Zoning Bylaw page (Parts 1-15, pre-split)
  - Official Community Plan page (Sections 1-5, Schedules 1-8, area plans)

Run: python3 scraper.py
"""

import os
import re
import time
import json
import hashlib
import requests
from urllib.parse import urljoin

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")
HASH_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "scrape_hashes.json")
SOURCE_URLS_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "source_urls.json")

BASE_URL = "https://www.westkelownacity.ca"

HEADERS = {
    "User-Agent": "WestKelownaBot/1.0 (+https://digitizeokanagan.com; independent civic-info project by Digitize Okanagan)"
}

LISTING_PAGES = [
    "https://www.westkelownacity.ca/city-hall/bylaws/alphabetical-listing/",
    "https://www.westkelownacity.ca/city-hall/bylaws/zoning-bylaw/",
    "https://www.westkelownacity.ca/city-hall/bylaws/official-community-plan/",
]

# Substrings that, if found anywhere in a PDF URL or its link text, mean
# "skip this one" — full/duplicate documents, maps-only schedules, table of
# contents, and known-repealed historical plans (mirrors the dedup pattern
# already found and fixed in KamloopsBot's Zoning Bylaw wrapper files).
SKIP_IF_CONTAINS = [
    "table-of-contents",
    "b0320-zoning-bylaw.pdf",       # full single-file Zoning Bylaw — superseded by the 15 Part PDFs
    "b0320-zoning-bylaw-consolidated.pdf",  # same, alt path seen on alphabetical listing
    "schedule-1", "schedule-2", "schedule-3", "schedule-4",
    "schedule-5", "schedule-6", "schedule-7", "schedule-8",  # OCP schedules are maps, low RAG value
    "broadview-neighbourhood-plan",          # repealed 2017
    "shannon-lake-west",                     # repealed 2017
    "s-mt-bouchierie",                       # South Mount Boucherie, repealed 2023
    "westlake-cdp",                          # repealed 2017
    "westbank-town-centre-strategic-plan",   # repealed 2017
    "phase-1-upper-glenrosa-area-plan_appendices",  # maps/figures appendix, confirmed via spot_check.py -- mostly legend labels and figure captions, not prose

]

PDF_LINK_RE = re.compile(r'href="([^"]+\.pdf)"', re.IGNORECASE)


def fetch_page(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.text


def extract_pdf_links(html: str) -> list[str]:
    raw_links = PDF_LINK_RE.findall(html)
    # West Kelowna's site mixes relative links (e.g. /media/hash/slug.pdf,
    # served off westkelownacity.ca itself) with links already absolute
    # (media-003-ca.cdn.govstack.com) -- urljoin leaves an already-absolute
    # URL untouched and resolves a relative one against BASE_URL, so both
    # cases come out correct without needing separate handling.
    resolved = [urljoin(BASE_URL, link) for link in raw_links]
    # de-dupe while preserving order
    seen = set()
    out = []
    for link in resolved:
        if link not in seen:
            seen.add(link)
            out.append(link)
    return out


def should_skip(url: str) -> bool:
    lower = url.lower()
    return any(marker in lower for marker in SKIP_IF_CONTAINS)


def filename_for(url: str) -> str:
    # Both URL patterns end in /<hash>/<slug>.pdf — use the slug, since it's
    # human-readable and already unique per document.
    slug = url.rstrip("/").split("/")[-1]
    return slug


def download_pdf(url: str, dest_path: str) -> bool:
    try:
        resp = requests.get(url, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        with open(dest_path, "wb") as f:
            f.write(resp.content)
        return True
    except requests.RequestException as e:
        print(f"  FAILED: {url} ({e})")
        return False


def main():
    os.makedirs(DOCS_DIR, exist_ok=True)

    all_links: list[str] = []
    for page_url in LISTING_PAGES:
        print(f"Fetching listing page: {page_url}")
        try:
            html = fetch_page(page_url)
        except requests.RequestException as e:
            print(f"  FAILED to fetch page: {e}")
            continue
        links = extract_pdf_links(html)
        print(f"  Found {len(links)} PDF links")
        all_links.extend(links)
        time.sleep(1)  # polite delay between listing-page requests

    # de-dupe across all three pages combined
    unique_links = list(dict.fromkeys(all_links))
    print(f"\n{len(unique_links)} unique PDF links found across all listing pages")

    downloaded, skipped, failed = 0, 0, 0
    source_urls: dict[str, str] = {}
    for url in unique_links:
        if should_skip(url):
            skipped += 1
            continue

        filename = filename_for(url)
        dest_path = os.path.join(DOCS_DIR, filename)

        # Recorded regardless of whether this file is new or already on
        # disk, so a rerun with zero new downloads still fully rebuilds
        # an accurate, complete mapping -- not just an incremental patch.
        source_urls[filename] = url

        if os.path.exists(dest_path):
            continue  # already have it, incremental runs won't re-download

        print(f"Downloading: {filename}")
        if download_pdf(url, dest_path):
            downloaded += 1
        else:
            failed += 1
        time.sleep(0.5)  # polite delay between PDF downloads

    os.makedirs(os.path.dirname(SOURCE_URLS_FILE), exist_ok=True)
    with open(SOURCE_URLS_FILE, "w", encoding="utf-8") as f:
        json.dump(source_urls, f, ensure_ascii=False, indent=2, sort_keys=True)
    print(f"\nWrote {len(source_urls)} filename→URL mappings to {SOURCE_URLS_FILE}")

    print(f"\nDone. Downloaded: {downloaded}, Skipped (filtered): {skipped}, Failed: {failed}")
    print(f"Total PDFs now in docs/: {len([f for f in os.listdir(DOCS_DIR) if f.endswith('.pdf')])}")


if __name__ == "__main__":
    main()