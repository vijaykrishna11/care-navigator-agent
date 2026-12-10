#!/usr/bin/env python3
"""Fetch the real NUCC taxonomy and NPPES provider data.

Neither file ships in this repo: the NUCC code set is a small CSV that changes
twice a year, and the NPPES full extract is several gigabytes. This script
fetches the taxonomy and explains how to get the NPPES subset you actually
want, which is almost never the full file.

Run with no arguments to fetch the taxonomy only:
    python scripts/download_data.py

The service works without either -- see `scripts/seed_db.py` for the synthetic
fixture corpus.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# The NUCC publishes a versioned CSV. The version in the filename changes each
# release, so this is a starting point to confirm rather than a stable URL.
NUCC_PAGE = "https://nucc.org/index.php/code-sets-mainmenu-41/provider-taxonomy-mainmenu-40/csv-mainmenu-57"

NPPES_NOTES = """
NPPES provider data
-------------------
The full monthly extract is ~8 GB zipped and is almost certainly not what you
want for a portfolio deployment.

Two better options:

1. NPPES API (no download, rate-limited, good for a few thousand records):
       https://npiregistry.cms.hhs.gov/api/?version=2.1&state=CA&postal_code=908*
   Page through it and write the results via care_navigator.db.ProviderStore.

2. The monthly full replacement file, filtered on import:
       https://download.cms.gov/nppes/NPI_Files.html
   Stream the CSV and keep only the taxonomies and ZIP prefixes you serve.
   Filtering on read keeps peak memory flat regardless of file size.

Either way, set geocode_precision honestly: 'rooftop' only when you have a real
geocode, 'zip_centroid' otherwise. The UI distinguishes them and the distance
disclaimer depends on it.
"""


def fetch_taxonomy(url: str | None) -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / "nucc_taxonomy.csv"

    if url is None:
        print("No --taxonomy-url given.")
        print(f"Find the current CSV link here, then re-run with it:\n  {NUCC_PAGE}")
        return 1

    print(f"downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            target.write_bytes(response.read())
    except Exception as exc:
        print(f"download failed: {exc}", file=sys.stderr)
        return 1

    lines = target.read_text(encoding="utf-8-sig").count("\n")
    print(f"wrote {target} ({lines} lines)")
    print("Set NUCC_TAXONOMY_CSV=data/nucc_taxonomy.csv to use it.")
    print("Note: codes outside the curated seed set carry no lay aliases, so they")
    print("are findable by clinical name but not by everyday phrasing.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--taxonomy-url", default=None, help="Direct URL to the NUCC taxonomy CSV")
    parser.add_argument("--nppes-notes", action="store_true", help="Print NPPES acquisition notes")
    args = parser.parse_args()

    if args.nppes_notes:
        print(NPPES_NOTES)
        return 0

    return fetch_taxonomy(args.taxonomy_url)


if __name__ == "__main__":
    raise SystemExit(main())
