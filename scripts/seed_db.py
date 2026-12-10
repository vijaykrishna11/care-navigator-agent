#!/usr/bin/env python3
"""Load the synthetic fixture corpus into SQLite. Safe to re-run."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from care_navigator.db import ProviderStore
from care_navigator.ingest.sample_data import ZIP_CENTROIDS, generate


def main(db_path: str = "data/providers.db") -> int:
    store = ProviderStore(db_path)
    store.upsert_zip_centroids(ZIP_CENTROIDS)
    providers = generate()
    store.upsert_providers(providers)
    print(f"seeded {store.count()} synthetic providers and {len(ZIP_CENTROIDS)} ZIP centroids into {db_path}")
    print("WARNING: every provider record is invented. Run scripts/download_data.py for real NPPES data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
