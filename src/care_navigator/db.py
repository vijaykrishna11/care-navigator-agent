"""SQLite storage for the provider corpus.

SQLite rather than Postgres because this service is read-mostly over a corpus
that fits comfortably in a file, and a single-file database makes the repo
clone-and-run. The write path is a batch import, not concurrent traffic, which
is exactly the shape SQLite is good at. DECISIONS.md records when this stops
being true.

Distance filtering happens in SQL via a bounding box, then is refined with an
exact haversine in Python. The bounding box is the part that matters: without
it every query scans the table, and with it the index does the work.
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .schemas import PracticeLocation, Provider, ProviderHit

SCHEMA = """
CREATE TABLE IF NOT EXISTS providers (
    npi                     TEXT PRIMARY KEY,
    name                    TEXT NOT NULL,
    entity_type             TEXT NOT NULL CHECK (entity_type IN ('individual','organization')),
    primary_taxonomy        TEXT NOT NULL,
    primary_taxonomy_display TEXT NOT NULL,
    imported_at             TEXT
);

CREATE TABLE IF NOT EXISTS locations (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    npi                TEXT NOT NULL REFERENCES providers(npi) ON DELETE CASCADE,
    address_line       TEXT NOT NULL,
    city               TEXT NOT NULL,
    state              TEXT NOT NULL,
    zip_code           TEXT NOT NULL,
    phone              TEXT,
    latitude           REAL,
    longitude          REAL,
    geocode_precision  TEXT NOT NULL DEFAULT 'none'
);

CREATE INDEX IF NOT EXISTS idx_providers_taxonomy ON providers(primary_taxonomy);
CREATE INDEX IF NOT EXISTS idx_locations_npi      ON locations(npi);
CREATE INDEX IF NOT EXISTS idx_locations_zip      ON locations(zip_code);
-- The bounding-box index. Order matters: latitude first because it is the
-- more selective of the two for a region shaped like a county.
CREATE INDEX IF NOT EXISTS idx_locations_latlon   ON locations(latitude, longitude);

CREATE TABLE IF NOT EXISTS zip_centroids (
    zip_code  TEXT PRIMARY KEY,
    city      TEXT NOT NULL,
    state     TEXT NOT NULL,
    latitude  REAL NOT NULL,
    longitude REAL NOT NULL
);
"""

EARTH_RADIUS_MILES = 3958.7613


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * math.asin(math.sqrt(a))


def bounding_box(lat: float, lon: float, radius_miles: float) -> tuple[float, float, float, float]:
    """A generous lat/lon box around a point.

    Generous on purpose: the box is a cheap pre-filter, not the answer. It must
    never exclude a point the exact haversine would have kept, so the longitude
    span is widened by the latitude's cosine and clamped near the poles.
    """
    lat_delta = radius_miles / 69.0
    cos_lat = max(math.cos(math.radians(lat)), 0.01)
    lon_delta = radius_miles / (69.0 * cos_lat)
    return (lat - lat_delta, lat + lat_delta, lon - lon_delta, lon + lon_delta)


class ProviderStore:
    def __init__(self, path: str | Path = "data/providers.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- writes ------------------------------------------------------------

    def upsert_providers(self, providers: list[Provider]) -> int:
        with self.connect() as conn:
            for p in providers:
                conn.execute(
                    """INSERT INTO providers
                       (npi, name, entity_type, primary_taxonomy, primary_taxonomy_display, imported_at)
                       VALUES (?,?,?,?,?,?)
                       ON CONFLICT(npi) DO UPDATE SET
                         name=excluded.name,
                         primary_taxonomy=excluded.primary_taxonomy,
                         primary_taxonomy_display=excluded.primary_taxonomy_display,
                         imported_at=excluded.imported_at""",
                    (p.npi, p.name, p.entity_type, p.primary_taxonomy,
                     p.primary_taxonomy_display, p.imported_at),
                )
                conn.execute("DELETE FROM locations WHERE npi = ?", (p.npi,))
                for loc in p.locations:
                    conn.execute(
                        """INSERT INTO locations
                           (npi, address_line, city, state, zip_code, phone,
                            latitude, longitude, geocode_precision)
                           VALUES (?,?,?,?,?,?,?,?,?)""",
                        (p.npi, loc.address_line, loc.city, loc.state, loc.zip_code,
                         loc.phone, loc.latitude, loc.longitude, loc.geocode_precision),
                    )
        return len(providers)

    def upsert_zip_centroids(self, rows: list[tuple[str, str, str, float, float]]) -> int:
        with self.connect() as conn:
            conn.executemany(
                """INSERT INTO zip_centroids (zip_code, city, state, latitude, longitude)
                   VALUES (?,?,?,?,?)
                   ON CONFLICT(zip_code) DO UPDATE SET
                     city=excluded.city, latitude=excluded.latitude, longitude=excluded.longitude""",
                rows,
            )
        return len(rows)

    # -- reads -------------------------------------------------------------

    def resolve_location(self, zip_code: str | None, city: str | None) -> tuple[float, float, str] | None:
        """ZIP first, then city. Returns (lat, lon, precision_label)."""
        with self.connect() as conn:
            if zip_code:
                row = conn.execute(
                    "SELECT latitude, longitude FROM zip_centroids WHERE zip_code = ?",
                    (zip_code,),
                ).fetchone()
                if row:
                    return row["latitude"], row["longitude"], "zip_centroid"
            if city:
                row = conn.execute(
                    """SELECT AVG(latitude) AS lat, AVG(longitude) AS lon
                       FROM zip_centroids WHERE LOWER(city) = LOWER(?)""",
                    (city,),
                ).fetchone()
                if row and row["lat"] is not None:
                    return row["lat"], row["lon"], "city_centroid"
        return None

    def search(
        self,
        taxonomy_codes: list[str],
        latitude: float | None = None,
        longitude: float | None = None,
        radius_miles: float = 25.0,
        limit: int = 20,
        sort: str = "distance",
    ) -> list[ProviderHit]:
        if not taxonomy_codes:
            return []

        placeholders = ",".join("?" * len(taxonomy_codes))
        params: list[object] = list(taxonomy_codes)
        where = [f"p.primary_taxonomy IN ({placeholders})"]

        if latitude is not None and longitude is not None:
            lat_min, lat_max, lon_min, lon_max = bounding_box(latitude, longitude, radius_miles)
            where.append("l.latitude BETWEEN ? AND ? AND l.longitude BETWEEN ? AND ?")
            params += [lat_min, lat_max, lon_min, lon_max]

        sql = f"""
            SELECT p.npi, p.name, p.entity_type, p.primary_taxonomy,
                   p.primary_taxonomy_display, p.imported_at,
                   l.address_line, l.city, l.state, l.zip_code, l.phone,
                   l.latitude, l.longitude, l.geocode_precision
            FROM providers p
            JOIN locations l ON l.npi = p.npi
            WHERE {' AND '.join(where)}
        """

        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        # One hit per provider, attached to its nearest qualifying office --
        # never the same provider twice because they have several addresses.
        best: dict[str, tuple[float | None, sqlite3.Row]] = {}
        for row in rows:
            distance = None
            if latitude is not None and row["latitude"] is not None:
                distance = haversine_miles(latitude, longitude, row["latitude"], row["longitude"])
                if distance > radius_miles:
                    continue  # bounding box let it through; exact distance rejects it
            current = best.get(row["npi"])
            if current is None or (distance is not None and (current[0] is None or distance < current[0])):
                best[row["npi"]] = (distance, row)

        hits = [self._to_hit(row, distance) for distance, row in best.values()]

        if sort == "name":
            hits.sort(key=lambda h: h.provider.name.lower())
        else:
            hits.sort(key=lambda h: (h.distance_miles is None, h.distance_miles or 0.0))

        return hits[:limit]

    def get(self, npi: str) -> Provider | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM providers WHERE npi = ?", (npi,)).fetchone()
            if not row:
                return None
            locs = conn.execute("SELECT * FROM locations WHERE npi = ?", (npi,)).fetchall()
        return Provider(
            npi=row["npi"], name=row["name"], entity_type=row["entity_type"],
            primary_taxonomy=row["primary_taxonomy"],
            primary_taxonomy_display=row["primary_taxonomy_display"],
            imported_at=row["imported_at"],
            locations=[_loc(row) for row in locs],
        )

    def count(self) -> int:
        with self.connect() as conn:
            return conn.execute("SELECT COUNT(*) AS n FROM providers").fetchone()["n"]

    @staticmethod
    def _to_hit(row: sqlite3.Row, distance: float | None) -> ProviderHit:
        location = _loc(row)
        return ProviderHit(
            provider=Provider(
                npi=row["npi"], name=row["name"], entity_type=row["entity_type"],
                primary_taxonomy=row["primary_taxonomy"],
                primary_taxonomy_display=row["primary_taxonomy_display"],
                imported_at=row["imported_at"], locations=[location],
            ),
            nearest_location=location,
            distance_miles=round(distance, 2) if distance is not None else None,
            distance_is_approximate=row["geocode_precision"] != "rooftop",
            matched_taxonomy=row["primary_taxonomy"],
        )


def _loc(row: sqlite3.Row) -> PracticeLocation:
    return PracticeLocation(
        address_line=row["address_line"], city=row["city"], state=row["state"],
        zip_code=row["zip_code"], phone=row["phone"],
        latitude=row["latitude"], longitude=row["longitude"],
        geocode_precision=row["geocode_precision"],
    )
