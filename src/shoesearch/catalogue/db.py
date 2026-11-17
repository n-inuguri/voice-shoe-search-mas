"""SQLite attribute store: schema and connection helpers.

One row per *image*, not per product. Embeddings are per image, and a handful
of UT Zappos50K products appear under two categories, so the image is the unit
the rest of the system retrieves.

Multi-valued attributes (material, closure, insole, toe style) are stored both
as the raw semicolon-joined string on ``items`` for display, and exploded into
``item_facets`` for filtering. "Leather;Padded" is two facts, not one value.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA_VERSION = 1

#: Columns whose values are semicolon-separated lists.
MULTI_VALUED = ("insole", "closure", "material", "toe_style")

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    item_id      TEXT PRIMARY KEY,
    cid          TEXT NOT NULL,
    product_id   TEXT NOT NULL,
    colour_id    TEXT,
    image_path   TEXT NOT NULL UNIQUE,
    category     TEXT NOT NULL,
    sub_category TEXT NOT NULL,
    brand        TEXT NOT NULL,
    gender       TEXT,
    heel_height  TEXT,
    insole       TEXT,
    closure      TEXT,
    material     TEXT,
    toe_style    TEXT,
    has_metadata INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_items_category ON items(category, sub_category);
CREATE INDEX IF NOT EXISTS idx_items_brand ON items(brand);
CREATE INDEX IF NOT EXISTS idx_items_gender ON items(gender);
CREATE INDEX IF NOT EXISTS idx_items_cid ON items(cid);

CREATE TABLE IF NOT EXISTS item_facets (
    item_id TEXT NOT NULL REFERENCES items(item_id) ON DELETE CASCADE,
    facet   TEXT NOT NULL,
    value   TEXT NOT NULL,
    PRIMARY KEY (item_id, facet, value)
);

CREATE INDEX IF NOT EXISTS idx_facets_lookup ON item_facets(facet, value);

-- Provenance: what was ingested, from which archive, when. Keeps a run
-- reproducible and lets the lab notebook cite an exact catalogue.
CREATE TABLE IF NOT EXISTS ingest_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def connect(db_path: Path | str, *, read_only: bool = False) -> sqlite3.Connection:
    """Open the catalogue database with the pragmas this project relies on."""
    path = Path(db_path)
    if read_only:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    if not read_only:
        connection.execute("PRAGMA journal_mode = WAL")
    return connection


@contextmanager
def open_catalogue(db_path: Path | str, *, read_only: bool = False) -> Iterator[sqlite3.Connection]:
    connection = connect(db_path, read_only=read_only)
    try:
        yield connection
    finally:
        connection.close()


def apply_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(SCHEMA)
    connection.execute(
        "INSERT INTO ingest_meta(key, value) VALUES('schema_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(SCHEMA_VERSION),),
    )
    connection.commit()


def set_meta(connection: sqlite3.Connection, key: str, value: str) -> None:
    connection.execute(
        "INSERT INTO ingest_meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def get_meta(connection: sqlite3.Connection, key: str) -> str | None:
    row = connection.execute("SELECT value FROM ingest_meta WHERE key = ?", (key,)).fetchone()
    return None if row is None else str(row["value"])


def split_values(raw: str | None) -> list[str]:
    """Explode a semicolon-separated attribute into distinct, ordered values."""
    if not raw:
        return []
    seen: dict[str, None] = {}
    for part in raw.split(";"):
        value = part.strip()
        if value:
            seen.setdefault(value, None)
    return list(seen)
