"""Ingest UT Zappos50K into the SQLite attribute store.

The dataset splits its information across two places:

* ``meta-data.csv`` keys attributes by ``CID`` (``<product>-<colour>``);
* the image directory tree encodes ``Category/SubCategory/Brand/`` and names
  files ``<product>.<colour>.jpg``. Brand exists *only* in the path.

So the tree is the spine of the ingest and the CSV is joined onto it. Images
whose CID has no CSV row are kept (they still have a path-derived category,
sub-category and brand) and flagged ``has_metadata = 0``.

Usage::

    uv run python -m shoesearch.catalogue.ingest
    uv run python -m shoesearch.catalogue.ingest --limit 500 --db data/sample.sqlite

Licence: UT Zappos50K is academic, non-commercial use only (D14).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import sqlite3
import sys
import urllib.parse
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from shoesearch.catalogue.db import (
    MULTI_VALUED,
    apply_schema,
    open_catalogue,
    set_meta,
    split_values,
)
from shoesearch.config import Config, load_config

#: CSV column -> items column.
ATTRIBUTE_COLUMNS = {
    "HeelHeight": "heel_height",
    "Insole": "insole",
    "Closure": "closure",
    "Gender": "gender",
    "Material": "material",
    "ToeStyle": "toe_style",
}

IMAGE_SUFFIX = ".jpg"


@dataclass(frozen=True)
class Item:
    item_id: str
    cid: str
    product_id: str
    colour_id: str | None
    image_path: str
    category: str
    sub_category: str
    brand: str
    gender: str | None = None
    heel_height: str | None = None
    insole: str | None = None
    closure: str | None = None
    material: str | None = None
    toe_style: str | None = None
    has_metadata: int = 0


@dataclass(frozen=True)
class IngestReport:
    images_found: int
    metadata_rows: int
    items_written: int
    facets_written: int
    without_metadata: int
    duplicate_cids: int

    def summary(self) -> str:
        return (
            f"{self.items_written} items written "
            f"({self.images_found} images, {self.metadata_rows} metadata rows); "
            f"{self.facets_written} facet values; "
            f"{self.without_metadata} images without a metadata row; "
            f"{self.duplicate_cids} CIDs shared by more than one image"
        )


def cid_from_filename(name: str) -> tuple[str, str, str | None]:
    """``7965307.5291.jpg`` -> ``('7965307-5291', '7965307', '5291')``.

    The CSV writes the same key with a hyphen, so the two must be reconciled
    before they will join.
    """
    stem = name[: -len(IMAGE_SUFFIX)] if name.endswith(IMAGE_SUFFIX) else name
    product, _, colour = stem.partition(".")
    cid = f"{product}-{colour}" if colour else product
    return cid, product, (colour or None)


def read_metadata(csv_path: Path) -> dict[str, dict[str, str]]:
    """Load ``meta-data.csv`` keyed by CID."""
    with csv_path.open(newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        missing = {"CID", *ATTRIBUTE_COLUMNS} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
        return {row["CID"].strip(): row for row in reader if row.get("CID", "").strip()}


def iter_images(image_root: Path) -> Iterator[Path]:
    """Images in a stable order, so item ids are deterministic across runs."""
    yield from sorted(image_root.rglob(f"*{IMAGE_SUFFIX}"))


def build_items(
    image_root: Path,
    metadata: dict[str, dict[str, str]],
    limit: int | None = None,
) -> tuple[list[Item], int]:
    """Join the image tree to the metadata. Returns the items and a dupe count."""
    paths = list(iter_images(image_root))
    if limit is not None:
        paths = paths[:limit]

    cid_counts = Counter(cid_from_filename(p.name)[0] for p in paths)
    seen: Counter[str] = Counter()
    items: list[Item] = []

    for path in paths:
        relative = path.relative_to(image_root)
        parts = relative.parts
        if len(parts) < 4:
            # Not Category/SubCategory/Brand/file.jpg; skip rather than guess.
            continue
        category, sub_category, brand = parts[0], parts[1], _unquote_path_part(parts[2])
        cid, product_id, colour_id = cid_from_filename(path.name)

        # A CID shared by several images gets a stable, suffixed item id.
        seen[cid] += 1
        item_id = cid if cid_counts[cid] == 1 else f"{cid}~{seen[cid]}"

        row = metadata.get(cid)
        attributes = {
            column: _clean(row.get(source)) if row else None
            for source, column in ATTRIBUTE_COLUMNS.items()
        }
        items.append(
            Item(
                item_id=item_id,
                cid=cid,
                product_id=product_id,
                colour_id=colour_id,
                image_path=relative.as_posix(),
                category=category,
                sub_category=sub_category,
                brand=brand,
                has_metadata=int(row is not None),
                **attributes,
            )
        )

    duplicate_cids = sum(1 for count in cid_counts.values() if count > 1)
    return items, duplicate_cids


def _unquote_path_part(value: str) -> str:
    """Undo the percent-encoding UT Zappos50K uses in directory names.

    Brand lives only in the image path, and a directory cannot hold a literal
    dot at the end on every filesystem, so the dataset writes "Aquatalia by
    Marvin K%2E". Read raw, that reaches the results grid and anything the
    assistant says out loud. Five of 686 brands are affected: "L.A.M.B%2E",
    "T.U.K%2E", "Neil M%2E", "W.A.G%2E" and Aquatalia.
    """
    return urllib.parse.unquote(value)


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def write_items(connection: sqlite3.Connection, items: Iterable[Item]) -> tuple[int, int]:
    """Replace the catalogue contents with ``items``. Returns (items, facets)."""
    connection.execute("DELETE FROM item_facets")
    connection.execute("DELETE FROM items")

    columns = [f.name for f in Item.__dataclass_fields__.values()]  # type: ignore[attr-defined]
    placeholders = ", ".join(f":{name}" for name in columns)
    insert = f"INSERT INTO items ({', '.join(columns)}) VALUES ({placeholders})"

    item_count = 0
    facet_rows: list[tuple[str, str, str]] = []
    for item in items:
        connection.execute(insert, asdict(item))
        item_count += 1
        for facet in MULTI_VALUED:
            for value in split_values(getattr(item, facet)):
                facet_rows.append((item.item_id, facet, value))

    connection.executemany(
        "INSERT OR IGNORE INTO item_facets (item_id, facet, value) VALUES (?, ?, ?)",
        facet_rows,
    )
    return item_count, len(facet_rows)


def ingest(
    image_root: Path,
    csv_path: Path,
    db_path: Path,
    limit: int | None = None,
    source_archive: Path | None = None,
) -> IngestReport:
    metadata = read_metadata(csv_path)
    items, duplicate_cids = build_items(image_root, metadata, limit=limit)

    with open_catalogue(db_path) as connection:
        apply_schema(connection)
        item_count, facet_count = write_items(connection, items)

        set_meta(connection, "dataset", "UT Zappos50K")
        set_meta(connection, "dataset_licence", "academic, non-commercial use only (D14)")
        set_meta(connection, "image_root", str(image_root))
        set_meta(connection, "ingested_at", dt.datetime.now(dt.UTC).isoformat(timespec="seconds"))
        set_meta(connection, "item_count", str(item_count))
        if limit is not None:
            set_meta(connection, "limit", str(limit))
        if source_archive is not None and source_archive.exists():
            set_meta(connection, "source_archive", source_archive.name)
            set_meta(connection, "source_archive_sha256", sha256_of(source_archive))
        connection.commit()

    return IngestReport(
        images_found=len(items),
        metadata_rows=len(metadata),
        items_written=item_count,
        facets_written=facet_count,
        without_metadata=sum(1 for item in items if not item.has_metadata),
        duplicate_cids=duplicate_cids,
    )


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def default_paths(config: Config) -> tuple[Path, Path, Path]:
    extracted = config.paths.raw_dir / "utzap50k" / "extracted"
    image_root = extracted / "ut-zap50k-images-square"
    csv_path = extracted / "ut-zap50k-data" / "meta-data.csv"
    archive = config.paths.raw_dir / "utzap50k" / config.catalogue.images_archive
    return image_root, csv_path, archive


def main(argv: list[str] | None = None) -> int:
    config = load_config()
    image_root, csv_path, archive = default_paths(config)

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--image-root", type=Path, default=image_root)
    parser.add_argument("--csv", type=Path, default=csv_path)
    parser.add_argument("--db", type=Path, default=config.paths.db_path)
    parser.add_argument("--limit", type=int, default=None, help="ingest only the first N images")
    args = parser.parse_args(argv)

    for path in (args.image_root, args.csv):
        if not path.exists():
            parser.error(f"{path} does not exist. Download and extract the dataset first.")

    report = ingest(args.image_root, args.csv, args.db, limit=args.limit, source_archive=archive)
    print(report.summary())
    print(f"database: {args.db}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
