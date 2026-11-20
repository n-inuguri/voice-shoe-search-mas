"""Ingest tests.

The fixture is synthetic but reproduces the quirks that actually bite in
UT Zappos50K: the CID punctuation mismatch between CSV and filename, brand
living only in the path, semicolon-separated multi-value attributes, empty
cells, and a CID shared by two images.
"""

from pathlib import Path

import pytest

from shoesearch.catalogue.db import open_catalogue, split_values
from shoesearch.catalogue.ingest import (
    build_items,
    cid_from_filename,
    ingest,
    read_metadata,
)

CSV = """CID,Category,SubCategory,HeelHeight,Insole,Closure,Gender,Material,ToeStyle
111-22,Shoes,Oxfords,,Leather;Padded,Lace up,Men,Leather,Capped Toe;Round Toe
333-44,Boots,Ankle,Flat,,Zipper,Women,Suede,Round Toe
555-66,Sandals,Flat,,Padded,Slip-On,Girls,Synthetic,Open Toe
"""

# (relative path, CID in the CSV or None)
IMAGES = [
    "Shoes/Oxfords/A. Testoni/111.22.jpg",
    "Boots/Ankle/Frye/333.44.jpg",
    "Sandals/Flat/Nike/555.66.jpg",
    "Slippers/Boot/Acorn/999.88.jpg",  # no metadata row
    "Shoes/Loafers/Frye/333.44.jpg",  # same CID as the Boots image
]


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, Path]:
    image_root = tmp_path / "images"
    for relative in IMAGES:
        path = image_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not-a-real-jpeg")
    csv_path = tmp_path / "meta-data.csv"
    csv_path.write_text(CSV)
    return image_root, csv_path


def test_cid_from_filename_reconciles_the_punctuation() -> None:
    assert cid_from_filename("7965307.5291.jpg") == ("7965307-5291", "7965307", "5291")


def test_cid_from_filename_without_a_colour_id() -> None:
    assert cid_from_filename("7965307.jpg") == ("7965307", "7965307", None)


def test_split_values_explodes_and_dedupes() -> None:
    assert split_values("Leather;Padded") == ["Leather", "Padded"]
    assert split_values("Leather; Leather ;Padded") == ["Leather", "Padded"]
    assert split_values("") == []
    assert split_values(None) == []


def test_metadata_join_covers_every_image(dataset: tuple[Path, Path]) -> None:
    image_root, csv_path = dataset
    items, duplicate_cids = build_items(image_root, read_metadata(csv_path))

    assert len(items) == len(IMAGES)
    assert duplicate_cids == 1
    by_path = {item.image_path: item for item in items}

    oxford = by_path["Shoes/Oxfords/A. Testoni/111.22.jpg"]
    assert oxford.cid == "111-22"
    assert oxford.has_metadata == 1
    assert oxford.material == "Leather"
    assert oxford.gender == "Men"


def test_brand_and_category_come_from_the_path(dataset: tuple[Path, Path]) -> None:
    image_root, csv_path = dataset
    items = {i.image_path: i for i in build_items(image_root, read_metadata(csv_path))[0]}
    boot = items["Boots/Ankle/Frye/333.44.jpg"]
    assert (boot.category, boot.sub_category, boot.brand) == ("Boots", "Ankle", "Frye")


def test_images_without_metadata_are_kept_and_flagged(dataset: tuple[Path, Path]) -> None:
    image_root, csv_path = dataset
    items = {i.image_path: i for i in build_items(image_root, read_metadata(csv_path))[0]}
    orphan = items["Slippers/Boot/Acorn/999.88.jpg"]
    assert orphan.has_metadata == 0
    assert orphan.brand == "Acorn"  # the path still tells us this much
    assert orphan.material is None


def test_empty_cells_become_null_not_empty_string(dataset: tuple[Path, Path]) -> None:
    image_root, csv_path = dataset
    items = {i.image_path: i for i in build_items(image_root, read_metadata(csv_path))[0]}
    assert items["Shoes/Oxfords/A. Testoni/111.22.jpg"].heel_height is None
    assert items["Boots/Ankle/Frye/333.44.jpg"].insole is None


def test_shared_cids_get_distinct_item_ids(dataset: tuple[Path, Path]) -> None:
    image_root, csv_path = dataset
    items, _ = build_items(image_root, read_metadata(csv_path))
    ids = [i.item_id for i in items if i.cid == "333-44"]
    assert len(ids) == 2
    assert len(set(ids)) == 2
    assert all(i.startswith("333-44") for i in ids)


def test_item_ids_are_stable_across_runs(dataset: tuple[Path, Path]) -> None:
    image_root, csv_path = dataset
    metadata = read_metadata(csv_path)
    first = {i.image_path: i.item_id for i in build_items(image_root, metadata)[0]}
    second = {i.image_path: i.item_id for i in build_items(image_root, metadata)[0]}
    assert first == second


def test_read_metadata_rejects_a_csv_with_missing_columns(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("CID,Category\n1-2,Shoes\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_metadata(bad)


def test_limit_truncates_deterministically(dataset: tuple[Path, Path]) -> None:
    image_root, csv_path = dataset
    metadata = read_metadata(csv_path)
    items, _ = build_items(image_root, metadata, limit=2)
    assert len(items) == 2
    assert [i.image_path for i in items] == sorted(IMAGES)[:2]


def test_ingest_writes_items_and_facets(dataset: tuple[Path, Path], tmp_path: Path) -> None:
    image_root, csv_path = dataset
    db_path = tmp_path / "catalogue.sqlite"
    report = ingest(image_root, csv_path, db_path)

    assert report.items_written == len(IMAGES)
    assert report.without_metadata == 1

    with open_catalogue(db_path, read_only=True) as connection:
        count = connection.execute("SELECT COUNT(*) AS n FROM items").fetchone()["n"]
        assert count == len(IMAGES)

        facets = connection.execute(
            "SELECT facet, value FROM item_facets WHERE item_id = '111-22' ORDER BY facet, value"
        ).fetchall()
        assert ("closure", "Lace up") in [(r["facet"], r["value"]) for r in facets]
        assert ("toe_style", "Capped Toe") in [(r["facet"], r["value"]) for r in facets]
        assert ("toe_style", "Round Toe") in [(r["facet"], r["value"]) for r in facets]

        meta = dict(
            connection.execute("SELECT key, value FROM ingest_meta").fetchall()  # type: ignore[arg-type]
        )
        assert meta["dataset"] == "UT Zappos50K"
        assert "non-commercial" in meta["dataset_licence"]


def test_ingest_is_idempotent(dataset: tuple[Path, Path], tmp_path: Path) -> None:
    image_root, csv_path = dataset
    db_path = tmp_path / "catalogue.sqlite"
    first = ingest(image_root, csv_path, db_path)
    second = ingest(image_root, csv_path, db_path)
    assert first == second

    with open_catalogue(db_path, read_only=True) as connection:
        assert connection.execute("SELECT COUNT(*) AS n FROM items").fetchone()["n"] == len(IMAGES)


def test_facets_are_removed_with_their_item(dataset: tuple[Path, Path], tmp_path: Path) -> None:
    """A re-ingest must not leave orphaned facet rows behind."""
    image_root, csv_path = dataset
    db_path = tmp_path / "catalogue.sqlite"
    ingest(image_root, csv_path, db_path)
    ingest(image_root, csv_path, db_path)

    with open_catalogue(db_path, read_only=True) as connection:
        orphans = connection.execute(
            "SELECT COUNT(*) AS n FROM item_facets f "
            "LEFT JOIN items i ON i.item_id = f.item_id WHERE i.item_id IS NULL"
        ).fetchone()["n"]
        assert orphans == 0


# --- the V0 slot vocabulary, read back out of the ingested catalogue --------


def test_vocabulary_from_catalogue_uses_exploded_facets(dataset: tuple[Path, Path]) -> None:
    """Raw Material holds semicolon-separated lists; the facet table holds values.

    Matching "capped toe" against the raw string "Capped Toe;Round Toe" would
    fail, which on the real catalogue would miss most of the shoes.
    """
    import dataclasses

    from shoesearch.agents.v0_pipeline import Vocabulary
    from shoesearch.config import Config

    image_root, csv_path = dataset
    db_path = csv_path.parent / "catalogue.sqlite"
    ingest(image_root, csv_path, db_path)

    config = Config(paths=dataclasses.replace(Config().paths, db_path=db_path))
    vocabulary = Vocabulary.from_catalogue(config)

    assert vocabulary.categories == {"shoes": "Shoes", "boots": "Boots", "sandals": "Sandals"} | {
        "slippers": "Slippers"
    }
    assert vocabulary.sub_categories["oxfords"] == "Oxfords"
    assert vocabulary.genders["women"] == "Women"
    # Brand lives only in the directory path.
    assert vocabulary.brands["frye"] == "Frye"
    # Exploded, not the raw "Leather;Padded" string.
    assert set(vocabulary.materials) == {"leather", "suede", "synthetic"}
    # Keys are folded by ``slot_key``, the *same* function the shopper's words
    # go through, so "Slip-On" is stored as "slip on" and a hyphen can no
    # longer make a value unmatchable. The catalogue spelling is still what
    # comes back out.
    assert set(vocabulary.closures) == {"lace up", "zipper", "slip on"}
    assert vocabulary.closures["slip on"] == "Slip-On"
