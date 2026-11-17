"""Encode the catalogue with each CLIP checkpoint and build FAISS indexes.

Writes, per model, into ``data/indexes/<label>/``:

* ``image_vectors.npy`` - (n, d) float32, L2-normalised, row i is ``item_ids[i]``
* ``item_ids.json``     - the row order, so vectors and the database stay aligned
* ``image.faiss``       - a flat inner-product index over the same vectors
* ``manifest.json``     - what produced them, including the encode speed

The manifest carries a fingerprint of the exact catalogue rows encoded. A
re-run with an unchanged fingerprint and model is skipped unless ``--force``,
which is the content-hash caching rule applied to the expensive artifact here.

Usage::

    uv run python -m shoesearch.retrieval.embed --bench 256
    uv run python -m shoesearch.retrieval.embed
    uv run python -m shoesearch.retrieval.embed --model fashion --limit 5000
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from shoesearch.catalogue.db import get_meta, open_catalogue
from shoesearch.config import Config, ModelSpec, load_config

logger = logging.getLogger(__name__)

VECTORS_FILE = "image_vectors.npy"
ITEM_IDS_FILE = "item_ids.json"
INDEX_FILE = "image.faiss"
MANIFEST_FILE = "manifest.json"


@dataclass(frozen=True)
class CatalogueRows:
    item_ids: list[str]
    image_paths: list[Path]

    def __len__(self) -> int:
        return len(self.item_ids)

    def fingerprint(self) -> str:
        """Content hash of exactly which rows, in which order, were encoded."""
        digest = hashlib.sha256()
        for item_id in self.item_ids:
            digest.update(item_id.encode())
            digest.update(b"\0")
        return digest.hexdigest()


def load_rows(config: Config, image_root: Path, limit: int | None = None) -> CatalogueRows:
    """Read item ids and image paths from the catalogue, in a stable order."""
    with open_catalogue(config.paths.db_path, read_only=True) as connection:
        sql = "SELECT item_id, image_path FROM items ORDER BY item_id"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        rows = connection.execute(sql).fetchall()
    if not rows:
        raise RuntimeError(
            f"no items in {config.paths.db_path}. Run shoesearch.catalogue.ingest first."
        )
    return CatalogueRows(
        item_ids=[r["item_id"] for r in rows],
        image_paths=[image_root / r["image_path"] for r in rows],
    )


def default_image_root(config: Config) -> Path:
    """Prefer the root recorded at ingest time, so the two cannot drift."""
    with open_catalogue(config.paths.db_path, read_only=True) as connection:
        recorded = get_meta(connection, "image_root")
    if recorded:
        return Path(recorded)
    return config.paths.raw_dir / "utzap50k" / "extracted" / "ut-zap50k-images-square"


def build_faiss_index(vectors: np.ndarray, path: Path | None = None):  # noqa: ANN201
    """Flat inner-product index. Vectors are normalised, so IP is cosine."""
    import faiss

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    if path is not None:
        faiss.write_index(index, str(path))
    return index


def embed_model(
    spec: ModelSpec,
    rows: CatalogueRows,
    config: Config,
    out_dir: Path,
    force: bool = False,
) -> dict:
    """Encode every row with one checkpoint and persist the artifacts."""
    from shoesearch.retrieval.encoders import ClipEncoder

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / MANIFEST_FILE
    fingerprint = rows.fingerprint()

    if not force and manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        same_catalogue = existing.get("catalogue_fingerprint") == fingerprint
        same_model = existing.get("open_clip_model") == spec.open_clip_model
        if same_catalogue and same_model and (out_dir / VECTORS_FILE).exists():
            logger.info("%s: up to date (%d vectors), skipping", spec.label, existing["count"])
            existing["skipped"] = True
            return existing

    encoder = ClipEncoder(
        spec, device=config.embedding.device, precision=config.embedding.precision
    )
    started = time.perf_counter()
    result = encoder.encode_images(
        rows.image_paths,
        batch_size=config.embedding.batch_size,
        num_workers=config.embedding.num_workers,
        progress=True,
    )
    elapsed = time.perf_counter() - started

    vectors = result.vectors
    if vectors.shape[0] != len(rows):
        raise RuntimeError(f"encoded {vectors.shape[0]} vectors for {len(rows)} rows")

    np.save(out_dir / VECTORS_FILE, vectors)
    (out_dir / ITEM_IDS_FILE).write_text(json.dumps(rows.item_ids))
    build_faiss_index(vectors, out_dir / INDEX_FILE)

    import open_clip
    import torch

    manifest = {
        "label": spec.label,
        "open_clip_model": spec.open_clip_model,
        "pretrained": spec.pretrained,
        "device": encoder.device,
        "precision": encoder.precision,
        "num_workers": config.embedding.num_workers,
        "dim": int(vectors.shape[1]),
        "count": int(vectors.shape[0]),
        "batch_size": config.embedding.batch_size,
        "elapsed_s": round(elapsed, 2),
        "images_per_second": round(len(rows) / elapsed, 1),
        "failed_images": result.failures,
        "catalogue_fingerprint": fingerprint,
        "seed": config.seed,
        "torch": torch.__version__,
        "open_clip": open_clip.__version__,
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "skipped": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def benchmark(spec: ModelSpec, rows: CatalogueRows, config: Config, count: int) -> dict:
    """Encode a slice and report speed, without writing anything."""
    from shoesearch.retrieval.encoders import ClipEncoder

    sample = rows.image_paths[:count]
    encoder = ClipEncoder(
        spec, device=config.embedding.device, precision=config.embedding.precision
    )

    # A short warm-up: the first MPS batch pays for kernel compilation.
    encoder.encode_images(
        sample[: min(32, len(sample))], batch_size=config.embedding.batch_size, num_workers=0
    )

    started = time.perf_counter()
    result = encoder.encode_images(
        sample,
        batch_size=config.embedding.batch_size,
        num_workers=config.embedding.num_workers,
    )
    elapsed = time.perf_counter() - started
    rate = len(sample) / elapsed
    return {
        "label": spec.label,
        "device": encoder.device,
        "precision": encoder.precision,
        "dim": encoder.dim,
        "images": len(sample),
        "elapsed_s": round(elapsed, 2),
        "images_per_second": round(rate, 1),
        "projected_50k_minutes": round(50066 / rate / 60, 1),
        "failed_images": len(result.failures),
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = load_config()

    parser = argparse.ArgumentParser(description="Encode the catalogue with each CLIP checkpoint.")
    parser.add_argument(
        "--model", action="append", choices=sorted(config.embedding.models), help="default: all"
    )
    parser.add_argument("--limit", type=int, default=None, help="encode only the first N items")
    parser.add_argument(
        "--bench", type=int, metavar="N", default=None, help="time N images and exit"
    )
    parser.add_argument("--force", action="store_true", help="re-encode even if up to date")
    parser.add_argument("--image-root", type=Path, default=None)
    args = parser.parse_args(argv)

    image_root = args.image_root or default_image_root(config)
    if not image_root.exists():
        parser.error(f"{image_root} does not exist. Download and extract the dataset first.")

    rows = load_rows(config, image_root, limit=args.limit)
    labels = args.model or sorted(config.embedding.models)

    for key in labels:
        spec = config.embedding.models[key]
        if args.bench is not None:
            report = benchmark(spec, rows, config, args.bench)
            print(json.dumps(report, indent=2))
            continue
        manifest = embed_model(
            spec, rows, config, config.paths.index_dir / spec.label, force=args.force
        )
        print(
            f"{manifest['label']}: {manifest['count']} vectors of dim {manifest['dim']} "
            f"({'cached' if manifest['skipped'] else f'{manifest["images_per_second"]} img/s'})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
