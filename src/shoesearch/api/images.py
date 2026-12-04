"""Resolve an item id to an image file on disk, safely.

Factored out of the live app's image route so the replay viewer serves the
same bytes under the same rules. The traversal check is why this is one
function and not two copies: an item id now reaches it from a *run file* as
well as from our own index, and a guard that lives in only one of two callers
is a guard that does not exist.
"""

from __future__ import annotations

from pathlib import Path

from shoesearch.config import Config


def resolve_image(config: Config, image_root: Path, item_id: str) -> Path | None:
    """The image for ``item_id``, or None if there is not one we may serve.

    None rather than an exception: a missing picture is a hole in a grid, and
    a hole in a grid must not end a turn or a replay.
    """
    from shoesearch.retrieval.search import fetch_items

    row = fetch_items(config, [item_id]).get(item_id)
    if not row or not row.get("image_path"):
        return None
    resolved = (image_root / str(row["image_path"])).resolve()
    # The id comes from our own index or from a file we wrote, but the path is
    # still resolved and checked: a traversal here would serve arbitrary local
    # files to anyone who can reach the port.
    if not resolved.is_file() or image_root.resolve() not in resolved.parents:
        return None
    return resolved
