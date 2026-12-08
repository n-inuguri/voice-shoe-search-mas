"""Serve the replay viewer.

    uv run --extra api python -m eval.replay_server

A separate app from ``shoesearch.api``, deliberately. The dependency runs
``eval`` -> ``shoesearch`` throughout this repo and the replay reader lives in
``eval`` because run files are eval's business; folding these routes into the
live app would turn that arrow around and make the shipped package depend on
the evaluation harness. Two small servers are cheaper than that.

It needs no models, no GPU, no Ollama and no credit. It needs the run files
and the catalogue, both of which are already on disk.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI  # noqa: E402
from fastapi.responses import FileResponse, HTMLResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from eval import replay  # noqa: E402
from shoesearch.api.images import resolve_image  # noqa: E402

WEB_ROOT = ROOT / "web"


@dataclass
class Viewer:
    """Everything the viewer reads, injectable so tests need no run files."""

    arms: dict[str, replay.Arm]
    attributes: Any
    config: Any = None
    image_root: Path | None = None


def build_viewer() -> Viewer:
    from eval.query_sets import load_attributes
    from shoesearch.config import load_config
    from shoesearch.retrieval.embed import default_image_root

    config = load_config()
    return Viewer(
        arms=replay.load_arms(),
        attributes=load_attributes(config),
        config=config,
        image_root=default_image_root(config),
    )


def create_app(viewer: Viewer | None = None) -> Any:
    app = FastAPI(title="replay: the ladder, turn by turn", docs_url="/api/docs")
    state = viewer if viewer is not None else build_viewer()
    app.state.viewer = state

    @app.get("/", response_class=HTMLResponse)
    async def index() -> Any:
        return FileResponse(WEB_ROOT / "replay.html")

    @app.get("/api/arms")
    async def arms() -> dict[str, Any]:
        return {"arms": [a.as_dict() for a in state.arms.values()]}

    @app.get("/api/compare")
    async def compare(
        left: str, right: str, left_variant: str = "V3", right_variant: str = "V3"
    ) -> Any:
        if left not in state.arms or right not in state.arms:
            return Response(status_code=404)
        rows = replay.compare(
            state.arms[left], state.arms[right], left_variant, right_variant, state.attributes
        )
        return {"targets": rows}

    @app.get("/api/session")
    async def session(arm: str, variant: str, target: str) -> Any:
        if arm not in state.arms:
            return Response(status_code=404)
        view = replay.session_view(state.arms[arm], variant, target, state.attributes)
        if view is None:
            return Response(status_code=404)
        return view

    @app.get("/api/image/{item_id}.jpg")
    async def image(item_id: str) -> Any:
        if state.config is None or state.image_root is None:
            return Response(status_code=404)
        resolved = resolve_image(state.config, state.image_root, item_id)
        if resolved is None:
            return Response(status_code=404)
        return FileResponse(resolved, media_type="image/jpeg")

    if WEB_ROOT.is_dir():
        app.mount("/static", StaticFiles(directory=WEB_ROOT), name="static")
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    # Clear of the live app's range. The app is commonly run on 8000 to 8002,
    # one port per variant, and a replay that refused to start beside it would
    # do so in the middle of a demo.
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args(argv)

    import uvicorn

    viewer = build_viewer()
    if not viewer.arms:
        # eval/runs is gitignored, so a fresh clone has none of them. Say which
        # directory is empty rather than serving a viewer with nothing in it.
        print(f"no finished run files in {ROOT / 'eval/runs'}. Nothing to replay.")
        return 2
    for arm in viewer.arms.values():
        print(f"  {arm.label:<18} {arm.thinker:<30} {len(arm.sessions):>3} sessions")
    print(f"\n  http://{args.host}:{args.port}\n")
    uvicorn.run(create_app(viewer), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
