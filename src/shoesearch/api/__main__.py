"""Serve the voice UI.

    uv run --extra api --extra speech python -m shoesearch.api

Everything is warmed before the port opens, so the first spoken turn is not
also a model load. That takes roughly half a minute on a cold machine and is
printed as it happens, because a silent half-minute looks like a hang.
"""

from __future__ import annotations

import argparse

from shoesearch.config import load_config


def main(argv: list[str] | None = None) -> int:
    # Imported for the choices rather than retyped: this list was a second copy
    # of ``app.VARIANTS`` and a variant added to one of them was absent from
    # the other, which is how V4 stayed unreachable from the browser after it
    # had been measured, reported and written up.
    from shoesearch.api.app import VARIANTS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="v2", choices=VARIANTS)
    parser.add_argument("--model", default="fashion", help="a key from [embedding.models]")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--no-warm",
        action="store_true",
        help="skip warming, so the first turn pays the model loads instead",
    )
    parser.add_argument("--trace", action="store_true", help="print a span tree per turn")
    args = parser.parse_args(argv)

    import uvicorn

    from shoesearch.api.app import build_live, create_app
    from shoesearch.tracing import Tracer

    config = load_config()
    if not config.paths.db_path.exists():
        print(f"no catalogue at {config.paths.db_path}. Run the ingest first.")
        return 2

    tracer = Tracer() if args.trace else None
    print(f"building {args.variant} on {config.llm.model} ...", flush=True)
    live = build_live(
        config, variant=args.variant, model_key=args.model, warm=not args.no_warm, tracer=tracer
    )
    for name, seconds in live.warmed.items():
        if seconds < 0:
            print(f"  {name:8} UNAVAILABLE -- is `ollama serve` running?")
        else:
            print(f"  {name:8} warmed in {seconds * 1000:7.0f} ms")

    print(f"\n  http://{args.host}:{args.port}\n")
    uvicorn.run(create_app(live), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
