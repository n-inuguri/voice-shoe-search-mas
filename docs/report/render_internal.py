"""Render the internal copy of the technical report.

The tracked report deliberately omits two things the internally published copy
carries: the acknowledgement of a named colleague, and the repository URL. Hard
constraint 6 keeps personal and organisational details out of every tracked
file, and a public repository publishes its history as well as its tip, so
neither may be committed even temporarily.

They live in `private/`, which is gitignored, and are injected here at render
time. The alternative, a second full copy of the report kept alongside this
one, is the drift this project has already been bitten by: a number right at
its source and wrong where it was quoted. One source, one injection point each.

Run it after any edit to the report:

    uv run python docs/report/render_internal.py

It writes `private/technical-report-internal.md` and exits non-zero, printing
what is missing, if a fragment or an anchor is absent. Missing fragments are
not silently skipped: a copy that quietly loses its acknowledgement is worse
than one that fails to render.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs" / "report" / "technical-report.md"
ACK = ROOT / "private" / "report-acknowledgements.md"
URL = ROOT / "private" / "report-code-url.txt"
OUT = ROOT / "private" / "technical-report-internal.md"

URL_ANCHOR = (
    "Code, including the evaluation harness, every experiment and the figure scripts, "
    "is in this\nrepository. Reproduction commands are in Appendix A."
)

ACK_ANCHOR = "## References"


def main() -> int:
    missing = [p for p in (REPORT, ACK, URL) if not p.is_file()]
    if missing:
        for p in missing:
            print(f"missing: {p.relative_to(ROOT)}", file=sys.stderr)
        return 1

    text = REPORT.read_text()
    acknowledgement = ACK.read_text().strip()
    url = URL.read_text().strip()

    for name, anchor in (("code URL", URL_ANCHOR), ("references heading", ACK_ANCHOR)):
        if text.count(anchor) != 1:
            print(
                f"anchor for the {name} matched {text.count(anchor)} times, expected 1. "
                "The report was edited around it; update this script to match.",
                file=sys.stderr,
            )
            return 1

    text = text.replace(
        URL_ANCHOR,
        "Code, including the evaluation harness, every experiment and the figure scripts, "
        f"is at\n`{url}`. Reproduction commands are in Appendix A.",
    )
    text = text.replace(
        ACK_ANCHOR,
        f"## Acknowledgements\n\n{acknowledgement}\n\n---\n\n## References",
    )

    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
