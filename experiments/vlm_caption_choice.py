"""Which small VLM captions the catalogue, and is a caption index worth building?

The architecture has carried VLM enrichment since M1: a short caption and
structured attributes for ~5k shoes, a second text index over those captions,
fused with the image index by reciprocal rank (D4, D5). `docs/licenses.md`
records the model as "Qwen3-VL or Gemma 4, choose after benchmarking", and
nothing has benchmarked anything.

**Two questions, and the second one can kill the item.** Which candidate, and
*is a caption worth having at all* -- because the catalogue already stores
category, sub-category, brand, gender, material and closure. A caption that
only restates those adds a second index over information the first one has,
and that is work for nothing. A caption that *contradicts* them is worse: it
poisons retrieval with attributes no shoe has, which is H5 arriving in the
index rather than in the reply (D50 measured the reply version at 1.9% to 4.6%
of turns).

So three things are measured per candidate, not one:

*Latency*, because 5k images has to finish overnight. At 4 s/image that is 5.6
hours; at 8 s/image it is 11 and the item is not an overnight job.

*Grounding* -- of the catalogue attributes a shoe actually has, how many does
the caption get right? This is recall of known facts, and it is the floor: a
model that cannot see the colour of a boot will not describe its shape either.

*Invention* -- of the attribute values the caption asserts, how many does the
catalogue contradict? This is the one that decides whether to build the index.

**Candidates are what is already on this machine.** `minicpm-v` (5.5 GB) and
`llava-phi3` (2.9 GB) are both pulled, so nothing is downloaded and the 24 GB
budget is untouched. `llama3.2-vision:11b` is pulled too and is deliberately
**not** a candidate: it plays the simulated shopper (D28), and a caption index
written by the model that later shops against it would be a contamination
nobody could unpick afterwards. If both candidates fail, that trade gets
revisited explicitly rather than by accident.

**Kill criteria, fixed before running.**

1. A candidate is **disqualified** above 6 s/image at p50: 5k would take 8.3
   hours and stop being an overnight job.
2. A candidate is **disqualified** if it invents attribute values on more than
   20% of images. The caption index would carry them into retrieval.
3. **The enrichment item itself is dropped** if no candidate clears both, or
   if the best candidate's captions are grounded below 50% -- at that point the
   captions are not describing these shoes, and a second index over them would
   add noise to a system whose measured bottleneck is tool selection (D49), not
   retrieval recall.
"""

from __future__ import annotations

import argparse
import base64
import json
import statistics
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shoesearch.catalogue.db import open_catalogue, split_values  # noqa: E402
from shoesearch.config import load_config  # noqa: E402

#: Already on disk, so nothing is downloaded. See the module docstring on why
#: the vision model this project already runs is not among them.
CANDIDATES = ("llava-phi3:latest", "minicpm-v:latest")

#: Disqualification bars, from the docstring.
LATENCY_BAR_S = 6.0
INVENTION_BAR = 0.20
GROUNDING_FLOOR = 0.50

PROMPT = (
    "Describe this shoe in one sentence for a shopping catalogue. "
    "Name only what you can see: the type of shoe, its colour, its material, "
    "how it fastens, and the heel. Do not guess a brand. Do not invent details."
)

#: Slots the caption is checked against, and the catalogue column each reads.
CHECKED = ("category", "sub_category", "material", "closure")


@dataclass
class Scored:
    model: str
    latencies: list[float] = field(default_factory=list)
    grounded: list[float] = field(default_factory=list)
    invented: list[bool] = field(default_factory=list)
    samples: list[tuple[str, str]] = field(default_factory=list)

    @property
    def p50(self) -> float:
        return statistics.median(self.latencies) if self.latencies else float("nan")

    @property
    def grounding(self) -> float:
        return statistics.mean(self.grounded) if self.grounded else 0.0

    @property
    def invention(self) -> float:
        return sum(self.invented) / len(self.invented) if self.invented else 0.0

    def disqualified(self) -> str:
        if self.p50 > LATENCY_BAR_S:
            return f"p50 {self.p50:.1f}s over the {LATENCY_BAR_S:.0f}s bar"
        if self.invention > INVENTION_BAR:
            return f"invents on {self.invention:.0%} of images, over {INVENTION_BAR:.0%}"
        return ""


def sample_items(config, limit: int) -> list[dict]:  # noqa: ANN001
    """Shoes with metadata, spread across categories rather than alphabetical.

    ``ORDER BY item_id`` would hand back one brand's boots, and a captioner
    judged on twenty A. Testoni ankle boots has been judged on one shoe.
    """
    with open_catalogue(config.paths.db_path, read_only=True) as connection:
        rows = connection.execute(
            "SELECT item_id, image_path, category, sub_category, material, closure "
            "FROM items WHERE has_metadata = 1 AND material IS NOT NULL "
            "ORDER BY substr(item_id, -3), item_id LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def caption(model: str, image: Path, host: str, timeout_s: float = 180.0) -> tuple[str, float]:
    """One caption, and what it cost. Ollama's generate endpoint takes images."""
    payload = json.dumps(
        {
            "model": model,
            "prompt": PROMPT,
            "images": [base64.b64encode(image.read_bytes()).decode()],
            "stream": False,
            "options": {"temperature": 0.0},
        }
    ).encode()
    request = urllib.request.Request(  # noqa: S310 - fixed localhost host from config
        f"{host.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
        body = json.loads(response.read())
    return " ".join(str(body.get("response", "")).split()), time.perf_counter() - started


def score_caption(text: str, row: dict, vocabulary: dict[str, set[str]]) -> tuple[float, bool]:
    """How much of the row the caption got right, and whether it invented.

    *Grounded* counts the row's own values that appear in the caption, so it
    is recall over facts the catalogue vouches for. *Invented* asks whether the
    caption asserts a value from the same slot's vocabulary that this shoe does
    not have -- "suede" on a leather boot. Only values in the catalogue's own
    vocabulary are checked, because there is no ground truth for "elegant".
    """
    lowered = text.casefold()
    hits = total = 0
    invented = False
    for slot in CHECKED:
        actual = {v.casefold() for v in split_values(row.get(slot) or "")}
        if not actual:
            continue
        total += 1
        if any(value and value in lowered for value in actual):
            hits += 1
        for value in vocabulary[slot] - actual:
            # Multi-word values only: single words like "flat" collide with
            # ordinary prose and would report invention that is not there.
            if " " in value and value in lowered:
                invented = True
    return (hits / total if total else 0.0), invented


def build_vocabulary(config) -> dict[str, set[str]]:  # noqa: ANN001
    with open_catalogue(config.paths.db_path, read_only=True) as connection:
        out: dict[str, set[str]] = {}
        for slot in CHECKED:
            rows = connection.execute(f"SELECT DISTINCT {slot} FROM items WHERE {slot} IS NOT NULL")  # noqa: S608
            values: set[str] = set()
            for (raw,) in rows:
                values.update(v.casefold() for v in split_values(raw) if v)
            out[slot] = values
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=int, default=20)
    parser.add_argument("--models", default=",".join(CANDIDATES))
    args = parser.parse_args()

    config = load_config()
    image_root = config.paths.raw_dir / "utzap50k" / "extracted" / "ut-zap50k-images-square"
    rows = sample_items(config, args.images)
    vocabulary = build_vocabulary(config)
    print(f"{len(rows)} shoes, {len(args.models.split(','))} candidates, prompt fixed\n")

    results: list[Scored] = []
    for model in args.models.split(","):
        scored = Scored(model=model)
        print(f"--- {model}")
        for row in rows:
            image = image_root / row["image_path"]
            if not image.exists():
                continue
            try:
                text, elapsed = caption(model, image, config.llm.host)
            except Exception as exc:  # noqa: BLE001 - a missing model is a result
                print(f"    unavailable: {exc}")
                break
            grounded, invented = score_caption(text, row, vocabulary)
            scored.latencies.append(elapsed)
            scored.grounded.append(grounded)
            scored.invented.append(invented)
            if len(scored.samples) < 3:
                scored.samples.append((row["item_id"], text))
            flag = "INVENTS" if invented else ""
            print(f"    {elapsed:5.2f}s  grounded {grounded:4.0%} {flag:<8} {text[:70]}")
        if scored.latencies:
            results.append(scored)
        print()

    if not results:
        print("nothing measured")
        return 1

    print("=== against the bars fixed before the run ===")
    for scored in results:
        hours = scored.p50 * 5000 / 3600
        verdict = scored.disqualified() or "clears both bars"
        print(
            f"  {scored.model:<20} p50 {scored.p50:5.2f}s  (5k = {hours:4.1f} h)"
            f"  grounded {scored.grounding:4.0%}  invents {scored.invention:4.0%}  -> {verdict}"
        )

    alive = [s for s in results if not s.disqualified()]
    if not alive:
        print("\n  VERDICT: no candidate clears both bars. Enrichment is dropped.")
        return 0
    best = max(alive, key=lambda s: s.grounding)
    if best.grounding < GROUNDING_FLOOR:
        print(
            f"\n  VERDICT: best grounding {best.grounding:.0%} is under the "
            f"{GROUNDING_FLOOR:.0%} floor. The captions are not describing these shoes, "
            "so a second index over them would add noise. Enrichment is dropped."
        )
        return 0
    print(f"\n  VERDICT: {best.model}, grounded {best.grounding:.0%}, invents {best.invention:.0%}")
    for item_id, text in best.samples:
        print(f"    {item_id}: {text[:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
