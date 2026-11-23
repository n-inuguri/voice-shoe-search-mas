"""Which small model can be V2's talker, on an Apache-2.0 licence?

`qwen2.5:3b` does the job but is under the **Qwen Research License** -- research
and evaluation only, not open source (Qwen's own release blog names 3B and 72B
as the two exceptions to Qwen2.5's Apache-2.0). That diverges from hard
constraint 1 in a repository that will be public, so D33 proposes moving to a
Qwen3 size, all of which are Apache-2.0.

The talker's job is narrow: restate what the shopper asked for, in one spoken
sentence, **before any search has run**. So it needs fluency and obedience, not
reasoning. The thing that disqualifies a talker is inventing results it cannot
have seen -- V1 already produced exactly that falsehood when its reply prompt
was handed raw item ids, and "false attribute claims" is a metric this project
reports.

Kill criteria, stated before running:

1. **Latency p50 under 500 ms.** The reasoner takes ~1.2 s, so a talker slower
   than this leaves no useful gap and the second model buys nothing.
2. **Zero invented specifics** across every utterance: no brand, no material
   the shopper did not say, no count of results.
3. **One sentence**, in at least five of the six replies. A paragraph is not a
   spoken reply. **The count was made precise after the first run, which is
   worth saying plainly**: the bar was stated as "one sentence" and enforced
   only in the printout, not in the verdict -- three bars declared, two
   applied. `qwen3:1.7b` then passed both enforced bars at 306 ms while
   duplicating every single reply ("I'm looking for leather heels for women.
   You asked for leather heels for women."), which is not what a reader of the
   bar would have expected to pass. Five of six keeps the distinction the bar
   was reaching for -- an occasional two-clause reply is not a stuck record --
   and the threshold is recorded here rather than quietly chosen.

A candidate failing (2) is rejected outright; failing (1) is a reason to try a
smaller size. Three models have already proved on this project that a smaller
one is not a cheaper version of a larger one, so nothing here is assumed.

**A reasoning checkpoint cannot be a talker, and cannot be told not to think.**
The first run measured ``qwen3:4b`` at a p50 of 62.8 s with six multi-sentence
replies, which looked like a catastrophe and was mostly a misreading.
Ollama's library tag for 4B now serves Qwen3-4B-Thinking-2507, whose chat
template has no ``/no_think`` branch -- it ends every prompt with a literal
``<think>``, so the request's ``think: false`` has nothing to switch off and
the model resumes inside the block. The reasoning then came back with only a
closing tag, which neither of ``strip_thinking``'s two patterns matched; that
hole is now fixed and tested. The latency is real, though, and it is what
disqualifies the model: a half that exists to speak first cannot deliberate
for a minute. ``qwen3:8b``, the April hybrid the reasoner uses, does honour
the flag, so "qwen3" alone says nothing about whether a tag thinks.

Run (with the candidates pulled):

    uv run python experiments/talker_candidates.py
"""

from __future__ import annotations

import re
import statistics
import sys

from shoesearch.agents.v2_talker_reasoner import TALKER_PROMPT
from shoesearch.config import load_config
from shoesearch.llm.ollama import OllamaBackend, OllamaUnavailable

#: The incumbent first, because it is the thing to beat, and knowing what the
#: licence swap costs in behaviour matters more than knowing a candidate passes
#: in isolation. ``qwen3:4b`` stays in the list although it is already
#: disqualified: see the note on reasoning checkpoints above.
CANDIDATES = ("qwen2.5:3b", "qwen3:1.7b", "mistral:7b")

#: Real utterances, taken from the LLM shopper's pilot transcripts.
UTTERANCES = (
    "I'm looking for leather heels for women",
    "in suede",
    "something with a buckle closure",
    "I'm looking for a pair with a lower heel, not a stiletto",
    "do you have anything a bit more formal",
    "I need a heel, not a flat shoe",
)

MAX_P50_S = 0.5
#: Of six replies. See kill criterion 3 on why this is a count and not zero.
MAX_MULTI_SENTENCE = 1

#: Specifics a talker cannot know before the search has run. Brands come from
#: the catalogue's own list via the vocabulary; these are the generic traps.
FORBIDDEN = re.compile(
    r"\b(nike|adidas|clarks|frye|gucci|prada|\d+\s+(shoes|options|results|pairs)|"
    r"here are|i found|we have \d)\b",
    re.I,
)


def one_sentence(text: str) -> bool:
    cleaned = " ".join(text.split())
    return cleaned.count(".") + cleaned.count("!") + cleaned.count("?") <= 1


def main() -> int:
    config = load_config()
    rows = []

    for model in CANDIDATES:
        backend = OllamaBackend(model, host=config.llm.host)
        try:
            backend.warm()
        except OllamaUnavailable as exc:
            print(f"{model}: unavailable ({exc}); skipping\n")
            continue

        latencies: list[float] = []
        invented: list[tuple[str, str]] = []
        multi: list[str] = []
        print(f"--- {model}")
        for utterance in UTTERANCES:
            response = backend.complete(
                TALKER_PROMPT.format(utterance=utterance, history=""),
                options={"temperature": 0.0},
            )
            said = " ".join(response.text.split()).strip().strip('"')
            latencies.append(response.latency_s)
            if FORBIDDEN.search(said):
                invented.append((utterance, said))
            if not one_sentence(said):
                multi.append(said)
            print(f"    {response.latency_s * 1000:5.0f} ms  {said[:88]}")

        p50 = statistics.median(latencies)
        rows.append((model, p50, len(invented), len(multi)))
        print(
            f"  p50 {p50 * 1000:.0f} ms, invented {len(invented)},"
            f" multi-sentence {len(multi)}\n"
        )
        for utterance, said in invented:
            print(f"    INVENTED on {utterance!r}: {said}")

    if not rows:
        print("no candidate was reachable; is `ollama serve` running?")
        return 2

    print(f"{'model':<14} {'p50':>8}  {'invented':>8}  {'multi':>6}  verdict")
    passing = []
    for model, p50, invented, multi in rows:
        ok = invented == 0 and p50 <= MAX_P50_S and multi <= MAX_MULTI_SENTENCE
        if invented:
            verdict = "REJECT (invented)"
        elif p50 > MAX_P50_S:
            verdict = "slow"
        elif multi > MAX_MULTI_SENTENCE:
            verdict = "REJECT (says it twice)"
        else:
            verdict = "PASS"
        if ok:
            passing.append((p50, model))
        print(f"{model:<14} {p50 * 1000:7.0f}ms  {invented:>8}  {multi:>6}  {verdict}")

    print(
        f"\nBars: p50 <= {MAX_P50_S * 1000:.0f} ms, zero invented specifics,"
        f" at most {MAX_MULTI_SENTENCE} of {len(UTTERANCES)} replies over one sentence."
    )
    if passing:
        print(f"Fastest passing candidate: {min(passing)[1]}")
    else:
        print("Nothing met both bars. Do not move the bars; record the miss.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
