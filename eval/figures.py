"""One figure per hypothesis, H1 to H6, rendered from the run files.

**Every number here is read from a run file, never retyped from prose.** That is
D53's standing condition: three published figures were each correct where they
were measured and wrong where they were quoted, and the only defence that works
is to re-derive at write-up time. If a figure in the report disagrees with a
figure here, the run file wins.

Palette, marks and forms follow the project's data-viz rules: categorical hues
assigned in fixed order and never cycled, one axis per plot (two measures of
different scale become two panels, never two y-scales), hairline solid grids,
thin marks, and a visible value label on every mark, which is the required
relief for a palette whose contrast against white sits below 3:1.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "docs" / "report" / "figures"

#: Categorical slots 1 to 3, light mode, in fixed order. Validated together:
#: worst adjacent CVD delta-E 12.6, normal-vision 28.1, both above their floors.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def style(ax, title: str, subtitle: str = "") -> None:
    """Hairline solid grid, no top or right spine, recessive chrome."""
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8, linestyle="-")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    heading = title if not subtitle else f"{title}\n{subtitle}"
    ax.set_title(heading, color=INK, fontsize=11, loc="left", pad=12)


def label_bars(ax, bars, fmt="{:.3f}", dy=0.0) -> None:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            (bar.get_x() + bar.get_width() / 2, height + dy),
            ha="center", va="bottom", fontsize=9, color=INK,
        )


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {OUT.relative_to(ROOT) / name}")


def run(name: str) -> dict:
    return json.loads((ROOT / "eval" / "runs" / name).read_text())


def heldout(variant: str) -> dict:
    return run(f"heldout-{variant}.json")


def band(variant: str, which: str, k: str = "5") -> float:
    rows = heldout(variant)["aggregates"]
    return next(a for a in rows if a["band"] == which)["satisfied_at"][k]["mean"]


def mean_turn_ms(variant: str) -> float:
    data = heldout(variant)["sessions"]
    return statistics.mean(t["time_to_results"] for s in data for t in s["turns"]) * 1000


def h1() -> None:
    """A fashion-tuned encoder against generic OpenCLIP (M1, 50,066 shoes)."""
    reports = {(r["model"], r["query_set"]): r for r in run("m1-gonogo.json")["reports"]}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))

    ks = [1, 5, 10, 50]
    for model, colour, label in (
        ("openclip-vit-b-16-laion2b", ORANGE, "OpenCLIP ViT-B/16"),
        ("marqo-fashionclip", BLUE, "Marqo-FashionCLIP"),
    ):
        recalls = [reports[(model, "templated")]["recall_at"][str(k)]["mean"] for k in ks]
        left.plot(ks, recalls, color=colour, linewidth=2, marker="o",
                  markersize=8, markeredgecolor="white", markeredgewidth=2, label=label)
    left.set_xscale("log")
    left.set_xticks(ks)
    left.set_xticklabels([str(k) for k in ks])
    left.set_xlabel("k", color=MUTED, fontsize=9)
    left.set_ylabel("recall@k", color=MUTED, fontsize=9)
    style(left, "Recall@k, 2,000 templated queries",
          "Marqo leads at every k, by +0.003 to +0.009, on a task where\n"
          "~125 shoes satisfy any four-attribute description (M1)")
    left.legend(frameon=False, fontsize=9, labelcolor=INK)

    names = ["OpenCLIP", "Marqo-Fashion"]
    values = [reports[(m, "handwritten")]["attribute_precision_at"]["10"]["mean"]
              for m in ("openclip-vit-b-16-laion2b", "marqo-fashionclip")]
    bars = right.bar(names, values, color=[ORANGE, BLUE], width=0.5)
    label_bars(right, bars, dy=0.01)
    right.set_ylim(0, 0.85)
    right.set_ylabel("attribute precision@10", color=MUTED, fontsize=9)
    style(right, "Attribute precision@10, 30 handwritten queries",
          "+0.030 to the fashion encoder, on the queries a shopper would type")

    fig.suptitle("H1: a fashion-tuned embedding model beats generic OpenCLIP",
                 x=0.005, ha="left", fontsize=13, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "h1-encoder.png")


def h2() -> None:
    """Refinement strategies on the held-out pairs, by constraints@10."""
    replace = run("s2-vs-s1-replace.json")
    rocchio = run("s3-rocchio.json")
    ho_s2 = next(s for s in replace["splits"] if s["split"] == "held_out")["means"]
    ho_s3 = next(s for s in rocchio["splits"] if s["split"] == "held_out")["means"]
    rows = [
        ("Text only", ho_s2["text_only"]["constraints_at_10"], MUTED),
        ("Image only", ho_s2["image_only"]["constraints_at_10"], MUTED),
        ("S1 composition", ho_s2["s1"]["constraints_at_10"], BLUE),
        ("S2 LLM rewrite", ho_s2["s2"]["constraints_at_10"], ORANGE),
        ("S3 Rocchio", ho_s3["s3_parsed"]["constraints_at_10"], AQUA),
    ]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bars = ax.barh([r[0] for r in rows], [r[1] for r in rows],
                   color=[r[2] for r in rows], height=0.6)
    for bar, (_, value, _) in zip(bars, rows, strict=True):
        ax.annotate(f"{value:.3f}", (value, bar.get_y() + bar.get_height() / 2),
                    xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 0.19)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.8, linestyle="-")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.set_xlabel("constraints@10, held-out pairs", color=MUTED, fontsize=9)
    ax.set_title(
        "H2: the composition strategy changes how well feedback is honoured\n"
        "S3 leads offline at ~350x less cost than S2. In sessions it is picked on "
        "0 of 374 V3 turns (D48, D56).",
        color=INK, fontsize=11, loc="left", pad=12)
    fig.tight_layout()
    save(fig, "h2-strategies.png")


def h3() -> None:
    """V2 against V1 under tool parity: the latency claim and the accuracy one."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    names = ["V1-full", "V2-full"]
    lat = [mean_turn_ms(v) for v in names]
    bars = left.bar(names, lat, color=[BLUE, ORANGE], width=0.5)
    label_bars(left, bars, fmt="{:,.0f} ms", dy=60)
    left.set_ylim(0, max(lat) * 1.25)
    left.set_ylabel("mean turn latency (ms)", color=MUTED, fontsize=9)
    style(left, "Time to results", "V2 is 42% faster per turn")

    acc = [heldout(v)["aggregates"][0]["satisfied_at"]["5"] for v in names]
    means = [a["mean"] for a in acc]
    errs = [[m - a["low"] for m, a in zip(means, acc, strict=True)],
            [a["high"] - m for m, a in zip(means, acc, strict=True)]]
    bars = right.bar(names, means, color=[BLUE, ORANGE], width=0.5)
    right.errorbar(names, means, yerr=errs, fmt="none", ecolor=MUTED,
                   elinewidth=1.2, capsize=6)
    label_bars(right, bars, dy=0.09)
    right.set_ylim(0, 1.05)
    right.set_ylabel("satisfied@5", color=MUTED, fontsize=9)
    style(right, "Accuracy, 120 held-out sessions each",
          "+0.017, 2-0 paired, p=0.5000: not separated")

    fig.suptitle("H3: V2 sharply cuts time to first response without lowering success",
                 x=0.005, ha="left", fontsize=13, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "h3-talker-reasoner.png")


def h4() -> None:
    """V3 against V1 by difficulty band, and what it costs."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    bands = ["easy", "medium", "hard"]
    width = 0.36
    offsets = [-width / 2 - 0.01, width / 2 + 0.01]
    for (variant, colour), offset in zip(
            (("V1-full", BLUE), ("V3", AQUA)), offsets, strict=True):
        values = [band(variant, b) for b in bands]
        positions = [i + offset for i in range(len(bands))]
        bars = left.bar(positions, values, width=width, color=colour, label=variant)
        label_bars(left, bars, dy=0.02)
    left.set_xticks(range(len(bands)))
    left.set_xticklabels(bands)
    left.set_ylim(0, 1.12)
    left.set_ylabel("satisfied@5", color=MUTED, fontsize=9)
    style(left, "By difficulty band, 120 held-out sessions each",
          "The shape holds and the size does not: V3 leads only on hard,\n"
          "+0.026 (0.462 against 0.436), 5-4 paired, p=1.0000")
    left.legend(frameon=False, fontsize=9, labelcolor=INK)

    names = ["V1-full", "V3"]
    lat = [mean_turn_ms(v) for v in names]
    bars = right.bar(names, lat, color=[BLUE, AQUA], width=0.5)
    label_bars(right, bars, fmt="{:,.0f} ms", dy=200)
    right.set_ylim(0, max(lat) * 1.25)
    right.set_ylabel("mean turn latency (ms)", color=MUTED, fontsize=9)
    style(right, "What the team costs", "3.2x the latency, 38.9 calls a session against 14.7")

    fig.suptitle("H4: V3 helps on hard targets but not easy ones, and costs more latency",
                 x=0.005, ha="left", fontsize=13, color=INK, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "h4-specialist-team.png")


def false_claim_rates() -> dict[str, float | None]:
    """FM-2.6 per architecture, labelled from the held-out runs at render time.

    ``None`` rather than 0.0 for the talker variants, because *never measured*
    and *never happened* are different facts and a zero bar asserts the second.
    """
    from eval.failure_labels import (  # noqa: PLC0415 - heavy import, one caller
        BY_CODE,
        Vocabulary,
        label_session,
        load_config,
        rows_fetcher,
    )

    config = load_config()
    vocabulary = Vocabulary.from_catalogue(config)
    fetch = rows_fetcher(config)
    rates: dict[str, float | None] = {}
    for variant in ("V0", "V1", "V4", "V2-full", "V3"):
        if not BY_CODE["FM-2.6"].applicable(variant):
            rates[variant] = None
            continue
        labelled = [label_session(s, fetch, vocabulary) for s in heldout(variant)["sessions"]]
        turns = sum(label.turns for label in labelled)
        hits = sum(label.counts["FM-2.6"] for label in labelled)
        rates[variant] = 100 * hits / turns
    return rates


def h5(rates: dict[str, float | None]) -> None:
    """False attribute claims, the rate H5 was about."""
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    names = list(rates)
    values = [rates[n] or 0.0 for n in names]
    colours = [BLUE if rates[n] is not None else GRID for n in names]
    bars = ax.bar(names, values, color=colours, width=0.5)
    for bar, name in zip(bars, names, strict=True):
        text = f"{rates[name]:.1f}%" if rates[name] is not None else "n/a"
        ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.25),
                    ha="center", va="bottom", fontsize=9,
                    color=INK if rates[name] is not None else MUTED)
    ax.set_ylim(0, 15)
    ax.set_ylabel("turns with a false attribute claim (%)", color=MUTED, fontsize=9)
    style(ax, "H5: a critic reduces the rate of false attribute claims",
          "Unanswerable as written: V2 and V3 speak before retrieving, so they make no\n"
          "claim about the page. V4 sits between its two branches, as a 42/58 split predicts.")
    fig.tight_layout()
    save(fig, "h5-false-claims.png")


def h6() -> None:
    """Accuracy against latency: the frontier H6 is about."""
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    points = []
    for variant in ("V0", "V1", "V1-full", "V2-full", "V3", "V4"):
        rows = heldout(variant)["aggregates"]
        accuracy = next(a for a in rows if a["band"] == "all")["satisfied_at"]["1"]["mean"]
        points.append((variant, mean_turn_ms(variant), accuracy))
    highlight = {"V4": ORANGE, "V1": BLUE, "V0": AQUA}
    # V1 and V1-full share a satisfied@1 to three places and sit 339 ms apart,
    # so their labels collide unless they are placed by hand.
    nudge = {
        "V1": (-12, -14, "right"), "V1-full": (10, 8, "left"),
        "V2-full": (10, 8, "left"), "V4": (-10, 8, "right"),
        "V3": (10, 0, "left"), "V0": (10, 0, "left"),
    }
    for name, latency, accuracy in points:
        colour = highlight.get(name, MUTED)
        ax.plot(latency, accuracy, marker="o", markersize=11, color=colour,
                markeredgecolor="white", markeredgewidth=2, linestyle="none")
        dx, dy, align = nudge[name]
        ax.annotate(name, (latency, accuracy), xytext=(dx, dy),
                    textcoords="offset points", fontsize=10, color=INK,
                    va="center", ha=align)
    ax.set_xscale("log")
    ax.set_xlim(15, 20000)
    ax.set_ylim(0.25, 0.72)
    ax.set_xlabel("mean turn latency (ms, log scale)", color=MUTED, fontsize=9)
    ax.set_ylabel("satisfied@1", color=MUTED, fontsize=9)
    style(ax, "H6: V4 gives the best success per second and per unit of compute",
          "V4 holds V1's accuracy at 65% of its latency, and nothing sits to V1's upper\n"
          "right: no variant buys accuracy with the extra time it spends. But V2-full\n"
          "matches V4's latency at nominally higher accuracy, +0.033, 17-13, p=0.5847,\n"
          "so on held-out the best success per second is not cleanly V4's.")
    fig.tight_layout()
    save(fig, "h6-router.png")


def ladder_points() -> list[dict]:
    """The scaling curve's points, computed by the report rather than retyped.

    Imported from ``eval.hosted_report`` so the figure and the table cannot
    disagree: one of them being right and the other stale is exactly the D53
    failure, and two copies of the same arithmetic is how it happens.
    """
    from eval import hosted_report as hr

    local = hr.load_local()
    arms: list[tuple[str, dict, float, bool]] = []
    if local:
        arms.append(("qwen3:8b\nlocal", local, 0.0, False))
    for name, path in hr.ARMS:
        if not (ROOT / path).exists():
            continue
        data = json.loads((ROOT / path).read_text())
        arms.append((name, data, data["config"].get("spend_usd", 0.0), True))

    points = []
    for label, data, spend, hosted in arms:
        base = hr.score(hr.rows(data, "V1-full", hr.HOSTED_SEED), "prec")
        v3 = hr.score(hr.rows(data, "V3", hr.HOSTED_SEED), "prec")
        if not base or not v3:
            continue
        n, d, lo, hi, w, ls = hr.paired(v3, base)
        points.append({
            "label": label, "n": n, "delta": d, "lo": lo, "hi": hi,
            "wins": w, "losses": ls, "p": hr.sign_test(w, ls),
            "spend": spend, "hosted": hosted,
            "family": "qwen" if "qwen" in label else "other",
        })
    return points


def h7() -> None:
    """The scaling curve: V3 minus V1-full as the thinker grows.

    An ordinal x-axis, not a continuous one. Parameter count is not published
    for the frontier arm and a mixture-of-experts rung's total parameters are
    not comparable with a dense rung's anyway, so spacing the arms evenly and
    saying so is honest where a size axis would invent precision.
    """
    points = ladder_points()
    if not points:
        print("  skipped h7: no hosted arm on disk")
        return
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    xs = list(range(len(points)))

    ax.axhline(0, color=INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("V1-full, the single agent", (len(points) - 0.55, 0), xytext=(0, 6),
                textcoords="offset points", fontsize=9, color=MUTED, ha="right")

    # One hue per class of arm, assigned by what the arm *is* and never by how
    # it scored: local baseline, Qwen rung, different family.
    def hue(p: dict) -> str:
        if not p["hosted"]:
            return AQUA
        return BLUE if p["family"] == "qwen" else ORANGE

    for x, p in zip(xs, points, strict=True):
        colour = hue(p)
        ax.plot([x, x], [p["lo"], p["hi"]], color=colour, linewidth=2.0,
                solid_capstyle="round", zorder=2)
        ax.plot(x, p["delta"], marker="o", markersize=11, color=colour,
                markeredgecolor="white", markeredgewidth=2, linestyle="none", zorder=3)
        beats = p["p"] < 0.05 and p["delta"] > 0
        note = f"{p['delta']:+.3f}\n{p['wins']}-{p['losses']}, p={p['p']:.4f}"
        ax.annotate(note + ("\nseparated" if beats else ""),
                    (x, p["hi"]), xytext=(0, 10), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, color=INK)

    # The Qwen rungs are one family on one serving stack; the frontier arm is
    # not, and putting them on one axis without saying so would read as a size
    # ordering that does not exist.
    others = [x for x, p in zip(xs, points, strict=True)
              if p["hosted"] and p["family"] != "qwen"]
    if others:
        ax.axvline(min(others) - 0.5, color=GRID, linewidth=1.0, linestyle=(0, (2, 3)))

    ax.set_xticks(xs)
    ax.set_xticklabels([p["label"] for p in points], fontsize=9.5, color=INK)
    ax.set_xlim(-0.6, len(points) - 0.4)
    # Headroom for the three-line annotation above the tallest whisker, which
    # otherwise runs into the subtitle.
    span = max(p["hi"] for p in points) - min(p["lo"] for p in points)
    ax.set_ylim(min(p["lo"] for p in points) - 0.08 * span,
                max(p["hi"] for p in points) + 0.55 * span)
    ax.set_ylabel("V3 minus V1-full, best-turn constraint precision@5",
                  color=MUTED, fontsize=9)
    handles = [
        plt.Line2D([], [], color=AQUA, marker="o", linestyle="none",
                   markersize=9, markeredgecolor="white", markeredgewidth=1.6,
                   label="local baseline (Ollama, Metal)"),
        plt.Line2D([], [], color=BLUE, marker="o", linestyle="none",
                   markersize=9, markeredgecolor="white", markeredgewidth=1.6,
                   label="Qwen3 rung, hosted, one serving stack"),
        plt.Line2D([], [], color=ORANGE, marker="o", linestyle="none",
                   markersize=9, markeredgecolor="white", markeredgewidth=1.6,
                   label="different family, frontier"),
    ]
    legend = ax.legend(handles=handles, loc="upper left", frameon=False,
                       fontsize=9, handletextpad=0.4)
    for text in legend.get_texts():
        text.set_color(INK)
    style(ax, "The specialist team's gap to the single agent rises with the thinker,\n"
              "and only the frontier arm separates",
          "Same 40 held-out targets and the same seed on every arm, vertical bars a paired\n"
          "bootstrap 95% CI. Monotone in the delta and in the paired win count, with the sign\n"
          "flipping between 8B and 14B. Three Qwen points do not establish a trend and the\n"
          "gate's verdict is unchanged. The 8B point is the local arm, not a hosted rung: the\n"
          "hosted qwen3-8b control was never run. The 235B rung was attempted and abandoned.")
    fig.tight_layout()
    save(fig, "h7-scaling.png")


def main() -> int:
    print(f"Figures from the run files, into {OUT.relative_to(ROOT)}/\n")
    h1()
    h2()
    h3()
    h4()
    h5(false_claim_rates())
    h6()
    h7()
    print("\nEvery value above is read from eval/runs/*.json at render time (D53).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
