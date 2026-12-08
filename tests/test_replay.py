"""The replay viewer, exercised without a run file, a catalogue or an image.

The viewer's whole job is to be a second renderer of numbers the gate already
computes, so the thing worth testing is that it cannot disagree with the gate:
same metric, same page depth, same seed restriction. Everything is synthetic
here for the usual reason -- the suite must stay runnable on a clone with no
``eval/runs`` and no weights, and ``eval/runs`` is gitignored.
"""

from __future__ import annotations

import json

import pytest

fastapi = pytest.importorskip("fastapi", reason="needs the 'api' extra")
from fastapi.testclient import TestClient  # noqa: E402

from eval import hosted_report as hr  # noqa: E402
from eval import replay  # noqa: E402
from eval.query_sets import ItemAttributes  # noqa: E402
from eval.replay_server import Viewer, create_app  # noqa: E402

WANT = {"material": ["Suede"], "closure": ["Lace up"]}


def attrs(item_id: str, material: str, closure: str = "Lace up") -> ItemAttributes:
    return ItemAttributes(
        item_id=item_id,
        category="Shoes",
        sub_category="Sneakers and Athletic Shoes",
        gender=["Women"],
        material=[material],
        closure=[closure],
    )


ATTRIBUTES = {
    "good-1": attrs("good-1", "Suede"),
    "good-2": attrs("good-2", "Suede"),
    "bad-1": attrs("bad-1", "Leather"),
    "bad-2": attrs("bad-2", "Leather"),
    "bad-3": attrs("bad-3", "Canvas"),
}


def session(variant: str, target: str, pages: list[list[str]], seed: int = hr.HOSTED_SEED) -> dict:
    return {
        "architecture": variant,
        "target_id": target,
        "target_band": "easy",
        "seed": seed,
        "target_constraints": WANT,
        "satisfied_at": {"1": False, "5": True},
        "model_calls": 7,
        "turns": [
            {
                "turn": i + 1,
                "utterance": f"turn {i + 1}",
                "shown": page,
                "strategy": "search_text",
                "spoken": ["here you go"],
                "time_to_results": 1.5,
            }
            for i, page in enumerate(pages)
        ],
    }


def arm(label: str, sessions: list[dict], hosted: bool = True) -> replay.Arm:
    return replay.Arm(label, f"{label}-model", hosted, sessions)


def viewer() -> Viewer:
    strong = arm("strong", [session("V3", "t1", [["bad-1"], ["good-1", "good-2", "bad-1"]])])
    weak = arm("weak", [session("V3", "t1", [["bad-1"], ["bad-2", "bad-3"]])], hosted=False)
    return Viewer(arms={"strong": strong, "weak": weak}, attributes=ATTRIBUTES)


def test_the_page_score_is_the_gates_metric_not_a_second_implementation():
    """Two of three tiles match, so the page is 2/3 and not 2/5.

    ``constraint_precision_at_k`` divides by what was shown, not by k. A
    viewer that divided by 5 would quietly disagree with every number in the
    report on any short page.
    """
    view = replay.session_view(
        viewer().arms["strong"], "V3", "t1", ATTRIBUTES
    )
    # Rounded for display on the turn, exact on the session: the session
    # figure is the one the gate table compares, so it is never rounded here.
    assert view["turns"][1]["precision"] == 0.667
    assert view["best_page"] == pytest.approx(2 / 3)


def test_a_tile_says_whether_it_matches_so_the_score_can_be_checked_by_eye():
    view = replay.session_view(viewer().arms["strong"], "V3", "t1", ATTRIBUTES)
    tiles = view["turns"][1]["items"]
    assert [t["satisfies"] for t in tiles] == [True, True, False]
    assert [t["rank"] for t in tiles] == [1, 2, 3]


def test_the_grid_shows_exactly_the_page_that_is_scored():
    """Six shown, five scored, five rendered.

    The gate scores precision@5. A grid of ten beside a score computed from
    five invites the viewer to check the number against the wrong tiles.
    """
    long_page = ["good-1", "good-2", "bad-1", "bad-2", "bad-3", "good-1"]
    one = arm("one", [session("V3", "t1", [long_page])])
    view = replay.session_view(one, "V3", "t1", ATTRIBUTES)
    assert len(view["turns"][0]["items"]) == replay.K == 5
    assert view["turns"][0]["precision"] == pytest.approx(2 / 5)


def test_the_target_is_flagged_in_the_grid():
    one = arm("one", [session("V3", "good-1", [["bad-1", "good-1"]])])
    view = replay.session_view(one, "V3", "good-1", ATTRIBUTES)
    assert [t["is_target"] for t in view["turns"][0]["items"]] == [False, True]


def test_targets_are_ranked_by_the_gap_so_the_default_is_the_clearest_example():
    strong = arm("strong", [
        session("V3", "close", [["good-1", "bad-1"]]),
        session("V3", "wide", [["good-1", "good-2"]]),
    ])
    weak = arm("weak", [
        session("V3", "close", [["good-1", "bad-1"]]),
        session("V3", "wide", [["bad-1", "bad-2"]]),
    ])
    rows = replay.compare(strong, weak, "V3", "V3", ATTRIBUTES)
    assert [r["target_id"] for r in rows] == ["wide", "close"]
    assert rows[0]["gap"] == pytest.approx(1.0)
    assert rows[1]["gap"] == pytest.approx(0.0)


def test_only_targets_both_arms_ran_are_offered():
    strong = arm("strong", [session("V3", "shared", [["good-1"]]),
                            session("V3", "only-here", [["good-1"]])])
    weak = arm("weak", [session("V3", "shared", [["bad-1"]])])
    assert [r["target_id"] for r in replay.compare(strong, weak, "V3", "V3", ATTRIBUTES)] == [
        "shared"
    ]


def test_arms_are_restricted_to_the_one_seed_the_hosted_runs_used(tmp_path, monkeypatch):
    """A three-seed local arm beside a one-seed hosted one is not a comparison.

    The local held-out runs carry seeds 17, 18 and 19; every hosted rung ran
    seed 17 alone. Showing all three on one side would put more evidence on
    that side and invite the difference to be read as a result.
    """
    other = session("V3", "t1", [["good-1"]], seed=99)
    mine = session("V3", "t1", [["good-1"]])
    monkeypatch.setattr(hr, "load_local", lambda: {"sessions": [mine, other]})
    monkeypatch.setattr(hr, "ARMS", ())
    arms = replay.load_arms(root=tmp_path)
    assert [s["seed"] for s in arms["qwen3:8b (local)"].sessions] == [hr.HOSTED_SEED]


def test_an_arm_with_no_run_file_is_absent_rather_than_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(hr, "load_local", lambda: {})
    monkeypatch.setattr(hr, "ARMS", (("ghost", "eval/runs/hosted-ghost.json"),))
    assert replay.load_arms(root=tmp_path) == {}


def test_the_viewer_serves_both_arms_and_a_ranked_target_list():
    client = TestClient(create_app(viewer()))
    arms = client.get("/api/arms").json()["arms"]
    assert {a["label"] for a in arms} == {"strong", "weak"}
    assert arms[0]["variants"] == ["V3"]

    targets = client.get(
        "/api/compare?left=strong&right=weak&left_variant=V3&right_variant=V3"
    ).json()["targets"]
    assert targets[0]["target_id"] == "t1"
    assert targets[0]["gap"] > 0


def test_a_session_round_trips_through_the_api():
    client = TestClient(create_app(viewer()))
    view = client.get("/api/session?arm=strong&variant=V3&target=t1").json()
    assert view["thinker"] == "strong-model"
    assert view["turns"][1]["items"][0]["satisfies"] is True


def test_an_unknown_arm_or_target_is_a_404_not_a_crash():
    client = TestClient(create_app(viewer()))
    assert client.get("/api/session?arm=nope&variant=V3&target=t1").status_code == 404
    assert client.get("/api/session?arm=strong&variant=V3&target=nope").status_code == 404
    assert client.get("/api/compare?left=nope&right=weak").status_code == 404


def test_an_image_is_404_rather_than_a_crash_when_there_is_no_catalogue():
    """The viewer runs with run files and no catalogue, and says so in holes.

    A missing picture must not take the page down: the judgement being
    demonstrated is in the tile's words, and the words are already there.
    """
    client = TestClient(create_app(viewer()))
    assert client.get("/api/image/good-1.jpg").status_code == 404


def test_every_architecture_is_offered_from_one_batch_not_only_the_parity_three(tmp_path):
    """V0 to V4 from the held-out files, restricted to the one shared seed.

    The ladder arms carry three variants because that is what the hosted
    money bought. The other question people ask of this project is what the
    five architectures do differently, and the run files answer it already.
    Written to a temporary root so the suite stays runnable on a clone with
    no ``eval/runs``.
    """
    runs = tmp_path / "eval" / "runs"
    runs.mkdir(parents=True)
    for variant in ("V0", "V4"):
        payload = {
            "sessions": [
                session(variant, "t1", [["good-1"]]),
                session(variant, "t2", [["bad-1"]], seed=hr.HOSTED_SEED + 1),
            ]
        }
        (runs / f"heldout-{variant}.json").write_text(json.dumps(payload))

    loaded = replay.load_all_variants(tmp_path)
    assert {s["architecture"] for s in loaded} == {"V0", "V4"}
    # The off-seed session is dropped, so a six-variant arm is still paired on
    # target the way the gate's own comparisons are.
    assert {s["seed"] for s in loaded} == {hr.HOSTED_SEED}


def test_a_missing_batch_leaves_the_arm_absent_rather_than_empty(tmp_path):
    assert replay.load_all_variants(tmp_path) == []


def test_each_arm_publishes_the_variants_it_actually_ran():
    """The viewer fills its menus from this, so a fixed list would offer a
    variant the selected arm never ran and the comparison would come back
    empty with nothing on screen to say why."""
    every = arm("every", [
        session("V0", "t1", [["bad-1"]]),
        session("V3", "t1", [["good-1"]]),
        session("V4", "t1", [["good-2"]]),
    ], hosted=False)
    client = TestClient(create_app(Viewer(arms={"every": every}, attributes=ATTRIBUTES)))
    published = client.get("/api/arms").json()["arms"]
    assert published[0]["variants"] == ["V0", "V3", "V4"]
