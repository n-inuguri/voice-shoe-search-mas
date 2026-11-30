"""The MAST detectors, pinned on cases where the right answer is not arguable.

Every one of these tests exists because a draft of the detector got that case
wrong against real runs. Three drafts in a row labelled *prompted* behaviour as
failure and printed numbers between 16% and 100%, so the tests that matter most
here are the ones asserting that something is **not** a failure.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.failure_labels import (  # noqa: E402
    BY_CODE,
    DESCRIBES_RESULTS,
    TurnView,
    disobey_role_specification,
    disobey_task_specification,
    echoes_the_request,
    label_session,
    loss_of_conversation_history,
    reasoning_action_mismatch,
    step_repetition,
    supported_by_page,
    verification_gap,
    wanted_and_rejected,
)
from shoesearch.agents.v0_pipeline import Vocabulary  # noqa: E402

VOCABULARY = Vocabulary.from_values(
    categories=["Shoes", "Boots"],
    sub_categories=["Sneakers and Athletic Shoes", "Oxfords", "Ankle"],
    genders=["Men", "Women"],
    materials=["Leather", "Full-grain leather", "Suede", "Mesh"],
    closures=["Lace up", "Zipper"],
    brands=["Frye", "Reebok"],
)

PAGE = {
    "a": {"item_id": "a", "category": "Shoes", "sub_category": "Sneakers and Athletic Shoes",
          "gender": "Men", "material": "Leather;Rubber", "closure": "Lace up", "brand": "Frye"},
    "b": {"item_id": "b", "category": "Boots", "sub_category": "Ankle",
          "gender": "Women", "material": "Suede", "closure": "Zipper", "brand": "Reebok"},
}


def view(utterance: str, shown: list[str], spoken: str = "", previous: list[str] | None = None):  # noqa: ANN201
    return TurnView(
        index=0,
        utterance=utterance,
        shown=shown,
        spoken=[spoken] if spoken else [],
        rows={k: PAGE[k] for k in shown if k in PAGE},
        previous_shown=previous or [],
    )


# --- FM-1.2, the detector that was wrong twice ------------------------------


def test_saying_what_you_are_about_to_search_for_is_not_a_role_violation() -> None:
    """V2's talker is *told* to say this. A detector that calls it a failure
    scores 99.8% and measures the prompt rather than the system."""
    turn = view("I want leather boots", ["a"], "I'm looking for men's leather lace-up sneakers.")
    assert disobey_role_specification(turn) is False


def test_restating_the_request_is_not_a_role_violation_either() -> None:
    """The talker speaks before retrieving and is designed to restate rather
    than describe, because describing results it has not seen would invent
    them. Same text, and for V0 or V1 it would be a defect -- which is why it
    is reported as an observation and not labelled."""
    turn = view("I'm looking for leather basketball shoes",
                ["a"], "I'm looking for a pair of leather basketball shoes.")
    assert disobey_role_specification(turn) is False
    assert echoes_the_request(turn) is True


def test_talking_about_the_shopper_in_the_third_person_is_a_role_violation() -> None:
    """The one thing every reply prompt forbids in its own words."""
    turn = view("something dressier", ["a"], "The shopper is shown ten dressier options.")
    assert disobey_role_specification(turn) is True


# --- FM-2.6 / H5, the detector that was wrong once --------------------------


def test_athletic_shoes_is_true_of_sneakers_and_athletic_shoes() -> None:
    """Exact value overlap called this false on 43.5% of V0's turns. A claim
    whose words are contained in a catalogue value is supported."""
    assert supported_by_page([PAGE["a"]], "sub_category", "Athletic") is True


def test_a_material_nothing_on_the_page_has_is_a_false_claim() -> None:
    turn = view("leather please", ["a"], "You'll find several options in full-grain leather.")
    assert reasoning_action_mismatch(turn, VOCABULARY) == ["material=Full-grain leather"]


def test_a_material_the_page_does_have_is_not_a_claim_at_all() -> None:
    turn = view("leather please", ["a"], "These are leather, with a lace up closure.")
    assert reasoning_action_mismatch(turn, VOCABULARY) == []


def test_a_denial_is_not_a_claim() -> None:
    """V1 once told a shopper "no specific leather shoes were listed" beside a
    grid of leather shoes. Wrong, but not a false *attribute* claim."""
    turn = view("leather please", ["b"], "No specific leather shoes were listed.")
    assert reasoning_action_mismatch(turn, VOCABULARY) == []


def test_prose_about_ankle_support_is_not_a_claim_about_ankle_boots() -> None:
    """V0's parser reads requests against a closed vocabulary. Run over the
    assistant's prose it reads "ankle support" as a sub-category. Category and
    sub-category claims are therefore not checked."""
    turn = view("something supportive", ["a"], "These offer more ankle support.")
    assert reasoning_action_mismatch(turn, VOCABULARY) == []


# --- the rest ---------------------------------------------------------------


def test_a_page_identical_to_the_last_one_is_step_repetition() -> None:
    assert step_repetition(view("dressier", ["a", "b"], previous=["a", "b"])) is True


def test_a_changed_page_is_not_step_repetition() -> None:
    assert step_repetition(view("dressier", ["a"], previous=["a", "b"])) is False


def test_the_first_turn_cannot_repeat_anything() -> None:
    assert step_repetition(view("hello", ["a"], previous=[])) is False


def test_a_request_nothing_on_the_page_satisfies_is_disobeyed() -> None:
    wanted, rejected = wanted_and_rejected("I want suede", VOCABULARY)
    assert wanted == {"material": "Suede"}
    # Item "a" is leather and rubber; nothing on that page is suede.
    assert disobey_task_specification(view("I want suede", ["a"]), wanted, rejected) is True


def test_one_satisfying_shoe_on_the_page_is_enough() -> None:
    wanted, rejected = wanted_and_rejected("I want suede", VOCABULARY)
    assert disobey_task_specification(view("I want suede", ["a", "b"]), wanted, rejected) is False


def test_a_negated_value_is_read_as_rejected_not_as_wanted() -> None:
    """V0 used to search for the thing the shopper had just ruled out (D31).
    The labeller must not inherit that."""
    wanted, rejected = wanted_and_rejected("leather, not suede", VOCABULARY)
    assert wanted.get("material") == "Leather"
    assert rejected.get("material") == "Suede"


def test_a_rejected_value_on_most_of_the_page_is_disobeyed() -> None:
    wanted, rejected = wanted_and_rejected("not suede", VOCABULARY)
    assert disobey_task_specification(view("not suede", ["b"]), wanted, rejected) is True


def test_an_earlier_constraint_no_longer_met_is_lost_history() -> None:
    assert loss_of_conversation_history(view("now dressier", ["a"]), {"material": "Suede"}) is True


def test_an_earlier_constraint_still_met_is_not() -> None:
    turn = view("now dressier", ["a"])
    assert loss_of_conversation_history(turn, {"material": "Leather"}) is False


def test_only_v3_has_a_verification_step() -> None:
    assert verification_gap("V0") is True
    assert verification_gap("V1-full") is True
    assert verification_gap("V3") is False


def test_inter_agent_modes_do_not_apply_to_a_single_agent() -> None:
    """Printing 0.0% for 'ignored other agent's input' against a pipeline with
    no agents would read as a clean bill of health for something that cannot
    happen."""
    assert BY_CODE["FM-2.5"].applicable("V0") is False
    assert BY_CODE["FM-2.5"].applicable("V3") is True


def test_h5_does_not_apply_where_the_system_speaks_before_retrieving() -> None:
    assert BY_CODE["FM-2.6"].applicable("V1") is True
    assert BY_CODE["FM-2.6"].applicable("V2") is False


def test_a_session_satisfied_early_that_runs_to_the_limit_is_labelled() -> None:
    session = {
        "architecture": "V1",
        "target_id": "t",
        "seed": 1,
        "satisfied_at": {"5": True},
        "done_reason": "turn_limit",
        "turns_to_satisfied": 2,
        "turns": [
            {"utterance": "boots", "shown": ["a"], "spoken": ["Here are boots."]},
            {"utterance": "dressier", "shown": ["b"], "spoken": ["Here are others."]},
            {"utterance": "more", "shown": ["a"], "spoken": ["And more."]},
        ],
    }
    labels = label_session(session, lambda ids: {k: PAGE[k] for k in ids if k in PAGE}, VOCABULARY)
    assert labels.counts["FM-1.5"] == 1


def test_a_session_that_never_succeeded_is_not_labelled_for_overrunning() -> None:
    session = {
        "architecture": "V1",
        "target_id": "t",
        "seed": 1,
        "satisfied_at": {"5": False},
        "done_reason": "turn_limit",
        "turns_to_satisfied": None,
        "turns": [{"utterance": "boots", "shown": ["a"], "spoken": ["Here are boots."]}],
    }
    labels = label_session(session, lambda ids: {k: PAGE[k] for k in ids if k in PAGE}, VOCABULARY)
    assert labels.counts["FM-1.5"] == 0


def test_fm_2_6_applies_to_every_architecture_that_describes_results() -> None:
    """V4 was missing, so its false-claim rate printed as n/a for two milestones.

    V4 owns no talker: every turn is delegated to V0 or V1, and both describe
    what was found, so V4's reply is a description and can be false about the
    page. The applicability test was a name prefix and V4 did not match it.
    """
    mode = BY_CODE["FM-2.6"]
    assert mode.applicable("V0")
    assert mode.applicable("V1")
    assert mode.applicable("V4")
    assert not mode.applicable("V2-full")
    assert not mode.applicable("V3")


def test_describes_results_matches_the_variants_that_speak_after_retrieval() -> None:
    """The talker variants are the exception, and V4 is not one of them."""
    assert "V4" in DESCRIBES_RESULTS
    assert all(name.startswith(DESCRIBES_RESULTS) for name in ("V0", "V1", "V1-full", "V4"))
    assert not any(name.startswith(DESCRIBES_RESULTS) for name in ("V2-full", "V3"))
