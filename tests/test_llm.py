"""The Ollama backend's handling of models that think out loud.

A reasoning block that reaches a caller is not a cosmetic problem. V1's tool
parser reads the reply as JSON and sees deliberation prose; the spoken reply
reads a paragraph of it aloud. So the stripping is defensive on purpose --
the ``think`` request field should make it unnecessary, and twice now a model
has ignored or lacked that switch.
"""

from __future__ import annotations

from shoesearch.llm.ollama import strip_thinking


def test_a_matched_block_goes() -> None:
    assert strip_thinking("<think>hmm, leather</think>Leather boots it is.") == (
        "Leather boots it is."
    )


def test_an_unterminated_block_goes_too() -> None:
    """Cut off mid-thought: an opening tag and no closing one."""
    assert strip_thinking("Sure.<think>now, which material did they") == "Sure."


def test_a_block_the_prompt_opened_goes_as_well() -> None:
    """The case that cost a day of talker measurement.

    Qwen3's 2507 Thinking checkpoints have no ``/no_think`` branch: the chat
    template ends every prompt with a literal ``<think>``, so the model
    resumes inside the block and its reasoning arrives with only a closing
    tag. Both other patterns look right past it.
    """
    response = 'We are a shop assistant. The shopper said: "in suede"\n</think>\nIn suede, got it.'
    assert strip_thinking(response) == "In suede, got it."


def test_a_reply_with_no_tags_is_untouched() -> None:
    assert strip_thinking("  In suede, got it.  ") == "In suede, got it."


def test_nothing_but_thinking_leaves_nothing() -> None:
    """Better an empty reply than a monologue; V2's talker has a fallback line."""
    assert strip_thinking("<think>still deciding</think>") == ""
    assert strip_thinking("deliberating\n</think>") == ""
