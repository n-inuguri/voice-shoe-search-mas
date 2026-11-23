"""A local Ollama backend for the model router.

The first backend that is not a stand-in. Until now V1 ran ``FakeLLM``,
which echoes a canned reply, so no V0-versus-V1 number meant anything about
agents (M1's standing caveat).

Talks to Ollama's HTTP API with ``urllib`` from the standard library rather
than adding ``httpx``: it is one JSON POST to localhost, and the project
does not add a dependency for that.

**Thinking models need handling, not ignoring.** ``qwen3`` emits a
``<think>`` block before its answer. Left alone it wrecks V1 twice over: the
tool-call parser sees reasoning prose instead of JSON, and the spoken reply
gets a paragraph of deliberation read aloud to the shopper. Ollama exposes
``think`` as a request field, and the block is also stripped defensively,
because a model that ignores the flag should degrade rather than break.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any

from shoesearch.llm.router import ModelResponse

#: Ollama's default. Overridden from config, never hard-coded at a call site.
DEFAULT_HOST = "http://localhost:11434"

#: Reasoning blocks, which are the model talking to itself.
_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
#: A block the *prompt* opened, so only its closing tag comes back. Qwen3's
#: 2507 Thinking checkpoints have no ``/no_think`` branch in their chat
#: template: it ends every prompt with a literal ``<think>``, and the model
#: resumes inside it. Reasoning then arrives with no opening tag to find.
_THINK_CLOSE = re.compile(r"^.*?</think>\s*", re.DOTALL | re.IGNORECASE)
#: An unterminated block: the model started reasoning and hit the token cap.
_THINK_OPEN = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove ``<think>`` blocks, however the tags fall.

    Three shapes, and only the first is the obvious one. A matched pair is
    easy. A model cut off mid-thought leaves an opening tag and no closing
    one, and a parser handling only the pair hands the whole monologue to the
    shopper. A model whose template opened the block leaves a *closing* tag
    and no opening one -- which is how a talker candidate came to be measured
    at 62 s of its own deliberation, scored as six multi-sentence replies and
    two invented specifics.

    Order is load-bearing: pairs go first, so a lone ``</think>`` afterwards
    is unambiguously one the prompt opened.
    """
    text = _THINK_CLOSE.sub("", _THINK.sub("", text))
    return _THINK_OPEN.sub("", text).strip()


class OllamaUnavailable(RuntimeError):
    """Ollama is not running, or the model is not pulled.

    Its own class because the demo and the API turn it into one actionable
    sentence rather than a stack trace: this is the failure a reader of the
    repository is most likely to hit first.
    """


class OllamaBackend:
    """One Ollama model, behind the router's ``LLMBackend`` protocol."""

    def __init__(
        self,
        model: str,
        host: str = DEFAULT_HOST,
        timeout_s: float = 120.0,
        think: bool = False,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.name = model
        self.model = model
        self.host = host.rstrip("/")
        self.timeout_s = timeout_s
        self.think = think
        #: Sampling options. ``temperature=0`` by default: this is a
        #: measurement platform, and a variant that answers differently on
        #: each run cannot be compared with anything. Seeds live in config.
        self.options = {"temperature": 0.0, **(options or {})}

    def complete(self, prompt: str, **options: object) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": self.think,
            "options": {**self.options, **options},
        }
        started = time.perf_counter()
        body = self._post("/api/generate", payload)
        latency = time.perf_counter() - started

        text = strip_thinking(str(body.get("response", "")))
        return ModelResponse(
            text=text,
            model=str(body.get("model", self.model)),
            # Ollama's own counts, not our crude estimate: these end up in
            # published figures, so they have to come from the server.
            prompt_tokens=int(body.get("prompt_eval_count", 0)),
            completion_tokens=int(body.get("eval_count", 0)),
            latency_s=latency,
        )

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(  # noqa: S310 - fixed localhost scheme
            f"{self.host}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:  # noqa: S310
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:200]
            if error.code == 404:
                raise OllamaUnavailable(
                    f"Ollama has no model {self.model!r}. Pull it with:\n  ollama pull {self.model}"
                ) from error
            raise OllamaUnavailable(f"Ollama returned {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise OllamaUnavailable(
                f"Cannot reach Ollama at {self.host}. Start it with:\n  ollama serve"
            ) from error

    def available(self) -> bool:
        """Is the server up and this model pulled? Never raises."""
        try:
            with urllib.request.urlopen(  # noqa: S310
                f"{self.host}/api/tags", timeout=5.0
            ) as response:
                tags = json.loads(response.read())
        except Exception:  # noqa: BLE001 - any failure means "no"
            return False
        names = {str(m.get("name", "")) for m in tags.get("models", [])}
        # Ollama reports "qwen3:8b"; a bare "qwen3" means its default tag.
        return self.model in names or any(n.split(":")[0] == self.model for n in names)

    def warm(self) -> float:
        """Load the weights before a turn needs them.

        The same lesson as the CLIP encoder: a first call that pays a model
        load inside a turn makes the turn look slow and the steady state
        invisible. Ollama keeps a model resident for a few minutes after use,
        so one empty generate at startup moves the load out of turn one.
        """
        started = time.perf_counter()
        self._post("/api/generate", {"model": self.model, "prompt": "", "stream": False})
        return time.perf_counter() - started
