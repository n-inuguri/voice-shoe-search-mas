"""Typed configuration loaded from TOML, overridable by environment variables.

Framework-free on purpose: config is read by the model router, the retrieval
tools, the eval harness and every architecture, so it must not drag a
dependency into any of them.

Load order, lowest precedence first:

1. the dataclass defaults below,
2. ``config/default.toml`` (or the path given to :func:`load_config`),
3. environment variables prefixed ``SHOESEARCH_``, nested with ``__``.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin

ENV_PREFIX = "SHOESEARCH_"
NESTING_SEPARATOR = "__"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.toml"


@dataclass(frozen=True)
class Paths:
    """Filesystem layout. Relative paths resolve against the project root."""

    data_dir: Path = Path("data")
    raw_dir: Path = Path("data/raw")
    cache_dir: Path = Path("data/cache")
    index_dir: Path = Path("data/indexes")
    db_path: Path = Path("data/catalogue.sqlite")

    def resolved(self) -> Paths:
        """Return a copy with every relative path anchored to the project root."""
        anchored = {f.name: _anchor(getattr(self, f.name)) for f in fields(self)}
        return Paths(**anchored)


@dataclass(frozen=True)
class CatalogueConfig:
    base_url: str = "https://vision.cs.utexas.edu/projects/finegrained/utzap50k"
    images_archive: str = "ut-zap50k-images-square.zip"
    metadata_archive: str = "ut-zap50k-data.zip"


@dataclass(frozen=True)
class ModelSpec:
    """One open_clip checkpoint.

    ``pretrained`` is empty for ``hf-hub:`` models, which carry their weights
    in the hub repo itself.
    """

    label: str
    open_clip_model: str
    pretrained: str = ""

    @property
    def pretrained_or_none(self) -> str | None:
        return self.pretrained or None


@dataclass(frozen=True)
class EmbeddingConfig:
    batch_size: int = 64
    device: str = "auto"
    #: Image loading runs an order of magnitude faster than the GPU forward,
    #: so worker processes only add spawn overhead. Measured, see the notebook.
    num_workers: int = 0
    #: "fp32" or "fp16". fp16 is ~3.8x faster on MPS but changes the vectors,
    #: so the reported runs use fp32 unless an equivalence check says otherwise.
    precision: str = "fp32"
    models: dict[str, ModelSpec] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 10
    recall_ks: tuple[int, ...] = (1, 5, 10, 50)
    #: "numpy" rather than "faiss" by default: faiss and torch cannot share a
    #: process on this machine (D16). The faiss path is still selectable.
    backend: str = "numpy"
    #: Weight on the feedback text in S1 composition. 3.0 was chosen on the
    #: dev split by ``eval/alpha_sweep.py``, independently for both
    #: checkpoints; see the notebook entry for 2026-11-17.
    compose_alpha: float = 3.0


@dataclass(frozen=True)
class SpeechConfig:
    """Speech in and speech out. Every default here was measured, not guessed.

    The STT settings are D23, from ``experiments/whisper_model_choice.py`` over
    43 utterances **recorded by a real speaker**. They were D21's ``medium.en``
    until recorded audio replaced it; see the decision log for why the
    synthetic measurement preferred the larger checkpoint. The two that look
    like they could be anything are the two that matter most:

    ``device``
        ``"mps"``, not ``"cpu"`` and not ``"auto"``. CTranslate2's Metal
        backend is experimental, undocumented in the faster-whisper README,
        and **never** selected by ``"auto"`` -- but it is several times faster
        here. On CPU no configuration met the latency bar at an accuracy worth
        having.
    ``vad_filter``
        ``True``, and not negotiable. Every checkpoint invents text on silence
        -- "You", "Thank you." -- and push-to-talk hands it near-silence
        whenever the key is released a moment early. VAD suppressed all of it
        in every probe, synthetic and recorded alike.

    ``beam_size`` is **5**, which reversed twice before the measurement
    matched production. On synthetic speech a beam bought nothing, because
    there was nothing to be uncertain about. On a real voice, scored with VAD
    on, it is worth 5 points of turn-weighted accuracy for +70 ms -- and it is
    what turns "in suede", the single most common error at 9 of 179 turns,
    from a miss into a hit.
    """

    #: Whisper checkpoint. English-only: same size as the multilingual one,
    #: better English WER, and no language-detection pass.
    #:
    #: ``medium.en`` (D24). This was briefly ``small.en`` under D23, decided
    #: on a measurement taken with VAD **off** -- which the system never runs,
    #: since ``stt_vad_filter`` is mandatory. VAD trims audio before the
    #: encoder sees it, so it changes transcripts rather than only suppressing
    #: silence, and with it on ``medium.en`` leads by 5.6 points.
    stt_model: str = "medium.en"
    stt_device: str = "mps"
    stt_compute_type: str = "float16"
    stt_beam_size: int = 5
    stt_vad_filter: bool = True
    stt_language: str = "en"
    #: What Whisper expects. Anything else has to be resampled first.
    sample_rate: int = 16_000

    #: Kokoro voice and its matching language code (``a`` is American English).
    tts_voice: str = "af_heart"
    tts_lang_code: str = "a"
    tts_speed: float = 1.0
    #: Kokoro's native output rate, before any resampling.
    tts_sample_rate: int = 24_000

    #: Spoken at startup to warm each model. Short, in domain, and thrown away.
    warm_text: str = "a shoe"


@dataclass(frozen=True)
class LLMConfig:
    """The local model the agent variants think with.

    ``qwen3:8b``, measured against ``qwen2.5:3b`` on V1's own two prompts
    (D26). Both are affordable -- 1.1 s and 0.6 s for a turn's two calls,
    against an 8 s budget -- so the choice was made on behaviour, and the
    smaller model got the turn wrong in both halves: asked to refine with
    "something with a zipper" it called ``search_similar`` and dropped the
    zipper, then reported "only two shoes" when it had been handed ten. A
    confident false claim about the catalogue is the specific failure this
    project measures, so the 3b model is not a cheaper version of the 8b one.

    ``qwen3`` is a reasoning model and ``think`` is off: a ``<think>`` block
    breaks the tool-call parser and would be read aloud to the shopper.

    ``shopper_model`` is a **different family** on purpose (D8). A simulated
    shopper sharing a family with the system under test would flatter it.
    """

    model: str = "qwen3:8b"
    host: str = "http://localhost:11434"
    #: D8: the simulated shopper must not be the system's own model.
    #:
    #: Still the 11b despite using none of its vision weights, which cost
    #: 5.8 GB that the system under test needs. `llama3.2:3b` was tried as the
    #: text-only replacement and **rejected on behaviour** (D32): it ignored
    #: the target's attributes and invented real-world products -- "the Adidas
    #: Stan Smith sneakers", "those new Air Max sneakers" -- then abandoned
    #: every session within two turns. A simulated shopper that shops for a
    #: shoe the catalogue does not contain measures nothing.
    shopper_model: str = "llama3.2-vision:11b"
    #: V2's fast half. Small on purpose: it restates the request and never
    #: describes results, so it needs fluency rather than reasoning.
    #:
    #: Was ``qwen2.5:3b`` until D33 found that 3B is one of Qwen2.5's two
    #: non-Apache sizes. Measured against the talker bars
    #: (``experiments/talker_candidates.py``), the licence-clean replacement is
    #: also the better model: **211 ms against 292 ms, and no reply over one
    #: sentence against one in six**. Checked, because "qwen3" does not say
    #: whether a tag reasons -- ``qwen3:4b`` now serves a Thinking-2507
    #: checkpoint with no ``/no_think`` branch and a p50 of 71 s, while 1.7B
    #: and 8B are the April hybrids that honour the flag.
    talker_model: str = "qwen3:1.7b"
    #: Greedy. A variant that answers differently each run cannot be compared.
    temperature: float = 0.0
    #: The shopper is the one thing that **must** vary between runs. D8 asks
    #: for 3 runs per target; at temperature 0 those three are byte-identical,
    #: because the prompt is identical and decoding is greedy -- so the spread
    #: across seeds would be zero and every confidence interval would collapse
    #: to a point. That is false precision, not determinism. The system under
    #: test stays greedy; the input to it varies, which is what the repeats
    #: are for. Ollama's own ``seed`` option carries the session seed.
    shopper_temperature: float = 0.7
    timeout_s: float = 120.0


@dataclass(frozen=True)
class Config:
    seed: int = 17
    paths: Paths = field(default_factory=Paths)
    catalogue: CatalogueConfig = field(default_factory=CatalogueConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)


def load_config(
    path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Build a :class:`Config` from TOML plus environment overrides."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    data: dict[str, Any] = {}
    if config_path.exists():
        with config_path.open("rb") as handle:
            data = tomllib.load(handle)

    _apply_env_overrides(data, os.environ if env is None else env)
    config = _build(Config, data)
    return Config(
        seed=config.seed,
        paths=config.paths.resolved(),
        catalogue=config.catalogue,
        embedding=config.embedding,
        retrieval=config.retrieval,
        speech=config.speech,
        llm=config.llm,
    )


def _anchor(value: Path) -> Path:
    return value if value.is_absolute() else PROJECT_ROOT / value


def _apply_env_overrides(data: MutableMapping[str, Any], env: Mapping[str, str]) -> None:
    """Overlay ``SHOESEARCH_A__B=value`` onto ``data["a"]["b"]``, in place."""
    for raw_key, raw_value in env.items():
        if not raw_key.startswith(ENV_PREFIX):
            continue
        parts = [p.lower() for p in raw_key[len(ENV_PREFIX) :].split(NESTING_SEPARATOR) if p]
        if not parts:
            continue
        cursor: MutableMapping[str, Any] = data
        for part in parts[:-1]:
            existing = cursor.get(part)
            if not isinstance(existing, MutableMapping):
                existing = {}
                cursor[part] = existing
            cursor = existing
        cursor[parts[-1]] = raw_value


def _build(cls: type, data: Any) -> Any:
    """Instantiate a (possibly nested) dataclass from plain parsed data."""
    if not isinstance(data, Mapping):
        raise TypeError(f"expected a table for {cls.__name__}, got {type(data).__name__}")

    kwargs: dict[str, Any] = {}
    known = {f.name: f for f in fields(cls)}
    for key, value in data.items():
        spec = known.get(key)
        if spec is None:
            # Unknown keys are ignored rather than fatal: the TOML file is
            # shared with future milestones that add sections.
            continue
        kwargs[key] = _coerce(spec.type, value, f"{cls.__name__}.{key}")
    return cls(**kwargs)


def _coerce(annotation: Any, value: Any, where: str) -> Any:
    """Convert a parsed TOML or environment value to the annotated type."""
    if isinstance(annotation, str):
        annotation = _resolve_annotation(annotation)

    if is_dataclass(annotation):
        return _build(annotation, value)

    origin = get_origin(annotation)
    if origin is dict:
        _, value_type = get_args(annotation)
        if not isinstance(value, Mapping):
            raise TypeError(f"{where}: expected a table, got {type(value).__name__}")
        return {str(k): _coerce(value_type, v, f"{where}.{k}") for k, v in value.items()}
    if origin is tuple:
        (item_type, _) = get_args(annotation)
        items = value if isinstance(value, (list, tuple)) else _split_scalar_list(value)
        return tuple(_coerce(item_type, v, where) for v in items)
    if origin is list:
        (item_type,) = get_args(annotation)
        items = value if isinstance(value, (list, tuple)) else _split_scalar_list(value)
        return [_coerce(item_type, v, where) for v in items]

    if annotation is Path:
        return Path(str(value)).expanduser()
    if annotation is bool:
        return _to_bool(value, where)
    if annotation is int:
        return int(value)
    if annotation is float:
        return float(value)
    if annotation is str:
        return str(value)
    return value


def _resolve_annotation(annotation: str) -> Any:
    """Resolve a string annotation (from ``from __future__ import annotations``)."""
    namespace = {
        "Path": Path,
        "Paths": Paths,
        "CatalogueConfig": CatalogueConfig,
        "ModelSpec": ModelSpec,
        "EmbeddingConfig": EmbeddingConfig,
        "RetrievalConfig": RetrievalConfig,
        "SpeechConfig": SpeechConfig,
        "LLMConfig": LLMConfig,
        "dict": dict,
        "tuple": tuple,
        "list": list,
        "int": int,
        "str": str,
        "bool": bool,
        "float": float,
    }
    return eval(annotation, namespace)  # noqa: S307 - annotations are our own source


def _split_scalar_list(value: Any) -> list[str]:
    """Environment variables arrive as strings: ``"1,5,10"`` is a list."""
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _to_bool(value: Any, where: str) -> bool:
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{where}: cannot read {value!r} as a boolean")
