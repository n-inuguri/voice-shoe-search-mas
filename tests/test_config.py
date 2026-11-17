"""Config is read by every component, so its load order is worth a test."""

from pathlib import Path

import pytest

from shoesearch.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, load_config


def test_defaults_load_without_a_file(tmp_path: Path) -> None:
    config = load_config(path=tmp_path / "missing.toml", env={})
    assert config == Config(paths=Config().paths.resolved())
    assert config.seed == 17


def test_shipped_config_parses() -> None:
    config = load_config(env={})
    assert DEFAULT_CONFIG_PATH.exists()
    assert config.seed == 17
    assert set(config.embedding.models) == {"fashion", "baseline"}


def test_baseline_is_the_checkpoint_marqo_was_tuned_from() -> None:
    """D5: a mismatched backbone would confound H1."""
    models = load_config(env={}).embedding.models
    assert models["fashion"].open_clip_model == "hf-hub:Marqo/marqo-fashionCLIP"
    assert models["fashion"].pretrained_or_none is None
    assert models["baseline"].open_clip_model == "ViT-B-16"
    assert models["baseline"].pretrained == "laion2b_s34b_b88k"


def test_relative_paths_anchor_to_the_project_root() -> None:
    paths = load_config(env={}).paths
    assert paths.db_path == PROJECT_ROOT / "data" / "catalogue.sqlite"
    assert paths.db_path.is_absolute()


def test_absolute_paths_are_left_alone(tmp_path: Path) -> None:
    config = load_config(env={"SHOESEARCH_PATHS__DB_PATH": str(tmp_path / "c.sqlite")})
    assert config.paths.db_path == tmp_path / "c.sqlite"


def test_env_overrides_scalars() -> None:
    config = load_config(env={"SHOESEARCH_SEED": "123", "SHOESEARCH_EMBEDDING__BATCH_SIZE": "8"})
    assert config.seed == 123
    assert config.embedding.batch_size == 8


def test_env_overrides_a_list() -> None:
    config = load_config(env={"SHOESEARCH_RETRIEVAL__RECALL_KS": "1,10"})
    assert config.retrieval.recall_ks == (1, 10)


def test_env_can_reach_into_a_model_spec() -> None:
    config = load_config(env={"SHOESEARCH_EMBEDDING__MODELS__BASELINE__PRETRAINED": "openai"})
    assert config.embedding.models["baseline"].pretrained == "openai"
    # Untouched neighbours survive the overlay.
    assert config.embedding.models["fashion"].label == "marqo-fashionclip"


def test_unknown_keys_are_ignored(tmp_path: Path) -> None:
    """Future milestones add sections; an old reader must not crash on them."""
    path = tmp_path / "c.toml"
    path.write_text('seed = 1\n[speech]\nmodel = "small"\n')
    assert load_config(path=path, env={}).seed == 1


def test_recall_ks_from_toml_is_a_tuple() -> None:
    assert load_config(env={}).retrieval.recall_ks == (1, 5, 10, 50)


def test_bad_scalar_is_an_error_not_a_silent_default() -> None:
    with pytest.raises(ValueError):
        load_config(env={"SHOESEARCH_SEED": "not-a-number"})
