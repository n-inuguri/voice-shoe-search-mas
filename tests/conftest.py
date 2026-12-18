"""Shared guards for the test suite.

Most of the suite runs on fakes and needs nothing on disk, which is deliberate:
the dataset is large, licensed for academic use only, and built by hand per the
README, so a contributor who has only cloned the repository should still get a
green run. A handful of tests genuinely exercise the real catalogue. They ask
for the ``catalogue`` fixture and skip when it is absent, rather than failing
and making a clean checkout look broken.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from shoesearch.config import Config


@pytest.fixture
def catalogue() -> Path:
    """The built catalogue database, or a skip when it has not been built."""
    path = Config().paths.db_path
    if not path.exists():
        pytest.skip(f"needs {path}, which the README explains how to build")
    return path
