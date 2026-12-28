"""D-062 regression: the full D-027 posterior suite, re-run with pronunciation variants on.

Every test of ``test_acoustic_posterior_d027.py`` (all six identical-Ayah pairs: T1, T2,
T2-skip, T2-restart, rule 1, rule 2, U6) runs again here with the aligner built with
``word_variants=word_variant_ids`` (P2). The frozen suite itself is unchanged and still runs
without variants. Synthetic frames: this checks the logic, not a real model.
"""

from __future__ import annotations

import functools

import pytest

import ml.tests.posterior_script as posterior_script
from ml.acoustic.posterior_aligner import PosteriorAligner
from ml.acoustic.pronunciation_variants import word_variant_ids
from ml.tests.test_acoustic_posterior_d027 import *  # noqa: F403  (re-collect every test)
from ml.tests.test_acoustic_posterior_d027 import juz30  # noqa: F401  (fixture)


@pytest.fixture(autouse=True)
def _variants_on(monkeypatch):
    monkeypatch.setattr(
        posterior_script,
        "PosteriorAligner",
        functools.partial(PosteriorAligner, word_variants=word_variant_ids),
    )
