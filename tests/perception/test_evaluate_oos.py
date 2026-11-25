"""The OOS evaluation also scores the *deployed* RegimePredictor (frozen training
centroids), not only a KMeans re-fit on the OOS latents. Skips without a trained
encoder (artifacts are gitignored / regenerable via `lob_core --mode synthetic`)."""
from __future__ import annotations

from pathlib import Path

import pytest

_W = Path("artifacts/lob_encoder.safetensors")
_L = Path("artifacts/latents.npz")
_RM = Path("artifacts/regime_model.npz")

pytestmark = pytest.mark.skipif(
    not (_W.exists() and _L.exists()),
    reason="no trained encoder (run `lob_core --mode synthetic` first)")


def test_deployed_predictor_is_none_without_regime_model(tmp_path):
    from kairos.perception.regime.evaluate import evaluate_oos
    r = evaluate_oos(seed=13, n_steps=1500, regime_model=str(tmp_path / "missing.npz"))
    assert r["deployed_predictor"] is None
    assert "not loadable" in r["deployed_predictor_unavailable"]
    assert "oos_adjusted_rand_index" in r          # KMeans-refit metrics unchanged


@pytest.mark.skipif(not _RM.exists(), reason="no fitted regime model")
def test_deployed_predictor_metrics_reported():
    from kairos.perception.regime.evaluate import evaluate_oos
    r = evaluate_oos(seed=13, n_steps=1500)
    dp = r["deployed_predictor"]
    assert dp is not None, r.get("deployed_predictor_unavailable")
    assert 0.0 <= dp["accuracy"] <= 1.0
    assert -1.0 <= dp["adjusted_rand_index"] <= 1.0
    assert "deployed_predictor_unavailable" not in r
