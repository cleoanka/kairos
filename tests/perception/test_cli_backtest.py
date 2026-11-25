"""`perceive backtest --regime`: execution acts on the perceived regime by default.

The dataset's ``regime`` column is the synthetic oracle label, or
LIVE_REGIME_UNKNOWN (-1) on recorded Bybit data, where no strategy arm sees
TOXIC and the maker quotes unvetoed. The default ``perceived`` mode must replace
it with what System 1 perceives; ``ground-truth`` keeps the label-driven run.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import kairos.bridge.execution_link as exec_link
import kairos.perception.regime.predict as predict_mod
from kairos.perception import cli
from kairos.perception.synthetic.generate import generate

TOXIC = 2


class _AllToxic:
    def predict_features(self, X):
        return np.full(len(X), TOXIC, dtype=np.int64)


@pytest.fixture
def unknown_regime_parquet(tmp_path, monkeypatch):
    path = tmp_path / "recorded.parquet"
    generate(n_steps=200, seed=4).assign(regime=-1).to_parquet(path)  # as ingest writes
    monkeypatch.chdir(tmp_path)   # _run_backtest writes artifacts/ into the CWD
    return path


def _report(tmp_path):
    return json.loads((tmp_path / "artifacts" / "backtest.json").read_text())


def test_default_perceived_toxic_market_stands_aside(unknown_regime_parquet, tmp_path,
                                                     monkeypatch, capsys):
    monkeypatch.setattr(predict_mod.RegimePredictor, "load",
                        classmethod(lambda cls, *a, **k: _AllToxic()))
    assert cli.main(["backtest", "--data", str(unknown_regime_parquet)]) == 0
    rep = _report(tmp_path)
    assert rep["fills"] == 0
    assert rep["final_inventory"] == 0.0
    assert "regime source: perceived (trained RegimePredictor)" in capsys.readouterr().out


def test_perceived_falls_back_to_causal_heuristic_without_predictor(
        unknown_regime_parquet, tmp_path, monkeypatch, capsys):
    def _no_model(cls, *a, **k):
        raise FileNotFoundError("artifacts/lob_encoder.safetensors")

    monkeypatch.setattr(predict_mod.RegimePredictor, "load", classmethod(_no_model))
    monkeypatch.setattr(exec_link, "perceive_regimes",
                        lambda df, **k: np.full(len(df), TOXIC, dtype=np.int64))
    assert cli.main(["backtest", "--data", str(unknown_regime_parquet),
                     "--regime", "perceived"]) == 0
    assert _report(tmp_path)["fills"] == 0
    assert "causal heuristic perceive_regimes" in capsys.readouterr().out


def test_ground_truth_keeps_label_driven_behaviour(unknown_regime_parquet, tmp_path,
                                                   monkeypatch, capsys):
    def _must_not_load(cls, *a, **k):
        raise AssertionError("ground-truth mode must not perceive")

    monkeypatch.setattr(predict_mod.RegimePredictor, "load", classmethod(_must_not_load))
    assert cli.main(["backtest", "--data", str(unknown_regime_parquet),
                     "--regime", "ground-truth"]) == 0
    # regime=-1 is never TOXIC, so the unvetoed maker trades.
    assert _report(tmp_path)["fills"] > 0
    assert "dataset 'regime' column" in capsys.readouterr().out
