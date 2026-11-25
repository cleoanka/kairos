"""Tests for the web dashboard data builder (Component: web UI). The dashboard is
a monitor (no orders); these check the engine produces a valid bundle."""
from __future__ import annotations

import json

import numpy as np
import pytest

from kairos.perception.execution.risk import RiskGate
from kairos.perception.execution.simulator import run_backtest
from kairos.perception.schema import N_LEVELS
from kairos.perception.strategy.avellaneda import AvellanedaStoikovMaker
from kairos.perception.synthetic.generate import generate
from kairos.perception.web import build as web_build
from kairos.perception.web.build import (
    WEB_DIR,
    _align_to_rows,
    build_dashboard_data,
    write_bundle,
)


def _reference_snap_fields(df):
    """The original per-row (``df.iloc[i]`` + label-lookup) snapshot fields, kept
    verbatim so the vectorized builder stays bit-identical to it."""
    out = []
    for i in range(len(df)):
        row = df.iloc[i]
        out.append({
            "mid": round(float(row["mid"]), 2),
            "bpx": [round(float(row[f"bid_px_{k}"]), 1) for k in range(N_LEVELS)],
            "bsz": [round(float(row[f"bid_sz_{k}"]), 1) for k in range(N_LEVELS)],
            "apx": [round(float(row[f"ask_px_{k}"]), 1) for k in range(N_LEVELS)],
            "asz": [round(float(row[f"ask_sz_{k}"]), 1) for k in range(N_LEVELS)],
            "cxl": round(sum(float(row[f"bid_cxl_{k}"]) + float(row[f"ask_cxl_{k}"])
                             for k in range(N_LEVELS)), 1),
            "tf": round(float(row["trade_buy"] - row["trade_sell"]), 1),
        })
    return out


def test_index_html_ships_with_the_package():
    assert (WEB_DIR / "index.html").exists()


def test_dashboard_data_structure():
    d = build_dashboard_data(n=60, seed=4)
    assert d["snapshots"]
    s0 = d["snapshots"][0]
    for key in ("mid", "bpx", "bsz", "apx", "asz", "cxl", "tf", "rt", "rp", "pnl", "inv"):
        assert key in s0
    assert len(s0["bsz"]) == 10 and len(s0["apx"]) == 10
    assert set(d["regime_names"]) == {"0", "1", "2"}
    assert "bridge_read_ns" in d["metrics"]


def test_write_bundle_creates_servable_files(tmp_path):
    out = write_bundle(tmp_path, n=40, seed=4)
    assert (out / "index.html").exists()
    data = json.loads((out / "dashboard_data.json").read_text())
    assert len(data["snapshots"]) == 40


@pytest.mark.parametrize("port", [99999, 70000, 0, -1])
def test_serve_rejects_out_of_range_port_cleanly(port, monkeypatch, capsys):
    """An out-of-range port must yield the same clean message + non-zero exit as
    a port-in-use, not an uncaught OverflowError — and must not waste the build."""
    def _boom(*a, **k):
        raise AssertionError("write_bundle ran before the port was validated")
    monkeypatch.setattr(web_build, "write_bundle", _boom)
    rc = web_build.serve(port=port, open_browser=False)
    assert rc == 1
    assert "could not start server" in capsys.readouterr().out


@pytest.mark.parametrize("port", [1, 8000, 65535])
def test_serve_accepts_in_range_port(port, monkeypatch):
    """The guard must not reject valid ports: an in-range port passes validation
    and proceeds to build + bind (bind stubbed so no socket is opened)."""
    monkeypatch.setattr(web_build, "write_bundle", lambda *a, **k: None)

    class _FakeServer:
        def __init__(self, *a, **k):
            pass  # a successful "bind"

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def serve_forever(self):
            raise KeyboardInterrupt  # stop the loop cleanly → return 0

    monkeypatch.setattr(web_build.socketserver, "TCPServer", _FakeServer)
    assert web_build.serve(port=port, open_browser=False) == 0


def test_snapshots_bit_identical_to_per_row_reference():
    """The vectorized (numpy-first) snapshot fields must match the original
    per-row ``df.iloc`` reference exactly — same values, same JSON."""
    for seed in (0, 4, 17):
        for n in (7, 60, 233):
            d = build_dashboard_data(n=n, seed=seed)
            ref = _reference_snap_fields(generate(n_steps=n, seed=seed))
            got = [{k: s[k] for k in ("mid", "bpx", "bsz", "apx", "asz", "cxl", "tf")}
                   for s in d["snapshots"]]
            assert json.dumps(got) == json.dumps(ref), f"seed={seed} n={n}"


@pytest.mark.parametrize("good, expect", [
    ([True, True, True], [10.0, 20.0, 30.0]),                 # nothing skipped → 1:1
    ([True, False, True], [10.0, 10.0, 20.0]),                # middle skip carries fwd
    ([False, True, True], [0.0, 10.0, 20.0]),                 # leading skip → 0.0
    ([True, True, False], [10.0, 20.0, 20.0]),                # trailing skip carries fwd
    ([False, False, True], [0.0, 0.0, 10.0]),                 # consecutive leading skips
])
def test_align_to_rows_scatters_and_carries_forward(good, expect):
    """Every direction of skip: a per-finite-row curve re-expands to one value per
    df row, carrying the last mark across skips (leading skips → 0.0), so the result
    is len(good) long and index-aligned with the snapshots."""
    curve = [10.0, 20.0, 30.0][:sum(good)]
    assert _align_to_rows(curve, np.array(good)) == expect


def test_pnl_inventory_stay_aligned_after_non_finite_snapshot(monkeypatch):
    """A non-finite book row makes run_backtest's pnl/inv curves one element SHORTER
    than len(df) (it skips the corrupt row before marking). The dashboard must still
    pair snapshot i with pnl[i]/inv[i]: the corrupt row carries the prior mark
    forward, nothing after it shifts, and the last row is not a spurious 0.0."""
    orig = generate

    def _with_nan_mid(n_steps=500, seed=4):
        df = orig(n_steps=n_steps, seed=seed).copy()
        df.loc[df.index[5], "mid"] = np.nan   # one-sided/NaN book, as on real Bybit
        return df

    monkeypatch.setattr(web_build, "generate", _with_nan_mid)
    snaps = build_dashboard_data(n=20, seed=4)["snapshots"]

    # No row dropped: the corrupt snapshot still renders (mid NaN), pnl/inv aligned.
    assert len(snaps) == 20

    df = _with_nan_mid(n_steps=20, seed=4)
    bt = run_backtest(df, AvellanedaStoikovMaker(), RiskGate())
    good = np.isfinite(df[["mid", "bid_px_0", "ask_px_0"]].to_numpy()).all(axis=1)
    assert len(bt["pnl_curve"]) == int(good.sum()) < len(df)   # curve is shorter

    pnl = _align_to_rows(bt["pnl_curve"], good)
    inv = _align_to_rows(bt["inv_curve"], good)
    for i in range(len(snaps)):
        assert snaps[i]["pnl"] == round(float(pnl[i]), 1)
        assert snaps[i]["inv"] == round(float(inv[i]), 2)

    # Corrupt row 5 carries row 4's mark forward — not a later snapshot's PnL …
    assert snaps[5]["pnl"] == snaps[4]["pnl"]
    # … and the last row keeps its real PnL instead of the pre-fix spurious 0.0.
    assert snaps[-1]["pnl"] == round(float(bt["pnl_curve"][-1]), 1)
    assert snaps[-1]["pnl"] != 0.0


def test_dashboard_pnl_executes_on_perceived_regime_not_label(monkeypatch):
    # Review finding: run_backtest read the df's ``regime`` column, i.e. the
    # synthetic oracle label, or LIVE_REGIME_UNKNOWN (-1) on real data, where the
    # maker quotes with no TOXIC veto. A perceived all-TOXIC market must stand aside.
    import kairos.perception.regime.predict as predict_mod

    real_generate = web_build.generate

    def _unknown_labels(*a, **k):
        return real_generate(*a, **k).assign(regime=-1)   # as ingest writes on Bybit

    class _AllToxic:
        def predict_features(self, X):
            return np.full(len(X), 2, dtype=np.int64)       # Regime.TOXIC

    monkeypatch.setattr(web_build, "generate", _unknown_labels)
    monkeypatch.setattr(predict_mod.RegimePredictor, "load",
                        classmethod(lambda cls, *a, **k: _AllToxic()))
    d = build_dashboard_data(n=200, seed=4)
    assert d["predicted"] is True
    assert all(s["rp"] == 2 for s in d["snapshots"])
    assert all(s["pnl"] == 0.0 and s["inv"] == 0.0 for s in d["snapshots"])
