"""Tests for live ingestion (Component B): Bybit parsing, the live order book,
cancel-flow, and the async dispatch core driven by an offline Bybit-format
replay (no network, no exchange account)."""
from __future__ import annotations

import asyncio

import numpy as np

from kairos.perception.ingest.bybit import (
    DepthMsg,
    TradeMsg,
    build_subscribe,
    parse_message,
    synth_bybit_stream,
)
from kairos.perception.ingest.capturer import consume, replay_messages
from kairos.perception.ingest.orderbook import LIVE_REGIME_UNKNOWN, LiveOrderBook
from kairos.perception.schema import (
    FEATURE_DIM,
    RAW_SNAPSHOT_DOUBLES,
    block_slices,
    featurize_from_raw,
    snapshot_to_vector,
)


# --- parser ------------------------------------------------------------------
def test_parse_depth_snapshot_and_trade():
    d = parse_message({"topic": "orderbook.50.BTCUSDT", "type": "snapshot",
                       "data": {"s": "BTCUSDT", "b": [["100.0", "2"]], "a": [["101.0", "3"]]}})
    assert isinstance(d, DepthMsg) and d.is_snapshot
    assert d.bids == [(100.0, 2.0)] and d.asks == [(101.0, 3.0)]

    t = parse_message({"topic": "publicTrade.BTCUSDT",
                       "data": [{"T": 1, "s": "BTCUSDT", "S": "Buy", "v": "1.5", "p": "100.5"}]})
    assert isinstance(t, TradeMsg) and t.trades == [(100.5, 1.5, "Buy")]

    assert parse_message({"topic": "tickers.BTCUSDT", "data": {}}) is None


def test_build_subscribe_is_websocket_op():
    sub = build_subscribe("ETHUSDT", depth=50)
    assert sub["op"] == "subscribe"
    assert "orderbook.50.ETHUSDT" in sub["args"]
    assert "publicTrade.ETHUSDT" in sub["args"]


# --- live order book ---------------------------------------------------------
def test_orderbook_snapshot_emits_valid_schema_snapshot():
    b = LiveOrderBook(tick_size=0.1)
    bids = [(100.0 - i * 0.1, 2.0 + i) for i in range(10)]
    asks = [(100.1 + i * 0.1, 2.0 + i) for i in range(10)]
    b.apply_depth(bids, asks, is_snapshot=True)
    assert b.ready()
    snap = b.snapshot()
    assert snap.regime == LIVE_REGIME_UNKNOWN
    row = snapshot_to_vector(snap)
    assert row.shape == (RAW_SNAPSHOT_DOUBLES,)
    X, _ = featurize_from_raw(row[None, :])
    assert X.shape == (1, FEATURE_DIM) and np.isfinite(X).all()


def test_cancel_flow_records_size_decrease():
    b = LiveOrderBook(tick_size=0.1)
    b.apply_depth([(100.0, 50.0)], [(100.1, 1.0)], is_snapshot=True)
    b.snapshot()  # clear accumulators
    # shrink the bid level from 50 -> 5  => 45 cancelled at the touch
    b.apply_depth([(100.0, 5.0)], [], is_snapshot=False)
    snap = b.snapshot()
    assert snap.bid_cxl.sum() == 45.0


def test_cancel_flow_full_removal_counts():
    b = LiveOrderBook(tick_size=0.1)
    b.apply_depth([(99.9, 30.0), (100.0, 4.0)], [(100.1, 4.0)], is_snapshot=True)
    b.snapshot()
    b.apply_depth([(99.9, 0.0)], [], is_snapshot=False)  # pull the whole level
    snap = b.snapshot()
    assert snap.bid_cxl.sum() == 30.0


# --- async dispatch via offline replay --------------------------------------
def test_consume_replay_produces_featurizable_snapshots():
    msgs = synth_bybit_stream(n_updates=300, seed=3)
    assert any(m.get("type") == "snapshot" for m in msgs)
    assert any(m["topic"].startswith("publicTrade") for m in msgs)

    snaps: list = []
    n = asyncio.run(consume(replay_messages(msgs), snaps.append,
                            tick_size=0.1, max_snapshots=120))
    assert n == len(snaps) == 120
    raw = np.array([snapshot_to_vector(s) for s in snaps], dtype=np.float64)
    X, _ = featurize_from_raw(raw)
    assert X.shape == (120, FEATURE_DIM) and np.isfinite(X).all()
    # spoof bursts must register cancel-flow somewhere in the stream
    sl = block_slices()
    assert (X[:, sl["bid_cxl"]].sum() + X[:, sl["ask_cxl"]].sum()) > 0.0


def test_live_monitor_runs():
    """The live TUI drives from the ingest replay path without error (works with or
    without a trained regime model)."""
    from kairos.perception.tui.dashboard import run_live
    assert run_live(frames=3, n=20, delay=0.0) == 0


# --- update-id sequencing / crossed-book guard --------------------------------
def _ob(kind, u, bids=(), asks=()):
    return {"topic": "orderbook.50.BTCUSDT", "type": kind,
            "data": {"s": "BTCUSDT", "b": [[str(p), str(s)] for p, s in bids],
                     "a": [[str(p), str(s)] for p, s in asks], "u": u, "seq": 1000 + u}}


_SNAP_B = [(100.0 - i * 0.1, 2.0) for i in range(10)]
_SNAP_A = [(100.1 + i * 0.1, 2.0) for i in range(10)]


def _feed(book, msg):
    ev = parse_message(msg)
    book.apply_depth(ev.bids, ev.asks, ev.is_snapshot, update_id=ev.update_id)


def test_parse_depth_carries_update_id_and_seq():
    d = parse_message(_ob("delta", 7, bids=[(100.0, 1.0)]))
    assert d.update_id == 7 and d.seq == 1007
    legacy = parse_message({"topic": "orderbook.50.BTCUSDT", "type": "delta",
                            "data": {"s": "BTCUSDT", "b": [], "a": []}})
    assert legacy.update_id is None and legacy.seq is None
    for bad in ("x", None, 1.5, True, float("nan")):
        m = _ob("delta", 1)
        m["data"]["u"] = bad
        assert parse_message(m).update_id is None
    # a non-object "data" payload must be skipped, not crash the feed
    assert parse_message({"topic": "orderbook.50.BTCUSDT", "type": "delta",
                          "data": [1, 2]}).bids == []


def test_consecutive_update_ids_keep_book_ready():
    b = LiveOrderBook(tick_size=0.1)
    _feed(b, _ob("snapshot", 1, _SNAP_B, _SNAP_A))
    _feed(b, _ob("delta", 2, bids=[(100.0, 9.0)]))
    _feed(b, _ob("delta", 3, asks=[(100.1, 7.0)]))
    assert b.ready() and not b.stale
    assert b.bids[100.0] == 9.0 and b.asks[100.1] == 7.0


def test_update_id_gap_marks_stale_and_drops_deltas_until_snapshot():
    b = LiveOrderBook(tick_size=0.1)
    _feed(b, _ob("snapshot", 1, _SNAP_B, _SNAP_A))
    _feed(b, _ob("delta", 2, bids=[(100.0, 9.0)]))
    _feed(b, _ob("delta", 4, bids=[(100.0, 1.0)]))       # u=3 was lost
    assert b.stale and not b.ready()
    assert b.bids[100.0] == 9.0                            # gapped delta not applied
    _feed(b, _ob("delta", 5, bids=[(100.0, 3.0)]))        # nor any later delta
    assert b.bids[100.0] == 9.0 and not b.ready()
    # a fresh snapshot (Bybit resets u on snapshot) restores the book
    _feed(b, _ob("snapshot", 1, _SNAP_B, _SNAP_A))
    assert b.ready() and not b.stale and b.bids[100.0] == 2.0
    _feed(b, _ob("delta", 2, bids=[(100.0, 4.0)]))
    assert b.ready() and b.bids[100.0] == 4.0


def test_crossed_book_is_not_ready():
    b = LiveOrderBook(tick_size=0.1)
    _feed(b, _ob("snapshot", 1, _SNAP_B, _SNAP_A))
    assert b.ready()
    _feed(b, _ob("delta", 2, bids=[(100.2, 1.0)]))        # bid above best ask
    assert b.best_bid() >= b.best_ask() and not b.ready()
    _feed(b, _ob("delta", 3, bids=[(100.2, 0.0)]))        # uncrossed again
    assert b.ready()


def test_locked_book_is_not_ready():
    b = LiveOrderBook(tick_size=0.1)
    b.apply_depth([(100.0, 1.0)], [(100.0, 1.0)], is_snapshot=True)
    assert not b.ready()


def test_legacy_messages_without_update_id_keep_old_behaviour():
    b = LiveOrderBook(tick_size=0.1)
    b.apply_depth(_SNAP_B, _SNAP_A, is_snapshot=True)
    b.apply_depth([(100.0, 9.0)], [], is_snapshot=False)
    assert b.ready() and not b.stale and b.bids[100.0] == 9.0


def test_consume_emits_nothing_from_a_gapped_book():
    msgs = [_ob("snapshot", 1, _SNAP_B, _SNAP_A), _ob("delta", 2, bids=[(100.0, 3.0)]),
            _ob("delta", 9, bids=[(100.0, 4.0)]), _ob("delta", 10, bids=[(100.0, 5.0)]),
            _ob("snapshot", 1, _SNAP_B, _SNAP_A)]
    snaps: list = []
    n = asyncio.run(consume(replay_messages(msgs), snaps.append, tick_size=0.1))
    assert n == len(snaps) == 3                           # snap, u=2, re-snapshot


def test_live_stream_flags_gap_and_clears_it_on_snapshot(monkeypatch):
    """The web live loop must not silently stall on a gapped book: the gap is
    surfaced in ``error`` (status endpoint) and cleared by the next snapshot.
    The socket is faked — no network."""
    import json
    import sys
    import types

    from kairos.perception.stream import _Stream

    msgs = [_ob("snapshot", 1, _SNAP_B, _SNAP_A), _ob("delta", 2, bids=[(100.0, 3.0)]),
            _ob("delta", 5, bids=[(100.0, 4.0)]), _ob("snapshot", 1, _SNAP_B, _SNAP_A)]
    s = _Stream(predictor=None, metrics={}, model_src="test")
    processed, errors = [], []
    s._process = lambda snap, sym: processed.append(snap)

    class _WS:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def send(self, _):
            pass

        async def recv(self):
            if len(errors) < len(msgs) + 1:
                errors.append(s.error)            # state after the previous message
            if len(errors) <= len(msgs):
                return json.dumps(msgs[len(errors) - 1])
            s.running = False
            raise TimeoutError

    monkeypatch.setitem(sys.modules, "websockets",
                        types.SimpleNamespace(connect=lambda *a, **k: _WS()))
    asyncio.run(s.capture_forever())
    assert len(processed) == 3                     # snapshot, u=2, re-snapshot
    assert errors[3] is not None and "gap" in errors[3]   # after the u=5 gap
    assert errors[4] is None                       # cleared by the fresh snapshot
