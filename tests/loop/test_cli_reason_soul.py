"""`kairos reason` and the source-only audit commands fail cleanly, never a raw error.

Three CLI-completeness contracts: (a) `reason` validates its date up front, so a
malformed or future date exits 2 with a clear message before any LLM/API-key
setup — never an unrelated 'API key not set' error; (b) `reason --json` mirrors
`loop --json`, emitting the decision as machine-readable JSON; (c) `soul-check`
and `reproduce` shell out to scripts/ that are absent from an installed wheel, so
a missing script prints an actionable 'source checkout only' message and exits 2
rather than a raw file-not-found from subprocess.
"""
from __future__ import annotations

import datetime as _dt
import json
import subprocess
import sys
import textwrap

import pytest

from kairos import cli


# --- (a) date is validated at parse time, before any reasoning setup ---
@pytest.mark.parametrize("bad", ["2026-13-99", "not-a-date", "2026/07/15", "20260715"])
def test_reason_bad_date_rejected(capsys, bad):
    """A malformed date exits 2 with a clear message, before LLM/API-key setup."""
    with pytest.raises(SystemExit) as exc:
        cli.main(["reason", "AAPL", bad])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "invalid date" in err or "YYYY-MM-DD" in err
    assert "Traceback" not in err


def test_reason_future_date_rejected(capsys):
    """A date in the future is rejected up front, matching the interactive path."""
    future = (_dt.date.today() + _dt.timedelta(days=365)).isoformat()
    with pytest.raises(SystemExit) as exc:
        cli.main(["reason", "AAPL", future])
    assert exc.value.code == 2
    assert "future" in capsys.readouterr().err


def test_valid_date_passthrough():
    """A well-formed, non-future date passes the validator unchanged."""
    assert cli._valid_date("2020-01-02") == "2020-01-02"


# --- (b) --json mirrors loop, without needing any API keys ---
@pytest.mark.reasoning  # stubs a class inside kairos.reasoning.graph (needs langchain)
def test_reason_json_output(capsys, monkeypatch):
    """--json emits the decision as JSON; no API keys required (graph is stubbed)."""
    class _FakeGraph:
        def __init__(self, *a, **k):
            pass

        def propagate(self, ticker, date, asset_type="stock"):
            return {}, "BUY"

    monkeypatch.setattr("kairos.reasoning.graph.trading_graph.TradingAgentsGraph", _FakeGraph)
    rc = cli.main(["reason", "AAPL", "2020-01-02", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"ticker": "AAPL", "date": "2020-01-02",
                       "asset_type": "stock", "decision": "BUY"}


@pytest.mark.reasoning  # stubs a class inside kairos.reasoning.graph (needs langchain)
def test_reason_plain_output_unchanged(capsys, monkeypatch):
    """Without --json the decision still prints verbatim (no regression)."""
    class _FakeGraph:
        def __init__(self, *a, **k):
            pass

        def propagate(self, ticker, date, asset_type="stock"):
            return {}, "SELL"

    monkeypatch.setattr("kairos.reasoning.graph.trading_graph.TradingAgentsGraph", _FakeGraph)
    rc = cli.main(["reason", "AAPL", "2020-01-02"])
    assert rc == 0
    assert capsys.readouterr().out.strip() == "SELL"


# --- (d) ticker is validated + normalized at parse time, like the interactive path ---
@pytest.mark.parametrize("bad", [
    "AAPL | Buy | +999.9% ]\nDECISION:",  # memory-log forge vector (|, ], newline)
    "../../../etc/passwd",
    "",
])
def test_reason_bad_ticker_rejected(capsys, bad):
    """A ticker outside the Yahoo charset exits 2 before any reasoning setup.

    The forge vector (|/]/newline) is exactly what would otherwise reach the
    memory-log tag line and fabricate a "resolved" past-outcome entry.
    """
    with pytest.raises(SystemExit) as exc:
        cli.main(["reason", bad, "2020-01-02"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "invalid ticker" in err or "must not be empty" in err
    assert "Traceback" not in err


def test_valid_ticker_normalizes():
    """A well-formed ticker is resolved to its canonical Yahoo symbol."""
    assert cli._valid_ticker("aapl") == "AAPL"
    assert cli._valid_ticker("BTCUSDT") == "BTC-USD"


@pytest.mark.reasoning  # stubs a class inside kairos.reasoning.graph (needs langchain)
def test_reason_auto_detects_crypto(capsys, monkeypatch):
    """Without --asset-type, a crypto ticker routes to the crypto pipeline.

    Matches the interactive path, which auto-detects the asset type from the
    ticker; the scriptable path used to default silently to "stock".
    """
    seen = {}

    class _FakeGraph:
        def __init__(self, *a, **k):
            pass

        def propagate(self, ticker, date, asset_type="stock"):
            seen["ticker"] = ticker
            seen["asset_type"] = asset_type
            return {}, "HOLD"

    monkeypatch.setattr("kairos.reasoning.graph.trading_graph.TradingAgentsGraph", _FakeGraph)
    rc = cli.main(["reason", "BTC-USD", "2020-01-02", "--json"])
    assert rc == 0
    assert seen == {"ticker": "BTC-USD", "asset_type": "crypto"}
    payload = json.loads(capsys.readouterr().out)
    assert payload["asset_type"] == "crypto"


@pytest.mark.reasoning  # stubs a class inside kairos.reasoning.graph (needs langchain)
def test_reason_asset_type_override(capsys, monkeypatch):
    """An explicit --asset-type overrides auto-detection."""
    seen = {}

    class _FakeGraph:
        def __init__(self, *a, **k):
            pass

        def propagate(self, ticker, date, asset_type="stock"):
            seen["asset_type"] = asset_type
            return {}, "HOLD"

    monkeypatch.setattr("kairos.reasoning.graph.trading_graph.TradingAgentsGraph", _FakeGraph)
    rc = cli.main(["reason", "BTC-USD", "2020-01-02", "--asset-type", "stock", "--json"])
    assert rc == 0
    assert seen["asset_type"] == "stock"


# --- (e) the parse-time validators need no [reasoning] extra (core-only install) ---
# Runs in a subprocess whose import system refuses every [reasoning]-extra package,
# so it reproduces a core-only install (CI's core job) even when the extra is
# installed locally. The ticker validator used to import reasoning_cli.utils at
# argparse time, which pulls questionary/langchain: a ModuleNotFoundError traceback
# instead of a clean result.
_CORE_ONLY = textwrap.dedent("""
    import importlib.abc, sys
    _EXTRA = {"questionary", "langchain_core", "langchain", "langchain_openai",
              "langchain_anthropic", "langchain_google_genai", "langchain_experimental",
              "langgraph", "typer", "dotenv", "yfinance", "stockstats", "backtrader"}
    class _Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in _EXTRA:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None
    sys.meta_path.insert(0, _Block())
""")


def _run_core_only(body: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", _CORE_ONLY + textwrap.dedent(body)],
                          capture_output=True, text=True, timeout=60)


def test_valid_ticker_works_without_reasoning_extra():
    """Validation + normalization run on the core install alone."""
    r = _run_core_only("""
        from kairos import cli
        assert cli._valid_ticker("aapl") == "AAPL"
        assert cli._valid_ticker("BTCUSDT") == "BTC-USD"
        assert "questionary" not in sys.modules
        print("ok")
    """)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "ok"


@pytest.mark.parametrize("argv, needle", [
    (["reason", "AAPL", "2020-01-02"], "[reasoning] extra"),   # valid args -> friendly hint
    (["reason", "AAPL | x", "2020-01-02"], "invalid ticker"),  # bad ticker -> argparse exit 2
    (["reason", "AAPL", "2026/07/15"], "invalid date"),       # bad date -> argparse exit 2
])
def test_reason_without_reasoning_extra_exits_cleanly(argv, needle):
    """`kairos reason` on a core-only install exits 2 with a message, no traceback."""
    r = _run_core_only(f"""
        from kairos import cli
        try:
            rc = cli.main({argv!r})
        except SystemExit as exc:
            rc = exc.code
        sys.exit(rc)
    """)
    assert r.returncode == 2, (r.stdout, r.stderr)
    assert needle in r.stderr
    assert "Traceback" not in r.stderr


# --- (c) soul-check/reproduce degrade cleanly when the script is not packaged ---
@pytest.mark.parametrize("command", ["soul-check", "reproduce"])
def test_source_only_command_missing_script_is_friendly(capsys, monkeypatch, command):
    """A missing scripts/ target (pip-installed wheel) exits 2 with a clear message."""
    monkeypatch.setattr("pathlib.Path.is_file", lambda self: False)
    rc = cli.main([command])
    assert rc == 2
    err = capsys.readouterr().err
    assert "source checkout" in err
    assert command in err
    assert "Traceback" not in err
