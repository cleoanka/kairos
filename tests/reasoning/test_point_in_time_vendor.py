"""Vendor calls are capped at the run's trade date, whatever date the LLM passes.

Regression for the review finding that ``end_date`` / ``curr_date`` came straight
from the LLM's tool call with no cap, that ``get_fundamentals`` returned today's
snapshot and that insider transactions had no date filter at all.
"""
from datetime import date
from unittest.mock import MagicMock, patch

import pytest

from kairos.reasoning.dataflows import as_of, interface


@pytest.fixture(autouse=True)
def _clean_run():
    as_of.clear_run_as_of()
    yield
    as_of.clear_run_as_of()


def _recorder():
    calls = []

    def impl(*args, **kwargs):
        calls.append((args, kwargs))
        return "DATA"

    return impl, calls


def _route_with(method, impl):
    return patch.dict(interface.VENDOR_METHODS, {method: {"yfinance": impl}}, clear=False)


@pytest.mark.unit
class TestRunAsOfCap:
    def test_future_end_date_is_capped(self):
        impl, calls = _recorder()
        as_of.set_run_as_of("2024-05-10")
        with _route_with("get_stock_data", impl):
            out = interface.route_to_vendor("get_stock_data", "NVDA", "2024-05-01", "2024-05-25")
        assert out == "DATA"
        assert calls[0][0] == ("NVDA", "2024-05-01", "2024-05-10")

    def test_earlier_dates_are_kept(self):
        impl, calls = _recorder()
        as_of.set_run_as_of("2024-05-10")
        with _route_with("get_news", impl):
            interface.route_to_vendor("get_news", "NVDA", "2024-05-01", "2024-05-08")
        assert calls[0][0] == ("NVDA", "2024-05-01", "2024-05-08")

    def test_unparsable_or_missing_date_becomes_trade_date(self):
        impl, calls = _recorder()
        as_of.set_run_as_of("2024-05-10")
        with _route_with("get_indicators", impl):
            interface.route_to_vendor("get_indicators", "NVDA", "rsi", "today", 30)
        assert calls[0][0][2] == "2024-05-10"
        # An omitted statement curr_date used to mean "no filter" (every future
        # statement); it is now filled with the trade date.
        impl2, calls2 = _recorder()
        with _route_with("get_balance_sheet", impl2):
            interface.route_to_vendor("get_balance_sheet", "NVDA", "quarterly")
        assert calls2[0][1] == {"curr_date": "2024-05-10"}

    def test_keyword_date_is_capped(self):
        impl, calls = _recorder()
        as_of.set_run_as_of("2024-05-10")
        with _route_with("get_global_news", impl):
            interface.route_to_vendor("get_global_news", curr_date="2030-01-01")
        assert calls[0][1]["curr_date"] == "2024-05-10"

    @pytest.mark.parametrize(
        "method,args",
        [
            ("get_fundamentals", ("NVDA", "2024-05-10")),
            ("get_insider_transactions", ("NVDA",)),
            ("get_prediction_markets", ("Fed rate cut", None)),
        ],
    )
    def test_current_only_vendors_refused_in_historical_run(self, method, args):
        impl = MagicMock(return_value="TODAY'S DATA")
        as_of.set_run_as_of("2024-05-10")
        with _route_with(method, impl):
            out = interface.route_to_vendor(method, *args)
        assert out.startswith("POINT_IN_TIME_UNAVAILABLE")
        assert "2024-05-10" in out
        impl.assert_not_called()

    def test_current_only_vendor_allowed_for_a_live_run(self):
        impl = MagicMock(return_value="LIVE")
        as_of.set_run_as_of(date.today().isoformat())
        with _route_with("get_fundamentals", impl):
            assert interface.route_to_vendor("get_fundamentals", "NVDA", "2099-01-01") == "LIVE"
        assert impl.call_args.args[1] == date.today().isoformat()

    def test_non_calendar_run_refuses_every_vendor_call(self):
        impl = MagicMock(return_value="DATA")
        as_of.set_run_as_of("700.0")  # cognitive loop's step-index clock
        with _route_with("get_stock_data", impl):
            out = interface.route_to_vendor("get_stock_data", "BTC", "2024-01-01", "2024-01-02")
        assert out.startswith("POINT_IN_TIME_UNAVAILABLE")
        impl.assert_not_called()

    def test_no_registered_run_passes_through(self):
        impl, calls = _recorder()
        with _route_with("get_stock_data", impl):
            interface.route_to_vendor("get_stock_data", "NVDA", "2024-05-01", "2030-01-01")
        assert calls[0][0][2] == "2030-01-01"


@pytest.mark.unit
def test_verified_snapshot_tool_is_capped():
    from kairos.reasoning.agents.utils import market_data_validation_tools as mdv

    as_of.set_run_as_of("2024-05-10")
    with patch.object(mdv, "build_verified_market_snapshot", return_value="SNAP") as b:
        mdv.get_verified_market_snapshot.invoke(
            {"symbol": "NVDA", "curr_date": "2024-06-30", "look_back_days": 10}
        )
    assert b.call_args.args[1] == "2024-05-10"


@pytest.mark.unit
def test_sentiment_analyst_skips_live_social_feeds_in_historical_run():
    from kairos.reasoning.agents.analysts import sentiment_analyst as sa

    llm = MagicMock()
    llm.with_structured_output.side_effect = NotImplementedError
    llm.invoke.return_value = MagicMock(content="report")
    state = {"company_of_interest": "NVDA", "trade_date": "2024-05-10",
             "asset_type": "stock", "messages": []}
    as_of.set_run_as_of("2024-05-10")
    with (
        patch.object(sa, "fetch_stocktwits_messages") as st,
        patch.object(sa, "fetch_reddit_posts") as rd,
        patch.object(sa.get_news, "func", return_value="news"),
    ):
        sa.create_sentiment_analyst(llm)(state)
    st.assert_not_called()
    rd.assert_not_called()


@pytest.mark.unit
def test_propagate_registers_and_clears_run_as_of():
    from kairos.reasoning.graph.trading_graph import TradingAgentsGraph

    client = MagicMock()
    client.get_llm.return_value = MagicMock()
    with patch("kairos.reasoning.graph.trading_graph.create_llm_client", return_value=client):
        ta = TradingAgentsGraph(selected_analysts=("market",))
    seen = {}

    def _run(*_a, **_k):
        seen["as_of"] = as_of.get_run_as_of()
        return ({}, "HOLD")

    with (
        patch.object(ta, "_run_graph", side_effect=_run),
        patch.object(ta, "_resolve_pending_entries"),
    ):
        ta.propagate("NVDA", "2024-05-10")
    assert seen["as_of"] == date(2024, 5, 10)
    assert not as_of.run_registered()
