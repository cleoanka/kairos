"""yfinance indicator rate-limit handling.

A YFRateLimitError (raised by yf_retry after exhausting retries) is NOT a
NoMarketDataError and NOT a VendorRateLimitError, so it used to fall through the
`except NoMarketDataError` guard into the broad `except Exception` in
`get_stock_stats_indicators_window`. That misreported the throttle as missing
data AND entered the per-day fallback loop, re-firing ~look_back_days more
throttled downloads (a retry storm). The guard now maps the throttle to
VendorRateLimitError before the broad except, so the router skips to the next
vendor and the fallback storm never runs.
"""
import unittest
from unittest import mock

import pytest
from yfinance.exceptions import YFRateLimitError

from kairos.reasoning.dataflows import y_finance
from kairos.reasoning.dataflows.errors import NoMarketDataError, VendorRateLimitError


@pytest.mark.unit
class IndicatorRateLimitTests(unittest.TestCase):
    def test_bulk_rate_limit_surfaces_and_skips_fallback_storm(self):
        # The bulk path is throttled: the function must raise VendorRateLimitError
        # (so the router skips to the next vendor) and NEVER enter the per-day
        # fallback loop that would re-hammer the throttled endpoint ~30x.
        def _throttled(*a, **k):
            # YFRateLimitError takes no args — it carries its own 429 message,
            # exactly as yf_retry re-raises it after exhausting retries.
            raise YFRateLimitError()

        with mock.patch.object(y_finance, "load_ohlcv", side_effect=_throttled), \
                mock.patch.object(y_finance, "get_stockstats_indicator") as fallback, \
                self.assertRaises(VendorRateLimitError):
            y_finance.get_stock_stats_indicators_window(
                "AAPL", "rsi", "2026-01-30", look_back_days=30
            )
        # The fallback loop (which would re-trigger the retry storm) never ran.
        fallback.assert_not_called()

    def test_bulk_rate_limit_message_names_yahoo(self):
        def _throttled(*a, **k):
            raise YFRateLimitError()

        with mock.patch.object(y_finance, "load_ohlcv", side_effect=_throttled), \
                self.assertRaises(VendorRateLimitError) as ctx:
            y_finance.get_stock_stats_indicators_window(
                "AAPL", "rsi", "2026-01-30", look_back_days=30
            )
        self.assertIn("Yahoo Finance rate limited", str(ctx.exception))

    def test_no_market_data_still_propagates_unchanged(self):
        # Regression guard: an unknown/delisted symbol must still surface as
        # NoMarketDataError (the router's "unavailable" sentinel), not be
        # swallowed by the new rate-limit branch.
        def _no_data(*a, **k):
            raise NoMarketDataError("ZZZZ", "ZZZZ", "no rows")

        with mock.patch.object(y_finance, "load_ohlcv", side_effect=_no_data), \
                mock.patch.object(y_finance, "get_stockstats_indicator") as fallback, \
                self.assertRaises(NoMarketDataError):
            y_finance.get_stock_stats_indicators_window(
                "ZZZZ", "rsi", "2026-01-30", look_back_days=30
            )
        fallback.assert_not_called()

    def test_generic_bulk_error_still_enters_fallback(self):
        # Regression guard for the other direction: a non-throttle failure of the
        # bulk path must STILL fall back to the per-day loop (unchanged behaviour),
        # so the narrow rate-limit branch didn't turn every error into a raise.
        def _boom(*a, **k):
            raise RuntimeError("bulk parsing blew up")

        with mock.patch.object(y_finance, "load_ohlcv", side_effect=_boom), \
                mock.patch.object(
                    y_finance, "get_stockstats_indicator", return_value="55.0"
                ) as fallback:
            out = y_finance.get_stock_stats_indicators_window(
                "AAPL", "rsi", "2026-01-30", look_back_days=3
            )
        fallback.assert_called()  # fallback loop ran
        self.assertIn("55.0", out)

    def test_indicator_rate_limit_reraised_not_blanked(self):
        # get_stockstats_indicator (used by the fallback loop) must re-raise a
        # throttle as VendorRateLimitError instead of swallowing it into "".
        def _throttled(*a, **k):
            raise YFRateLimitError()

        with mock.patch.object(
            y_finance.StockstatsUtils, "get_stock_stats", side_effect=_throttled
        ), self.assertRaises(VendorRateLimitError):
            y_finance.get_stockstats_indicator("AAPL", "rsi", "2026-01-30")

    def test_indicator_generic_error_still_blanked(self):
        # Regression guard: a non-throttle failure of a single-day lookup still
        # degrades to "" (unchanged), so the router's fallback verdict is intact.
        def _boom(*a, **k):
            raise RuntimeError("stockstats blew up")

        with mock.patch.object(
            y_finance.StockstatsUtils, "get_stock_stats", side_effect=_boom
        ):
            out = y_finance.get_stockstats_indicator("AAPL", "rsi", "2026-01-30")
        self.assertEqual(out, "")


if __name__ == "__main__":
    unittest.main()
