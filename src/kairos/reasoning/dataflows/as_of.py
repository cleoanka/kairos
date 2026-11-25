"""Run-scoped point-in-time cap for vendor data calls.

The dates a vendor tool receives (``end_date``, ``curr_date``) are LLM tool-call
arguments, so they cannot be trusted as the causal boundary of a historical run:
a hallucinated or "today" date would fetch prices and news from after the run's
trade date. ``TradingAgentsGraph.propagate`` registers the run's trade date here
and :func:`~kairos.reasoning.dataflows.interface.route_to_vendor` caps every date
argument at it.

Vendor calls that cannot be made point-in-time at all (current fundamentals
snapshot, undated insider transactions, live prediction markets, live social
posts) are refused in a historical run instead of silently returning today's
data. A run whose trade date is not a ``YYYY-MM-DD`` calendar date (e.g. the
cognitive loop's step-index clock) cannot be compared with vendor dates, so every
vendor call is refused for it (fail closed).

Like ``set_config`` and the perception-bus registry, the cap is process-global:
two overlapping runs in one process share it.
"""
from __future__ import annotations

import threading
from datetime import date, datetime

_LOCK = threading.Lock()
_UNSET = object()
# _UNSET: no run registered (calls pass through unchanged).
# None:   a run is registered but its trade date is not a calendar date (block all).
# date:   the run's trade date; dates are capped at it.
_RUN_AS_OF: object = _UNSET

NOT_POINT_IN_TIME = (
    "POINT_IN_TIME_UNAVAILABLE: {what} is not available for a historical run "
    "(trade date {as_of}): the data source only serves current data, which would "
    "leak information from after the trade date. Proceed without it; do not "
    "estimate or fabricate values."
)


def _parse_day(value) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return datetime.strptime(str(value).strip(), "%Y-%m-%d").date()
    except ValueError:
        return None


def set_run_as_of(trade_date) -> None:
    """Register the current run's trade date as the vendor-data cap."""
    global _RUN_AS_OF
    with _LOCK:
        _RUN_AS_OF = _parse_day(trade_date)


def clear_run_as_of() -> None:
    global _RUN_AS_OF
    with _LOCK:
        _RUN_AS_OF = _UNSET


def run_registered() -> bool:
    with _LOCK:
        return _RUN_AS_OF is not _UNSET


def get_run_as_of() -> date | None:
    """The registered trade date, or ``None`` (no run, or a non-calendar run)."""
    with _LOCK:
        return None if _RUN_AS_OF is _UNSET else _RUN_AS_OF


def is_historical() -> bool:
    """True when a registered run is dated before today, or has no calendar date
    at all (which cannot be proven current, so it is treated as historical)."""
    with _LOCK:
        cap = _RUN_AS_OF
    if cap is _UNSET:
        return False
    return cap is None or cap < date.today()


def clamp_date(value):
    """Cap a vendor date argument at the registered trade date.

    Unchanged when no run is registered. A missing or unparsable value is
    replaced by the trade date itself, so the result is never after it."""
    with _LOCK:
        cap = _RUN_AS_OF
    if cap is _UNSET or cap is None:
        return value
    d = _parse_day(value) if value is not None else None
    if d is None or d > cap:
        return cap.isoformat()
    return value


def not_point_in_time(what: str) -> str:
    cap = get_run_as_of()
    return NOT_POINT_IN_TIME.format(
        what=what, as_of=cap.isoformat() if cap else "not a calendar date"
    )
