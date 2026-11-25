"""LangChain tools that expose the causal perception bus to System-2 agents.

These are the *only* way a reasoning agent reads microstructure, and they read
it exclusively through :meth:`CausalPerceptionBus.as_of` — so an agent reasoning
"as of ``curr_date``" can never be handed a percept from after that date. If no
causal percept exists at the cutoff, the tools say so plainly rather than
falling back to the latest (which would leak the future).

Requires the ``[reasoning]`` extra (langchain-core). Imported only by the
reasoning wiring, never by the bridge core.
"""
from __future__ import annotations

import logging
import math
import threading
from datetime import date, datetime
from typing import Annotated

from langchain_core.tools import tool

from .causal_bus import CausalPerceptionBus, LookAheadError, resolve_cutoff

logger = logging.getLogger(__name__)

# Active bus registry, set by the trading graph before a run (mirrors how the
# reasoning dataflows read a process-global config via ``set_config``). The lock
# guards every mutation so two overlapping same-symbol runs can't interleave a
# set against another's clear; ``clear`` also compares object identity so a run's
# ``finally`` only ever removes the bus *it* registered — it can never pop a
# concurrent run's live bus and silently blind that run's Microstructure Analyst.
_BUSES: dict[str, CausalPerceptionBus] = {}
# The run's own cutoff (its trade date / decision time), keyed like ``_BUSES``.
# The ``curr_date`` a tool receives is an LLM tool-call argument, so it cannot be
# trusted as the causal boundary: a hallucinated or "today" date would read
# percepts from after the run's decision time. When a run registers its cutoff,
# every tool query is capped at it (see ``_effective_cutoff``).
Cutoff = float | int | str | date | datetime
_CUTOFFS: dict[str, Cutoff] = {}
_BUSES_LOCK = threading.Lock()
_DEFAULT_KEY = "*"


def set_perception_bus(
    bus: CausalPerceptionBus, symbol: str | None = None, cutoff: Cutoff | None = None
) -> None:
    """Register the causal bus a run's microstructure tools should read.

    ``cutoff`` is the run's decision time (``propagate`` passes its
    ``trade_date``). When given, no tool can read past it whatever date the LLM
    passes. It is resolved eagerly so an invalid run cutoff fails loudly here
    rather than silently disabling the cap."""
    if cutoff is not None:
        resolve_cutoff(cutoff)  # raises on an unresolvable / non-finite cutoff
    key = symbol.upper() if symbol else _DEFAULT_KEY
    with _BUSES_LOCK:
        _BUSES[key] = bus
        if cutoff is None:
            _CUTOFFS.pop(key, None)
        else:
            _CUTOFFS[key] = cutoff


def clear_perception_bus(
    symbol: str | None = None, bus: CausalPerceptionBus | None = None
) -> None:
    """Unregister buses. With ``symbol`` given, only pop that key — and only if
    ``bus`` (when supplied) is still the exact object registered there, so a late
    ``finally`` never clobbers a concurrent same-symbol run's bus."""
    with _BUSES_LOCK:
        if symbol is None:
            _BUSES.clear()
            return
        key = symbol.upper()
        if bus is None or _BUSES.get(key) is bus:
            _BUSES.pop(key, None)
            _CUTOFFS.pop(key, None)


def _bus_and_cutoff_for(symbol: str) -> tuple[CausalPerceptionBus | None, Cutoff | None]:
    """The registered bus for ``symbol`` and the run cutoff registered with it,
    read under one lock so the pair always belongs to the same registration."""
    with _BUSES_LOCK:
        for key in (symbol.upper(), _DEFAULT_KEY):
            bus = _BUSES.get(key)
            if bus is not None:
                return bus, _CUTOFFS.get(key)
        return None, None


def _bus_for(symbol: str) -> CausalPerceptionBus | None:
    return _bus_and_cutoff_for(symbol)[0]


def _effective_cutoff(curr_date: str, run_cutoff: Cutoff | None) -> Cutoff:
    """Cap the LLM-supplied ``curr_date`` at the run's registered cutoff.

    Returns ``curr_date`` when it is at or before the run cutoff, otherwise the
    run cutoff itself, so a query can never reach past the run's decision time.
    A ``curr_date`` that cannot be resolved, or that is on a different clock
    domain than the run cutoff (so the two cannot be compared), raises
    ``ValueError`` and the tool fails closed to "unavailable"."""
    if run_cutoff is None:
        return curr_date
    q_value, q_domain = resolve_cutoff(curr_date)
    r_value, r_domain = resolve_cutoff(run_cutoff)
    if q_domain != r_domain:
        raise ValueError(
            f"cutoff {curr_date!r} ({q_domain}) is not comparable with the run "
            f"cutoff {run_cutoff!r} ({r_domain})"
        )
    if q_value > r_value:
        logger.warning(
            "Tool cutoff %r is after the run cutoff %r; capping at the run cutoff.",
            curr_date, run_cutoff,
        )
        return run_cutoff
    return curr_date


_UNAVAILABLE = (
    "Microstructure perception is unavailable for {symbol} as of {curr_date} "
    "(no System-1 percept at or before this cutoff). Reason from the other "
    "analysts and do NOT assume a regime."
)


@tool
def get_microstructure_regime(
    symbol: Annotated[str, "ticker/instrument symbol, e.g. NVDA or BTCUSDT"],
    curr_date: Annotated[str, "the current decision date/time, YYYY-mm-dd (treated as 'now')"],
) -> str:
    """Point-in-time System-1 microstructure read from the limit order book.

    Returns the strictly-causal regime (RANGE / TREND / TOXIC), a BULL/BEAR
    direction, order-flow and resting-depth imbalance, and liquidity toxicity as
    of ``curr_date``. This is fast subsymbolic perception of *how liquidity is
    behaving right now* — use it to ground your view in market microstructure,
    not price history. Treat a TOXIC regime as a strong stand-aside signal."""
    bus, run_cutoff = _bus_and_cutoff_for(symbol)
    if bus is None:
        # No bus registered means System-1 was never wired into this run — a
        # config/wiring regression, not a data gap. Warn so it's diagnosable
        # from logs; the agent still gets the plain unavailable message.
        logger.warning(
            "No perception bus registered for %s; microstructure grounding is off "
            "for this run (was set_perception_bus called?).", symbol,
        )
        return _UNAVAILABLE.format(symbol=symbol, curr_date=curr_date)
    try:
        p = bus.as_of(_effective_cutoff(curr_date, run_cutoff))
    except (LookAheadError, ValueError, TypeError) as e:
        # An unresolvable or non-finite cutoff (a malformed date, "nan", inf)
        # must fail closed: report no perception rather than raise into the
        # agent — and never leak or fabricate a regime. Log the discarded cause
        # so a garbled LLM cutoff is diagnosable, not silently swallowed.
        logger.warning("Unresolvable cutoff %r for %s: %s", curr_date, symbol, e)
        return _UNAVAILABLE.format(symbol=symbol, curr_date=curr_date)
    if p is None:
        return _UNAVAILABLE.format(symbol=symbol, curr_date=curr_date)
    return p.to_prompt()


# On an index-clocked bus (the default synthetic/replay path) "seconds" are
# meaningless: percepts are stamped with a monotonic step index, so a 3600-"second"
# horizon spans the entire history. We interpret the horizon in whatever unit the
# bus is clocked in and derive an honest default per clock, so "recent" stays
# recent and the header never lies about its unit.
_INDEX_LOOKBACK = 64.0  # step-index units ≈ a couple of dozen recorded percepts


@tool
def get_order_flow_state(
    symbol: Annotated[str, "ticker/instrument symbol"],
    curr_date: Annotated[str, "the current decision date/time, YYYY-mm-dd"],
    lookback: Annotated[
        float | None,
        "causal look-back horizon for the rolling regime read, in the bus's own "
        "clock unit (seconds on a real epoch-timestamped bus, monotonic step-index "
        "units on the synthetic/replay bus). Leave unset for a sensible per-clock "
        "default.",
    ] = None,
) -> str:
    """Rolling causal summary of recent order flow and regime stability.

    Aggregates every percept in the ``(cutoff - lookback, cutoff]`` window into a
    regime distribution, a toxic-fraction, and mean order-flow / depth imbalance.
    Use it to judge whether the current regime is stable or flickering, and how
    persistent the recent flow has been — all strictly before ``curr_date``.

    The horizon is measured in the bus's clock unit: seconds on a real
    epoch-timestamped bus, step-index units on the synthetic/replay bus (where
    "seconds" are meaningless). The header states the unit used so the read is
    never mislabelled."""
    bus, run_cutoff = _bus_and_cutoff_for(symbol)
    if bus is None:
        # See get_microstructure_regime: a missing bus is a wiring bug, not a
        # data gap — warn so it's diagnosable rather than a silent deferral.
        logger.warning(
            "No perception bus registered for %s; microstructure grounding is off "
            "for this run (was set_perception_bus called?).", symbol,
        )
        return _UNAVAILABLE.format(symbol=symbol, curr_date=curr_date)
    # An index clock counts monotonic steps, not seconds; default and label the
    # horizon in that unit so the window really is "recent" and the header honest.
    is_index = bus.clock == "index"
    unit = "steps" if is_index else "s"
    horizon = lookback if lookback is not None else (_INDEX_LOOKBACK if is_index else 3600.0)
    # Defence-in-depth: a non-finite or non-positive horizon can't scope a window
    # (inf spans the whole history, ≤0 empties it); fail closed to "unavailable"
    # rather than reason over a silently mis-scoped read.
    if not math.isfinite(horizon) or horizon <= 0:
        return _UNAVAILABLE.format(symbol=symbol, curr_date=curr_date)
    try:
        cutoff = _effective_cutoff(curr_date, run_cutoff)
        agg = bus.aggregate_before(cutoff, horizon)
    except (LookAheadError, ValueError, TypeError) as e:
        # Log the discarded cause so a garbled LLM cutoff is diagnosable.
        logger.warning("Unresolvable cutoff %r for %s: %s", curr_date, symbol, e)
        return _UNAVAILABLE.format(symbol=symbol, curr_date=curr_date)
    if agg is None:
        return _UNAVAILABLE.format(symbol=symbol, curr_date=curr_date)
    dist = ", ".join(f"{k}={v}" for k, v in agg["regime_distribution"].items())
    return (
        f"ORDER-FLOW STATE [{symbol} @ {cutoff}, last {horizon:.0f}{unit}]\n"
        f"  Percepts observed  : {agg['n']} (strictly causal)\n"
        f"  Dominant regime    : {agg['dominant_regime']}\n"
        f"  Regime distribution: {dist}\n"
        f"  Toxic fraction     : {agg['toxic_fraction']:.0%}\n"
        f"  Mean order-flow imb: {agg['mean_order_flow_imbalance']:+.3f}\n"
        f"  Mean depth imbal.  : {agg['mean_depth_imbalance']:+.3f}\n"
        f"  Mean toxicity      : {agg['mean_toxicity']:.3f}"
    )


MICROSTRUCTURE_TOOLS = [get_microstructure_regime, get_order_flow_state]
