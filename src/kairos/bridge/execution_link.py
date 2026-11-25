"""The neuro-symbolic execution link — System-2 decides, System-1 executes.

The two systems have complementary authority, and the ordering is deliberate:

* **System 2** (the multi-agent debate) sets the *stance*: BUY / HOLD / SELL and
  a conviction in [0, 1]. It is smart but slow, and it cannot see the book.
* **System 1** (microstructure perception + the market maker) *executes* that
  stance passively, sizing the directional lean by conviction — and retains a
  **hard veto**: in a TOXIC (spoofed / phantom-liquidity) regime it stands
  aside no matter how convinced System-2 is. A reflexive, fast safety reflex
  overrides deliberation, exactly as in a dual-process mind.

Crucially the regime that drives execution is the *perceived* regime computed
causally per step — never the ground-truth label — so this path is a faithful
shadow of live trading. No REST, no network, no real orders (Constitution).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from kairos.perception.execution.risk import RiskGate
from kairos.perception.execution.simulator import run_backtest
from kairos.perception.schema import Regime
from kairos.perception.strategy.avellaneda import AvellanedaStoikovMaker
from kairos.perception.strategy.maker import Quote

from .microstructure import MicrostructureConfig, heuristic_regime, raw_signals

_ACTION_RE = re.compile(r"FINAL\s+TRANSACTION\s+PROPOSAL:\s*\**\s*(BUY|HOLD|SELL)", re.IGNORECASE)
_BARE_RE = re.compile(r"\b(BUY|HOLD|SELL)\b")
# The System-2 Portfolio Manager renders its final decision on a 5-tier scale
# (Buy/Overweight/Hold/Underweight/Sell) whose middle tilts carry NO BUY/HOLD/SELL
# token, so they would otherwise fall through to HOLD and silently drop a real
# directional stance. Overweight = "gradually increase exposure" (a reduced-
# conviction BUY); Underweight = "reduce exposure, take partial profits" (a
# reduced-conviction SELL). Full-conviction Buy/Sell already read via _BARE_RE.
_TILT_RE = re.compile(r"\b(OVERWEIGHT|UNDERWEIGHT)\b", re.IGNORECASE)
_TILT_ACTION = {"OVERWEIGHT": "BUY", "UNDERWEIGHT": "SELL"}
# A recommendation-scoped action: the token nearest a conclusion word, so
# "we recommend BUY; do not SELL yet" reads BUY, not the trailing caveat.
_RECO_RE = re.compile(
    r"(?:recommend(?:ation)?|decision|stance|proposal|verdict|conclusion|rating)\W{0,24}?\b(BUY|HOLD|SELL)\b",
    re.IGNORECASE)
# Conviction: capture the scale in named groups (never a fragile substring test),
# and require a rating-like magnitude so a stray "confidence: 4200" can't latch.
# Denominators are listed longest-first so "/100" isn't shadowed by a leading
# "/10" match (regex alternation is left-to-right, not longest-match).
_RATING_RE = re.compile(
    r"(?:rating|conviction|confidence)\D{0,14}?(\d+(?:\.\d+)?)\s*"
    r"(?:/\s*(?P<den>100|10|5)|(?P<pct>%)|(?:out\s+of|of)\s+(?P<den2>100|10|5))?",
    re.IGNORECASE)


def _plausible_magnitude(rr: re.Match, text: str) -> bool:
    """Guard the captured rating magnitude against non-finite / garbled shapes.

    ``_RATING_RE`` captures only the leading ``\\d+(?:\\.\\d+)?``, which two
    LLM-junk shapes can defeat into MAXIMUM conviction:

    * scientific notation — ``confidence 1e9`` captures ``1`` (``e9`` dropped),
      hitting the ``val <= 1.0`` branch as a bogus probability; and
    * a non-numeric numerator — ``rating: nan/10`` lets the lazy prefix eat
      ``nan/`` so the *denominator* digits ``10`` latch as a bare ``10/10``.

    Both are rejected here so parsing falls back to ``default_conviction`` (the
    same fate as an implausible magnitude), rather than silently pinning bias to
    ±1.0."""
    lead, tail = text[:rr.start(1)], text[rr.end(1):]
    scientific = tail[:1] in ("e", "E")          # e.g. 1e9 — not a rating
    stray_denominator = lead.endswith("/")       # e.g. nan/10 — the /-RHS, not a magnitude
    return not (scientific or stray_denominator)


@dataclass(frozen=True)
class Decision:
    """A System-2 stance handed to System-1 for execution."""
    action: str            # BUY | HOLD | SELL
    conviction: float      # [0, 1]
    rationale: str = ""
    source: str = "system2"

    @property
    def bias(self) -> float:
        """Signed directional lean in [-1, 1]: +conviction to accumulate, - to shed."""
        s = {"BUY": 1.0, "SELL": -1.0, "HOLD": 0.0}.get(self.action.upper(), 0.0)
        return s * float(np.clip(self.conviction, 0.0, 1.0))


def parse_decision(text: str, *, default_conviction: float = 0.6,
                   tilt_conviction: float = 0.3) -> Decision:
    """Extract a :class:`Decision` from a free-text System-2 verdict.

    Prefers the explicit ``FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**`` marker
    the TradingAgents pipeline emits; falls back to the last bare BUY/HOLD/SELL
    token, then to a 5-tier tilt word (Overweight → BUY, Underweight → SELL) at a
    reduced ``tilt_conviction`` — they mean "gradually increase/decrease
    exposure", not full conviction. Conviction is otherwise read from an optional
    rating/confidence phrase (``x/5``, ``x/10``, ``x/100`` or ``x%``), else
    defaults (0 for HOLD)."""
    text = text or ""
    # Action, in priority order: explicit marker > recommendation-scoped token >
    # last bare token > 5-tier tilt word (weakest — the reduced-conviction lean a
    # bare BUY/HOLD/SELL would otherwise mask). A tilt starts at tilt_conviction,
    # still overridable by an explicit rating phrase below.
    tilt = False
    m = _ACTION_RE.search(text)
    if m:
        action = m.group(1).upper()
    elif (r := _RECO_RE.search(text)):
        action = r.group(1).upper()
    elif (hits := _BARE_RE.findall(text.upper())):
        action = hits[-1]
    elif (t := _TILT_RE.findall(text.upper())):
        action = _TILT_ACTION[t[-1]]
        tilt = True
    else:
        action = "HOLD"

    conviction = 0.0 if action == "HOLD" else (tilt_conviction if tilt else default_conviction)
    rr = _RATING_RE.search(text)
    if rr and action != "HOLD" and _plausible_magnitude(rr, text):
        val = float(rr.group(1))
        den = rr.group("den") or rr.group("den2")
        if den:
            conviction = val / float(den)
        elif rr.group("pct"):
            conviction = val / 100.0
        elif val <= 1.0:
            conviction = val                     # already a [0,1] probability
        elif val <= 5.0:
            conviction = val / 5.0               # bare 1-5 scale
        elif val <= 10.0:
            conviction = val / 10.0              # bare 1-10 scale (very common)
        else:
            conviction = default_conviction      # implausible magnitude — ignore it
    return Decision(action=action, conviction=float(np.clip(conviction, 0.0, 1.0)),
                    rationale=text[:280], source="system2")


class DirectionalMaker(AvellanedaStoikovMaker):
    """Avellaneda–Stoikov maker skewed by a System-2 directional bias.

    The base maker's regime overlay is preserved intact (TOXIC → no quote, TREND
    → reduce-only), so System-1's vetoes always win; the bias only re-sizes the
    two legs when the maker is otherwise willing to quote."""

    def __init__(self, bias: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.bias = float(np.clip(bias, -1.0, 1.0))

    def decide(self, regime: int, best_bid: float, best_ask: float, inventory: float) -> Quote:
        q = super().decide(regime, best_bid, best_ask, inventory)
        # Bias is a RANGE-only directional skew. In TREND (reduce-only) and TOXIC
        # (no quote) System-1's regime overlay governs — a stance lean there would
        # only shrink the inventory-flattening leg, never legitimately add edge.
        if int(regime) == int(Regime.RANGE):
            if q.bid_sz:
                q.bid_sz = max(0.0, q.bid_sz * (1.0 + self.bias))   # BUY: lean into bids
            if q.ask_sz:
                q.ask_sz = max(0.0, q.ask_sz * (1.0 - self.bias))   # SELL: lean into asks
        # Never post more than the remaining inventory headroom, so a single
        # bias-inflated fill cannot overshoot the cap before the risk gate reacts.
        if q.bid_sz:
            q.bid_sz = min(q.bid_sz, max(0.0, self.max_inv - inventory))
        if q.ask_sz:
            q.ask_sz = min(q.ask_sz, max(0.0, self.max_inv + inventory))
        return q


def perceive_regimes(df, *, window: int = 64, regime_backend=None,
                     cfg: MicrostructureConfig | None = None) -> np.ndarray:
    """Per-row *perceived* regime (int), each from a trailing causal window.

    This is what execution acts on — the same System-1 read the reasoning layer
    saw, never the ground-truth ``regime`` column."""
    cfg = cfg or MicrostructureConfig()
    out = np.empty(len(df), dtype=np.int64)
    for i in range(len(df)):
        lo = max(0, i - window + 1)
        win = df.iloc[lo:i + 1]
        if regime_backend is None:
            regime, _, _ = heuristic_regime(raw_signals(win, cfg), cfg)
        else:
            regime, _, _ = regime_backend(win, raw_signals(win, cfg))
        out[i] = int(regime)
    return out


@dataclass
class ExecutionLink:
    """Runs a System-2 decision through System-1 execution over a forward window."""
    base_size: float = 1.0
    gamma: float = 0.02
    k: float = 0.5
    max_inventory: float = 20.0
    max_drawdown: float = 1e9
    window: int = 64

    def execute(self, decision: Decision, forward_df, *, regime_backend=None,
                cfg: MicrostructureConfig | None = None, perceived=None) -> dict:
        """Execute ``decision`` over ``forward_df`` (the book *after* the decision
        time). Returns the backtest report plus neuro-symbolic annotations.

        ``perceived`` optionally supplies the per-row perceived-regime array
        already computed as ``perceive_regimes(forward_df, window=self.window,
        regime_backend=..., cfg=...)``, so a caller executing several decisions
        over the same forward window pays for perception once."""
        if perceived is None:
            perceived = perceive_regimes(forward_df, window=self.window,
                                         regime_backend=regime_backend, cfg=cfg)
        elif len(perceived) != len(forward_df):
            raise ValueError(
                f"perceived has {len(perceived)} rows but forward_df has {len(forward_df)}"
            )
        df2 = forward_df.copy()
        df2["regime"] = perceived   # execution acts on the PERCEIVED regime

        maker = DirectionalMaker(bias=decision.bias, base_size=self.base_size,
                                 gamma=self.gamma, k=self.k,
                                 max_inventory=self.max_inventory)
        risk = RiskGate(max_inventory=self.max_inventory, max_drawdown=self.max_drawdown)
        report = run_backtest(df2, strategy=maker, risk=risk)

        toxic_frac = float(np.mean(perceived == int(Regime.TOXIC))) if len(perceived) else 0.0
        report["neuro_symbolic"] = {
            "action": decision.action,
            "conviction": round(decision.conviction, 3),
            "applied_bias": round(decision.bias, 3),
            "toxic_veto_fraction": round(toxic_frac, 3),
            "system1_vetoed": toxic_frac > 0.5,   # majority-toxic window → System-1 dominated
            "decision_source": decision.source,
        }
        return report
