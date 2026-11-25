"""Append-only markdown decision log for TradingAgents."""

import datetime as _dt
import logging
import re
from pathlib import Path

from kairos.reasoning.agents.utils.rating import parse_rating

logger = logging.getLogger(__name__)

# An entry's outcome (raw/alpha return and the reflection written from it) is
# computed from prices up to ``entry date + OUTCOME_HOLDING_DAYS +
# OUTCOME_BUFFER_DAYS`` calendar days (see ``TradingAgentsGraph._fetch_returns``).
# A run dated before that horizon must not see the outcome: it is the future.
OUTCOME_HOLDING_DAYS = 5
OUTCOME_BUFFER_DAYS = 7


def _parse_day(value) -> _dt.date | None:
    if isinstance(value, _dt.datetime):
        return value.date()
    if isinstance(value, _dt.date):
        return value
    try:
        return _dt.datetime.strptime(str(value).strip(), "%Y-%m-%d").date()
    except ValueError:
        return None


class TradingMemoryLog:
    """Append-only markdown log of trading decisions and reflections."""

    # HTML comment used as a hard delimiter. LLM prose (or attacker-influenced
    # fetched content that reaches final_trade_decision) *can* contain this
    # token, so stored fields are sanitized in store_decision() before writing.
    _SEPARATOR = "\n\n<!-- ENTRY_END -->\n\n"
    # Bare separator comment (without surrounding newlines) — the injectable token.
    _SEPARATOR_TOKEN = "<!-- ENTRY_END -->"
    # Header block that durably records (date, ticker) keys whose resolved entry
    # was dropped by rotation. It keeps store_decision()'s idempotency guard from
    # resurrecting a rotated-out terminal entry as a fresh pending duplicate.
    # Not a tag line (starts with "<!--"), so it never parses as an entry.
    _TOMBSTONE_HEADER = "<!-- ROTATED_KEYS -->"
    _TOMBSTONE_LINE_RE = re.compile(r"^- (.+?) \| (.+)$", re.MULTILINE)
    # Precompiled patterns — avoids re-compilation on every load_entries() call
    _DECISION_RE = re.compile(r"DECISION:\n(.*?)(?=\nREFLECTION:|\Z)", re.DOTALL)
    _REFLECTION_RE = re.compile(r"REFLECTION:\n(.*?)$", re.DOTALL)
    # A line that would parse as an entry tag: starts with '[', ends with ']'.
    # Defused per-line so an injected body cannot forge a resolved entry.
    _TAG_LINE_RE = re.compile(r"^(\s*)\[(.*)\]\s*$", re.MULTILINE)

    def __init__(self, config: dict = None):
        cfg = config or {}
        self._log_path = None
        path = cfg.get("memory_log_path")
        if path:
            self._log_path = Path(path).expanduser()
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
        # Optional cap on resolved entries. None disables rotation.
        self._max_entries = cfg.get("memory_log_max_entries")

    # --- Write path (Phase A) ---

    def store_decision(
        self,
        ticker: str,
        trade_date: str,
        final_trade_decision: str,
    ) -> None:
        """Append pending entry at end of propagate(). No LLM call.

        ``ticker`` and ``final_trade_decision`` are sanitized before writing:
        they may carry attacker-influenced fetched content, so the separator
        token and forged ``[... ]`` tag lines are neutralized to prevent a
        stored prompt-injection that fabricates a resolved past-outcome entry.
        """
        if not self._log_path:
            return
        ticker = self._sanitize_ticker(ticker)
        final_trade_decision = self._sanitize_field(final_trade_decision)
        # Idempotency guard: fast raw-text scan instead of full parse. Any
        # existing real tag line for (trade_date, ticker) suppresses the append
        # — pending OR resolved — so a re-run never resurrects a terminal
        # resolved entry into a second pending (which would be double-counted).
        # A defused injected line begins with "(", not "[", so it can't match.
        # A rotation tombstone for the key also suppresses it, so a resolved
        # entry rotated out of the body stays terminal. The tombstone key is
        # read only from the real header block (not a forged body line, whose
        # header token is neutralized by _sanitize_field before it is stored).
        if self._log_path.exists():
            raw = self._log_path.read_text(encoding="utf-8")
            prefix = f"[{trade_date} | {ticker} |"
            for line in raw.splitlines():
                if line.startswith(prefix) and line.rstrip().endswith("]"):
                    return
            if (trade_date, ticker) in self._tombstone_keys(raw):
                return
        rating = parse_rating(final_trade_decision)
        tag = f"[{trade_date} | {ticker} | {rating} | pending]"
        entry = f"{tag}\n\nDECISION:\n{final_trade_decision}{self._SEPARATOR}"
        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write(entry)

    # --- Read path (Phase A) ---

    def load_entries(self) -> list[dict]:
        """Parse all entries from log. Returns list of dicts."""
        if not self._log_path or not self._log_path.exists():
            return []
        text = self._log_path.read_text(encoding="utf-8")
        raw_entries = [e.strip() for e in text.split(self._SEPARATOR) if e.strip()]
        entries = []
        for raw in raw_entries:
            parsed = self._parse_entry(raw)
            if parsed:
                entries.append(parsed)
        return entries

    def get_pending_entries(self) -> list[dict]:
        """Return entries with outcome:pending (for Phase B)."""
        return [e for e in self.load_entries() if e.get("pending")]

    def get_past_context(
        self, ticker: str, n_same: int = 5, n_cross: int = 3, as_of=None
    ) -> str:
        """Return formatted past context string for agent prompt injection.

        With ``as_of`` (the run's trade date) only entries whose outcome was
        already realized on that date are returned: an entry dated ``d`` is shown
        only if ``d + OUTCOME_HOLDING_DAYS + OUTCOME_BUFFER_DAYS <= as_of``. This
        keeps a historical run from reading returns and reflections computed from
        prices after its own date. An ``as_of`` that is not a ``YYYY-MM-DD`` date
        fails closed (no past context), as does an entry with an unparsable date.
        """
        entries = [e for e in self.load_entries() if not e.get("pending")]
        if as_of is not None:
            cutoff = _parse_day(as_of)
            if cutoff is None:
                logger.warning(
                    "Memory log: as_of %r is not a YYYY-MM-DD date; injecting no past "
                    "context (cannot prove it predates the run).", as_of,
                )
                return ""
            horizon = _dt.timedelta(days=OUTCOME_HOLDING_DAYS + OUTCOME_BUFFER_DAYS)
            entries = [
                e for e in entries
                if (d := _parse_day(e["date"])) is not None and d + horizon <= cutoff
            ]
        if not entries:
            return ""

        same, cross = [], []
        for e in reversed(entries):
            if len(same) >= n_same and len(cross) >= n_cross:
                break
            if e["ticker"] == ticker and len(same) < n_same:
                same.append(e)
            elif e["ticker"] != ticker and len(cross) < n_cross:
                cross.append(e)

        if not same and not cross:
            return ""

        parts = []
        if same:
            parts.append(f"Past analyses of {ticker} (most recent first):")
            parts.extend(self._format_full(e) for e in same)
        if cross:
            parts.append("Recent cross-ticker lessons:")
            parts.extend(self._format_reflection_only(e) for e in cross)
        return "\n\n".join(parts)

    # --- Update path (Phase B) ---

    def update_with_outcome(
        self,
        ticker: str,
        trade_date: str,
        raw_return: float,
        alpha_return: float,
        holding_days: int,
        reflection: str,
    ) -> None:
        """Replace pending tag and append REFLECTION section using atomic write.

        Finds the first pending entry matching (trade_date, ticker), updates
        its tag with return figures, and appends a REFLECTION section.  Uses
        a temp-file + os.replace() so a crash mid-write never corrupts the log.

        ``reflection`` is sanitized like the stored decision: it is an
        attacker-influenceable LLM output, so an injected separator + forged
        ``[... resolved ...]`` tag must not split into a fabricated entry.
        """
        if not self._log_path or not self._log_path.exists():
            return

        reflection = self._sanitize_field(reflection)
        text = self._log_path.read_text(encoding="utf-8")
        blocks = text.split(self._SEPARATOR)

        pending_prefix = f"[{trade_date} | {ticker} |"
        raw_pct = f"{raw_return:+.1%}"
        alpha_pct = f"{alpha_return:+.1%}"

        updated = False
        new_blocks = []
        for block in blocks:
            stripped = block.strip()
            if not stripped:
                new_blocks.append(block)
                continue

            lines = stripped.splitlines()
            tag_line = lines[0].strip()

            if (
                not updated
                and tag_line.startswith(pending_prefix)
                and tag_line.endswith("| pending]")
            ):
                # Parse rating from the existing pending tag
                fields = [f.strip() for f in tag_line[1:-1].split("|")]
                rating = fields[2]
                new_tag = (
                    f"[{trade_date} | {ticker} | {rating}"
                    f" | {raw_pct} | {alpha_pct} | {holding_days}d]"
                )
                rest = "\n".join(lines[1:])
                new_blocks.append(
                    f"{new_tag}\n\n{rest.lstrip()}\n\nREFLECTION:\n{reflection}"
                )
                updated = True
            else:
                new_blocks.append(block)

        if not updated:
            return

        new_blocks = self._apply_rotation(new_blocks)
        new_text = self._SEPARATOR.join(new_blocks)
        tmp_path = self._log_path.with_suffix(".tmp")
        tmp_path.write_text(new_text, encoding="utf-8")
        tmp_path.replace(self._log_path)

    def batch_update_with_outcomes(self, updates: list[dict]) -> None:
        """Apply multiple outcome updates in a single read + atomic write.

        Each element of updates must have keys: ticker, trade_date,
        raw_return, alpha_return, holding_days, reflection.

        Each ``reflection`` is sanitized like the stored decision: it is an
        attacker-influenceable LLM output, so an injected separator + forged
        ``[... resolved ...]`` tag must not split into a fabricated entry.
        """
        if not self._log_path or not self._log_path.exists() or not updates:
            return

        text = self._log_path.read_text(encoding="utf-8")
        blocks = text.split(self._SEPARATOR)

        # Build lookup keyed by (trade_date, ticker) for O(1) dispatch
        update_map = {(u["trade_date"], u["ticker"]): u for u in updates}

        new_blocks = []
        for block in blocks:
            stripped = block.strip()
            if not stripped:
                new_blocks.append(block)
                continue

            lines = stripped.splitlines()
            tag_line = lines[0].strip()

            matched = False
            for (trade_date, ticker), upd in list(update_map.items()):
                pending_prefix = f"[{trade_date} | {ticker} |"
                if tag_line.startswith(pending_prefix) and tag_line.endswith("| pending]"):
                    fields = [f.strip() for f in tag_line[1:-1].split("|")]
                    rating = fields[2]
                    raw_pct = f"{upd['raw_return']:+.1%}"
                    alpha_pct = f"{upd['alpha_return']:+.1%}"
                    new_tag = (
                        f"[{trade_date} | {ticker} | {rating}"
                        f" | {raw_pct} | {alpha_pct} | {upd['holding_days']}d]"
                    )
                    rest = "\n".join(lines[1:])
                    reflection = self._sanitize_field(upd["reflection"])
                    new_blocks.append(
                        f"{new_tag}\n\n{rest.lstrip()}\n\nREFLECTION:\n{reflection}"
                    )
                    del update_map[(trade_date, ticker)]
                    matched = True
                    break

            if not matched:
                new_blocks.append(block)

        new_blocks = self._apply_rotation(new_blocks)
        new_text = self._SEPARATOR.join(new_blocks)
        tmp_path = self._log_path.with_suffix(".tmp")
        tmp_path.write_text(new_text, encoding="utf-8")
        tmp_path.replace(self._log_path)

    # --- Helpers ---

    def _sanitize_field(self, value: str) -> str:
        """Neutralize entry-delimiter tokens and forged tag lines in decision text.

        Stored decision text can carry attacker-influenced fetched content.
        Removing the separator comment prevents load_entries() from splitting on
        an injected token, and blunting a leading ``[`` on any ``[...]`` line
        stops _parse_entry() from reading it as a second (forged "resolved")
        entry.  Both edits are inert in normal decision prose.
        """
        # Break the separator comment so it can never split into a new entry.
        value = value.replace(self._SEPARATOR_TOKEN, "<!- ENTRY_END ->")
        # Break the tombstone header so a body line can never forge a rotation
        # key that suppresses a legitimate future store_decision().
        value = value.replace(self._TOMBSTONE_HEADER, "<!- ROTATED_KEYS ->")
        # Defuse any line that would parse as an entry tag "[ ... ]".
        return self._TAG_LINE_RE.sub(r"\1(\2)", value)

    def _sanitize_ticker(self, ticker: str) -> str:
        """Strip tag-structural characters from a ticker before it enters a tag.

        A ticker is embedded verbatim into the ``[date | ticker | ...]`` tag
        line, so ``[`` ``]`` ``|`` and newlines would let a crafted ticker forge
        extra tag fields (a fake resolved outcome) or a second entry.  A real
        ticker never contains these, so stripping them is inert in normal use.
        """
        return self._sanitize_field(ticker).translate({ord(c): None for c in "[]|\r\n"})

    def _apply_rotation(self, blocks: list[str]) -> list[str]:
        """Drop oldest resolved blocks when their count exceeds max_entries.

        Pending blocks are always kept (they represent unprocessed work). A
        dropped resolved block's (date, ticker) key is recorded in the tombstone
        header so store_decision()'s idempotency guard cannot resurrect it as a
        fresh pending duplicate once its body is gone.
        Returns ``blocks`` unchanged when rotation is disabled or under cap.
        """
        if not self._max_entries or self._max_entries <= 0:
            return blocks

        # Tag each block with is_resolved by parsing tag-line markers. The
        # tombstone header (if present) is never resolved and never dropped.
        decisions = []
        for block in blocks:
            stripped = block.strip()
            if not stripped:
                decisions.append((block, False))
                continue
            tag_line = stripped.splitlines()[0].strip()
            is_resolved = (
                tag_line.startswith("[")
                and tag_line.endswith("]")
                and not tag_line.endswith("| pending]")
            )
            decisions.append((block, is_resolved))

        resolved_count = sum(1 for _, r in decisions if r)
        if resolved_count <= self._max_entries:
            return blocks

        to_drop = resolved_count - self._max_entries
        dropped_keys: list[tuple[str, str]] = []
        kept: list[str] = []
        for block, is_resolved in decisions:
            if is_resolved and to_drop > 0:
                to_drop -= 1
                key = self._tag_key(block)
                if key:
                    dropped_keys.append(key)
                continue
            kept.append(block)
        return self._record_tombstones(kept, dropped_keys)

    def _tombstone_keys(self, raw: str) -> set[tuple[str, str]]:
        """Return the (date, ticker) keys recorded in the tombstone header.

        Keys are read only from a real ``<!-- ROTATED_KEYS -->`` block, so a
        forged ``- date | ticker`` line inside a decision body is ignored.
        """
        keys: set[tuple[str, str]] = set()
        for block in raw.split(self._SEPARATOR):
            if not block.strip().startswith(self._TOMBSTONE_HEADER):
                continue
            for date, ticker in self._TOMBSTONE_LINE_RE.findall(block):
                keys.add((date.strip(), ticker.strip()))
        return keys

    def _tag_key(self, block: str) -> tuple[str, str] | None:
        """Return the (date, ticker) key of a block's tag line, or None."""
        tag_line = block.strip().splitlines()[0].strip()
        if not (tag_line.startswith("[") and tag_line.endswith("]")):
            return None
        fields = [f.strip() for f in tag_line[1:-1].split("|")]
        if len(fields) < 2:
            return None
        return fields[0], fields[1]

    def _record_tombstones(
        self, blocks: list[str], dropped_keys: list[tuple[str, str]]
    ) -> list[str]:
        """Merge ``dropped_keys`` into the tombstone header block.

        Keys are deduplicated and the header carried as the first block, so a
        resolved (date, ticker) rotated out of the body still suppresses a
        re-append. Returns ``blocks`` unchanged when nothing was dropped.
        """
        if not dropped_keys:
            return blocks

        keys: list[tuple[str, str]] = []
        body: list[str] = []
        for block in blocks:
            if block.strip().startswith(self._TOMBSTONE_HEADER):
                for date, ticker in self._TOMBSTONE_LINE_RE.findall(block):
                    keys.append((date.strip(), ticker.strip()))
            else:
                body.append(block)
        for key in dropped_keys:
            if key not in keys:
                keys.append(key)

        lines = "\n".join(f"- {date} | {ticker}" for date, ticker in keys)
        header = f"{self._TOMBSTONE_HEADER}\n{lines}"
        return [header, *body]

    def _parse_entry(self, raw: str) -> dict | None:
        lines = raw.strip().splitlines()
        if not lines:
            return None
        tag_line = lines[0].strip()
        if not (tag_line.startswith("[") and tag_line.endswith("]")):
            return None
        fields = [f.strip() for f in tag_line[1:-1].split("|")]
        if len(fields) < 4:
            return None
        entry = {
            "date": fields[0],
            "ticker": fields[1],
            "rating": fields[2],
            "pending": fields[3] == "pending",
            "raw": fields[3] if fields[3] != "pending" else None,
            "alpha": fields[4] if len(fields) > 4 else None,
            "holding": fields[5] if len(fields) > 5 else None,
        }
        body = "\n".join(lines[1:]).strip()
        decision_match = self._DECISION_RE.search(body)
        reflection_match = self._REFLECTION_RE.search(body)
        entry["decision"] = decision_match.group(1).strip() if decision_match else ""
        entry["reflection"] = reflection_match.group(1).strip() if reflection_match else ""
        return entry

    def _format_full(self, e: dict) -> str:
        raw = e["raw"] or "n/a"
        alpha = e["alpha"] or "n/a"
        holding = e["holding"] or "n/a"
        tag = f"[{e['date']} | {e['ticker']} | {e['rating']} | {raw} | {alpha} | {holding}]"
        parts = [tag, f"DECISION:\n{e['decision']}"]
        if e["reflection"]:
            parts.append(f"REFLECTION:\n{e['reflection']}")
        return "\n\n".join(parts)

    def _format_reflection_only(self, e: dict) -> str:
        tag = f"[{e['date']} | {e['ticker']} | {e['rating']} | {e['raw'] or 'n/a'}]"
        if e["reflection"]:
            return f"{tag}\n{e['reflection']}"
        text = e["decision"][:300]
        suffix = "..." if len(e["decision"]) > 300 else ""
        return f"{tag}\n{text}{suffix}"
