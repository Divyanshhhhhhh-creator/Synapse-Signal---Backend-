"""
SynapseSignal Control Engine — Traceability Logger
====================================================
Phase 11: Every decision gets a full audit trail routed to
Dev 5 PostgreSQL `signal_logs` table.

Design:
    • Structured log entries with input state, scores, decision reason.
    • Human-readable reason strings for each decision mode.
    • Buffered batch inserts (for PostgreSQL efficiency).
    • Fallback to file-based logging if DB is unreachable.
    • Thread-safe append-only buffer.

Integration:
    The TraceLogger is called after every decide() or safe_decide()
    to record the decision persistently.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from schemas import (
    IntersectionTrafficState,
    SignalDecisionOutput,
    DecisionMode,
    FlowScore,
    SectorScore,
)

logger = logging.getLogger(__name__)


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║                     REASON GENERATOR                                 ║
# ╚═══════════════════════════════════════════════════════════════════════╝

def build_human_reason(
    mode: DecisionMode,
    selected_sector: str,
    sector_scores: list[SectorScore] | None = None,
    extra: str = "",
) -> str:
    """
    Generate a human-readable decision reason string.

    Examples:
      • "Normal: Sector NORTH_SOUTH selected (flow_score=23.50 > 16.50)"
      • "Emergency Override Active: corridor for AMB_001"
      • "Failsafe: default cycle — engine_exception: ZeroDivisionError"
    """
    if mode == DecisionMode.EMERGENCY_OVERRIDE:
        return f"Emergency Override Active: {extra or selected_sector}"

    if mode == DecisionMode.FALLBACK:
        return f"Failsafe: default cycle — {extra}"

    # Normal mode — include sector comparison.
    if sector_scores and len(sector_scores) >= 2:
        top = sector_scores[0]
        runner = sector_scores[1]
        return (
            f"Normal: Sector {top.sector_id} selected "
            f"(flow_score={top.sector_score:.2f} > "
            f"{runner.sector_id}={runner.sector_score:.2f})"
        )
    elif sector_scores:
        return (
            f"Normal: Sector {sector_scores[0].sector_id} selected "
            f"(flow_score={sector_scores[0].sector_score:.2f}, "
            f"only sector)"
        )
    return f"Normal: Sector {selected_sector} selected"


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║                     TRACE LOG ENTRY                                  ║
# ╚═══════════════════════════════════════════════════════════════════════╝

class TraceEntry:
    """One audit trail entry for a signal decision."""

    __slots__ = (
        "timestamp",
        "intersection_id",
        "mode",
        "selected_sector",
        "reason",
        "green_time",
        "cycle_length",
        "lane_scores",
        "sector_scores",
        "signal_states",
        "is_failsafe",
        "corridor_active",
    )

    def __init__(
        self,
        output: SignalDecisionOutput,
        mode: DecisionMode,
        reason: str,
        lane_scores: list[FlowScore] | None = None,
        sector_scores: list[SectorScore] | None = None,
        is_failsafe: bool = False,
    ):
        self.timestamp = output.timestamp
        self.intersection_id = output.intersection_id
        self.mode = mode
        self.selected_sector = output.selected_sector
        self.reason = reason
        self.green_time = output.timing.green_time
        self.cycle_length = output.timing.cycle_length
        self.lane_scores = {
            s.lane_id: s.flow_score for s in (lane_scores or [])
        }
        self.sector_scores = {
            s.sector_id: s.sector_score for s in (sector_scores or [])
        }
        self.signal_states = {
            s.lane_id: s.state.value for s in output.signals
        }
        self.is_failsafe = is_failsafe
        self.corridor_active = output.corridor is not None

    def to_dict(self) -> dict:
        """Serialize for PostgreSQL insert or JSON logging."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "intersection_id": self.intersection_id,
            "mode": self.mode.value,
            "selected_sector": self.selected_sector,
            "reason": self.reason,
            "green_time": self.green_time,
            "cycle_length": self.cycle_length,
            "lane_scores": self.lane_scores,
            "sector_scores": self.sector_scores,
            "signal_states": self.signal_states,
            "is_failsafe": self.is_failsafe,
            "corridor_active": self.corridor_active,
        }

    def to_pg_row(self) -> dict:
        """
        Map to Dev 5 PostgreSQL `signal_logs` table columns.

        Columns: intersection_id, timestamp, selected_sector, reason,
                 mode, green_time, metadata_json
        """
        return {
            "intersection_id": self.intersection_id,
            "timestamp": self.timestamp,
            "selected_sector": self.selected_sector,
            "reason": self.reason,
            "mode": self.mode.value,
            "green_time": self.green_time,
            "metadata_json": json.dumps({
                "lane_scores": self.lane_scores,
                "sector_scores": self.sector_scores,
                "signal_states": self.signal_states,
                "cycle_length": self.cycle_length,
                "is_failsafe": self.is_failsafe,
                "corridor_active": self.corridor_active,
            }),
        }


# ╔═══════════════════════════════════════════════════════════════════════╗
# ║                       TRACE LOGGER                                   ║
# ╚═══════════════════════════════════════════════════════════════════════╝

class TraceLogger:
    """
    Buffered, thread-safe decision trace logger.

    Usage:
        trace = TraceLogger()
        trace.log(output, mode, reason, lane_scores, sector_scores)

        # Retrieve for Dev 5 PostgreSQL batch insert:
        rows = trace.flush_pg_rows()

        # Or retrieve for debugging:
        entries = trace.get_recent(10)
    """

    def __init__(
        self,
        max_buffer: int = 5000,
        fallback_log_path: Optional[str] = None,
    ):
        self._buffer: list[TraceEntry] = []
        self._lock = threading.Lock()
        self._max_buffer = max_buffer
        self._total_logged: int = 0
        self._fallback_path = fallback_log_path

    # ── Logging ──────────────────────────────────────────────────────────

    def log(
        self,
        output: SignalDecisionOutput,
        mode: DecisionMode,
        reason: str,
        lane_scores: list[FlowScore] | None = None,
        sector_scores: list[SectorScore] | None = None,
        is_failsafe: bool = False,
    ) -> TraceEntry:
        """
        Record a decision trace entry.

        Thread-safe. Automatically trims buffer when full.
        Falls back to file logging if buffer overflows.
        """
        entry = TraceEntry(
            output=output,
            mode=mode,
            reason=reason,
            lane_scores=lane_scores,
            sector_scores=sector_scores,
            is_failsafe=is_failsafe,
        )

        with self._lock:
            self._buffer.append(entry)
            self._total_logged += 1

            if len(self._buffer) > self._max_buffer:
                # Trim oldest half
                overflow = self._buffer[: len(self._buffer) // 2]
                self._buffer = self._buffer[len(self._buffer) // 2 :]
                self._write_overflow_to_file(overflow)

        logger.debug(
            "Traced: %s → %s (%s) [%s]",
            entry.intersection_id,
            entry.selected_sector,
            entry.mode.value,
            entry.reason[:60],
        )
        return entry

    # ── Retrieval ────────────────────────────────────────────────────────

    def get_recent(self, count: int = 10) -> list[TraceEntry]:
        """Return the N most recent entries."""
        with self._lock:
            return list(self._buffer[-count:])

    def flush_pg_rows(self) -> list[dict]:
        """
        Drain the buffer and return rows for PostgreSQL batch insert.

        Returns all buffered entries as dictionaries mapping to the
        `signal_logs` table schema. Clears the buffer.
        """
        with self._lock:
            entries = list(self._buffer)
            self._buffer.clear()

        return [e.to_pg_row() for e in entries]

    def get_stats(self) -> dict:
        """Return logger statistics."""
        with self._lock:
            return {
                "buffer_size": len(self._buffer),
                "total_logged": self._total_logged,
                "max_buffer": self._max_buffer,
            }

    # ── File fallback ────────────────────────────────────────────────────

    def _write_overflow_to_file(self, entries: list[TraceEntry]) -> None:
        """Write overflowed entries to a fallback log file."""
        if not self._fallback_path:
            logger.warning(
                "Buffer overflow: %d entries dropped (no fallback path)",
                len(entries),
            )
            return

        try:
            path = Path(self._fallback_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                for entry in entries:
                    f.write(json.dumps(entry.to_dict()) + "\n")
            logger.info(
                "Overflow: %d entries written to %s",
                len(entries), self._fallback_path,
            )
        except OSError as exc:
            logger.error(
                "Failed to write overflow log: %s", exc
            )
