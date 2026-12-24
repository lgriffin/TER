"""Use cases: export a session's TER Record, and verify one (ADR 0007).

:func:`record_of` turns an explained session into its ``ter.record/0.2``
object (TER-REC-001). :func:`check_record` rebuilds the record from the
session a claimed record names and lists every figure that differs
(TER-REC-005): first whether the session is the one the record's events
digest names, then each differing figure by its path.

The record says what to rebuild it with: the tokenizer by name, and how
TER 3 was scored (:func:`ter_mode_of`). The price book and the judged
samples are reference data shared by every session, so a verifier uses
its own; a record built with other ones shows the differences.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..domain.calibration import Calibration
from ..domain.lean.control import detector_fingerprint
from ..domain.ter_record import (
    FIRST_RECORD_SCHEMA,
    build_record,
    events_digest,
    record_differences,
)
from .explain import ExplainedSession

__all__ = ["RecordCheck", "check_record", "record_of", "ter_mode_of"]


def record_of(
    explained: ExplainedSession, *, tokenizer: str, calibration: Calibration
) -> dict[str, object]:
    """The ``ter.record/0.2`` object of an explained session."""
    trace = explained.trace
    return build_record(
        explained.a3,
        trace.events,
        source=trace.source_format,
        coverage=trace.coverage,
        event_schema=trace.schema_version,
        tokenizer=tokenizer,
        detectors=detector_fingerprint(explained.analysis),
        calibration=calibration,
        subagents=trace.subagents,
        subagent_cost=explained.subagent_cost,
        harness_total=trace.harness_total,
    )


@dataclass(frozen=True)
class RecordCheck:
    """A claimed record against the one rebuilt from its session."""

    #: Whether the session's events digest is the one the record names.
    same_session: bool
    #: Every differing figure as (path, claimed, rebuilt).
    differences: tuple[tuple[str, object, object], ...]
    #: What the check could not compare, and why.
    notes: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.same_session and not self.differences


def check_record(
    claimed: Mapping[str, Any],
    explained: ExplainedSession,
    *,
    tokenizer: str,
    calibration: Calibration,
) -> RecordCheck:
    """Rebuild the record from ``explained`` and compare it with ``claimed``."""
    rebuilt = json.loads(
        json.dumps(record_of(explained, tokenizer=tokenizer, calibration=calibration))
    )
    integrity = claimed.get("integrity")
    named = integrity.get("events_digest") if isinstance(integrity, Mapping) else None
    notes: list[str] = []
    usage = claimed.get("usage")
    if isinstance(usage, Mapping) and "by_model" not in usage:
        # Exported before usage was split by model (ADR 0008): its other
        # figures still verify; export it again to join it to billing.
        rebuilt["usage"].pop("by_model", None)
        notes.append(
            "usage.by_model not compared: the record was exported before TER "
            "split usage by model; export it again to join it to billing"
        )
    if claimed.get("schema") == FIRST_RECORD_SCHEMA:
        rebuilt["schema"] = FIRST_RECORD_SCHEMA
        _drop_whole_spend(rebuilt)
        rebuilt["integrity"]["events_digest"] = events_digest(
            explained.trace.events, lifetimes=False
        )
        produced = claimed.get("produced_by")
        if isinstance(produced, Mapping):
            # The contract version moved with the figures, not with the session.
            rebuilt["produced_by"]["event_schema"] = produced.get("event_schema")
        notes.append(
            "subagents, harness, usd_per_verified_outcome and cache-write "
            "lifetimes not compared: ter.record/0.1 does not hold "
            "them. A cost that differs can be the new price of "
            "one-hour cache writes. Export it again to count them"
        )
    return RecordCheck(
        same_session=named == rebuilt["integrity"]["events_digest"],
        differences=tuple(record_differences(claimed, rebuilt)),
        notes=tuple(notes),
    )


def _drop_whole_spend(rebuilt: dict[str, Any]) -> None:
    """Take out of ``rebuilt`` the figures added with TER-REC-007 to 009."""
    usage = rebuilt["usage"]
    for tokens in (usage, *usage.get("by_model", ())):
        del tokens["cache_write_1h"], tokens["cache_write_unstated"]
    del rebuilt["subagents"], rebuilt["harness"]
    del rebuilt["outcome"]["usd_per_verified_outcome"]
    if rebuilt["cost"] is not None:
        del rebuilt["cost"]["unpriced_cache_write_1h_tokens"]


def ter_mode_of(record: Mapping[str, Any]) -> str:
    """How TER 3 was scored for ``record``: ``off``, ``offline`` or ``model``."""
    produced = record.get("produced_by")
    method = produced.get("ter_method") if isinstance(produced, Mapping) else None
    if not isinstance(method, str):
        return "off"
    return "offline" if "offline" in method else "model"
