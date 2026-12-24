"""Use case: post what sessions cost to the pull requests they worked on.

:func:`post_sessions` reads sessions, posts each model turn by the named rule
(:mod:`ter.domain.changes`) and prices what each change received. Posted and
unposted cost add up to the cost of the sessions (TER-PST-002): the total is
priced on its own, and a posting that loses or repeats a turn is an error,
never a report.

Turns are priced on their session's date, from the same price book entries as
the session's Record, so a posting and the Records agree.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TypeVar

from ..domain.changes import (
    POSTING_RULE,
    ChangeState,
    PostedTurn,
    PullRequest,
    Route,
    SessionChanges,
    TurnStamp,
    Unposted,
    instant,
    post_turns,
)
from ..domain.costing import TurnsCost, price_turns, session_date
from ..domain.events import (
    Actor,
    EventId,
    EventKind,
    SessionFormatError,
    SessionTrace,
    TokenUsage,
)
from ..domain.ter_record import events_digest
from ..ports.driven import ChangeStates, PriceBook, SessionSource

__all__ = [
    "POSTING_SCHEMA",
    "ChangePosting",
    "PostedSession",
    "Posting",
    "PostingError",
    "SessionTurn",
    "Spend",
    "PostingSample",
    "post_sessions",
    "sample_postings",
]

POSTING_SCHEMA = "ter.posting/0.1"


class PostingError(ValueError):
    """Sessions that cannot be posted, or a posting that does not add up."""


@dataclass(frozen=True)
class SessionTurn:
    """One model turn of a session or of its subagents."""

    usage: TokenUsage
    stamp: TurnStamp
    #: The event that carries it; None for a subagent's turn.
    event_id: EventId | None = None


@dataclass(frozen=True)
class PostedSession:
    """A session's turns and where each went, in the same order."""

    ref: Path
    trace: SessionTrace
    on: date | None
    turns: tuple[SessionTurn, ...]
    posted: tuple[PostedTurn, ...]
    cost: TurnsCost


@dataclass(frozen=True)
class Spend:
    """Turns and what the priced ones cost."""

    turns: int = 0
    unpriced_turns: int = 0
    usd: float = 0.0

    def __add__(self, other: Spend) -> Spend:
        return Spend(
            self.turns + other.turns,
            self.unpriced_turns + other.unpriced_turns,
            self.usd + other.usd,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "model_turns": self.turns,
            "unpriced_turns": self.unpriced_turns,
            "usd": round(self.usd, 6),
        }


@dataclass(frozen=True)
class ChangePosting:
    """What reached one change, by route (TER-PST-003)."""

    change: PullRequest
    state: ChangeState
    #: Whether a session read here opened it.
    opened: bool
    #: Its head branch, where a source or a session says it.
    head: str | None
    sessions: int
    subagent_turns: int
    by_route: tuple[tuple[Route, Spend], ...]

    @property
    def spend(self) -> Spend:
        return sum((s for _, s in self.by_route), Spend())


@dataclass(frozen=True)
class Posting:
    price_book: str
    states: str
    sessions: tuple[PostedSession, ...]
    #: Every change the sessions name, with or without a turn.
    changes: tuple[ChangePosting, ...]
    unposted: tuple[tuple[Unposted, Spend], ...]
    total: Spend
    estimate_reasons: tuple[str, ...]

    @property
    def posted(self) -> Spend:
        return sum((c.spend for c in self.changes), Spend())

    @property
    def left(self) -> Spend:
        """What reached no change."""
        return sum((s for _, s in self.unposted), Spend())

    def route(self, route: Route) -> Spend:
        return sum((dict(c.by_route)[route] for c in self.changes), Spend())

    def as_dict(self) -> dict[str, object]:
        """The content-free ``ter.posting/0.1`` object: repositories and
        pull requests are digests, and no branch is named (TER-PST-005)."""
        return {
            "schema": POSTING_SCHEMA,
            "rule": POSTING_RULE,
            "price_book": self.price_book,
            "currency": "USD",
            "estimate_reasons": list(self.estimate_reasons),
            "sessions": [
                {
                    "id": _digest(s.trace.session_id)[:23],
                    "events_digest": events_digest(s.trace.events),
                    "priced_on": None if s.on is None else s.on.isoformat(),
                    **_spend(s.cost).as_dict(),
                }
                for s in self.sessions
            ],
            "total": self.total.as_dict(),
            "posted": {
                **self.posted.as_dict(),
                "by_route": {r.value: self.route(r).as_dict() for r in Route},
            },
            "unposted": {
                **self.left.as_dict(),
                "by_reason": {r.value: s.as_dict() for r, s in self.unposted},
            },
            "changes": [
                {
                    "id": _digest(f"{c.change.repository}#{c.change.number}")[:23],
                    "repository": _digest(c.change.repository)[:23],
                    "outcome": c.state.outcome.value,
                    "state_read_on": None
                    if c.state.read_on is None
                    else c.state.read_on.isoformat(),
                    "opened_here": c.opened,
                    "sessions": c.sessions,
                    "subagent_turns": c.subagent_turns,
                    **c.spend.as_dict(),
                    "by_route": {r.value: s.as_dict() for r, s in c.by_route},
                }
                for c in self.changes
            ],
        }


def _digest(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _spend(cost: TurnsCost) -> Spend:
    return Spend(cost.turns, cost.unpriced_turns, cost.usd)


def _turns(trace: SessionTrace) -> tuple[SessionTurn, ...]:
    """Every model turn: the session's own, then its subagents'."""
    own = [
        SessionTurn(e.usage, TurnStamp(e.timestamp), e.id)
        for e in trace.events
        if e.usage is not None
    ]
    found = trace.subagents
    if found is None:
        return tuple(own)
    # A source that does not say when a subagent's turns ran still has them
    # counted: they are unposted for want of a time.
    stamps = found.stamps or (TurnStamp(None, ""),) * len(found.turns)
    return (
        *own,
        *(SessionTurn(u, s) for u, s in zip(found.turns, stamps, strict=True)),
    )


def post_sessions(
    refs: Iterable[Path],
    source: Callable[[Path], SessionSource],
    prices: PriceBook,
    states: ChangeStates,
) -> Posting:
    """Post the turns of the sessions at ``refs`` to the changes they name.

    Raises :class:`PostingError` for no session, a session that cannot be
    read, or one given twice (its turns would be counted twice).
    """
    traces: list[tuple[Path, SessionTrace]] = []
    seen: dict[str, Path] = {}
    for ref in refs:
        try:
            trace = source(ref).read(ref)
        except SessionFormatError as exc:
            raise PostingError(f"cannot read session {ref}: {exc}") from exc
        if trace.session_id in seen:
            raise PostingError(
                f"{ref} and {seen[trace.session_id]} are the same session"
            )
        seen[trace.session_id] = ref
        traces.append((ref, trace))
    if not traces:
        raise PostingError("no session to post")

    named = [n for _, t in traces for n in (t.changes or SessionChanges()).named]
    known = {c: states.state(c) for c in sorted({n.change for n in named})}
    heads: dict[PullRequest, str] = {}
    for item in sorted(named, key=lambda n: not n.opened):
        if item.head is not None:
            heads.setdefault(item.change, item.head)

    sessions: list[PostedSession] = []
    for ref, trace in traces:
        turns = _turns(trace)
        on = session_date(e.timestamp for e in trace.events)
        posted = post_turns(
            [t.stamp for t in turns], trace.changes or SessionChanges(), known, heads
        )
        cost = price_turns((t.usage for t in turns), prices, on)
        sessions.append(PostedSession(ref, trace, on, turns, posted, cost))

    by_target = _by_target(sessions, prices)

    def spend(target: PostedTurn) -> Spend:
        return by_target.get(target, Spend())

    opened = {n.change for n in named if n.opened}
    changes = tuple(
        ChangePosting(
            change,
            state,
            change in opened,
            state.head or heads.get(change),
            sum(1 for s in sessions if any(p.change == change for p in s.posted)),
            sum(
                1
                for s in sessions
                for t, p in zip(s.turns, s.posted, strict=True)
                if p.change == change and t.stamp.agent is not None
            ),
            tuple((r, spend(PostedTurn(change, r))) for r in Route),
        )
        for change, state in known.items()
    )
    posting = Posting(
        prices.name,
        states.name,
        tuple(sessions),
        changes,
        tuple((u, spend(PostedTurn(None, unposted=u))) for u in Unposted),
        sum((_spend(s.cost) for s in sessions), Spend()),
        tuple(
            sorted({r for s in sessions if _ran(s) for r in s.cost.estimate_reasons})
        ),
    )
    _add_up(posting)
    return posting


def _ran(session: PostedSession) -> bool:
    """Whether a model answered in the session. One that ended first has no
    usage because it cost nothing, so its price is no estimate."""
    return bool(session.turns) or any(
        e.actor is Actor.ASSISTANT for e in session.trace.events
    )


def _by_target(
    sessions: Iterable[PostedSession], prices: PriceBook
) -> dict[PostedTurn, Spend]:
    """What each target received, priced session by session, as each has its
    own date."""
    found: dict[PostedTurn, Spend] = {}
    for session in sessions:
        usages: dict[PostedTurn, list[TokenUsage]] = {}
        for turn, target in zip(session.turns, session.posted, strict=True):
            usages.setdefault(target, []).append(turn.usage)
        for target, some in usages.items():
            spend = _spend(price_turns(some, prices, session.on))
            found[target] = found.get(target, Spend()) + spend
    return found


def _add_up(posting: Posting) -> None:
    both, total = posting.posted + posting.left, posting.total
    if both.turns != total.turns or not math.isclose(
        both.usd, total.usd, rel_tol=1e-9, abs_tol=1e-6
    ):
        raise PostingError(
            f"posted and unposted come to {both.turns} turns and ${both.usd:.6f}, "
            f"the sessions to {total.turns} and ${total.usd:.6f}"
        )


#: Prompts and files a sample shows, enough to recognise the work.
SHOWN = 6
#: Characters of a prompt a sample shows.
PROMPT_WIDTH = 160

_T = TypeVar("_T")


@dataclass(frozen=True)
class PostingSample:
    """One change and what its posted turns were doing, for a person to judge.

    It quotes the developer's prompts and names files, so it stays on their
    machine: :meth:`Posting.as_dict` is what may leave it.
    """

    posting: ChangePosting
    sessions: tuple[str, ...]
    first: datetime | None
    last: datetime | None
    prompts: tuple[str, ...]
    files: tuple[str, ...]


def sample_postings(posting: Posting, size: int, seed: int) -> list[PostingSample]:
    """``size`` changes that received turns, drawn by ``seed`` (TER-PST-006)."""
    got = [c for c in posting.changes if c.spend.turns]
    drawn = random.Random(seed).sample(got, min(size, len(got)))
    return [_sample(posting, c) for c in drawn]


def _sample(posting: Posting, change: ChangePosting) -> PostingSample:
    times: list[datetime] = []
    prompts: dict[str, None] = {}
    files: Counter[str] = Counter()
    names: list[str] = []
    for session in posting.sessions:
        mine = [
            instant(turn.stamp.at)
            for turn, post in zip(session.turns, session.posted, strict=True)
            if post.change == change.change and turn.stamp.at is not None
        ]
        if not mine:
            continue
        names.append(session.trace.session_id)
        times += mine
        asked = [
            (instant(e.timestamp), " ".join(e.text.split())[:PROMPT_WIDTH])
            for e in session.trace.events
            if e.kind is EventKind.PROMPT and e.timestamp is not None
        ]
        for at in sorted(mine):
            # A subagent's turn answers the prompt its parent was on.
            text = _latest(asked, at)
            if text:
                prompts.setdefault(text)
        files.update(_files(session, change.change))
    top = sorted(files, key=lambda f: (-files[f], f))
    return PostingSample(
        change,
        tuple(names),
        min(times, default=None),
        max(times, default=None),
        tuple(prompts)[:SHOWN],
        tuple(top[:SHOWN]),
    )


def _files(session: PostedSession, change: PullRequest) -> Iterator[str]:
    """The files the turns posted to ``change`` wrote, once for each write."""
    turns: dict[str | None, list[tuple[datetime, PullRequest | None]]] = {}
    for turn, post in zip(session.turns, session.posted, strict=True):
        if turn.stamp.at is not None:
            track = turns.setdefault(turn.stamp.agent, [])
            track.append((instant(turn.stamp.at), post.change))
    for edit in (session.trace.changes or SessionChanges()).edits:
        if _latest(turns.get(edit.agent, []), instant(edit.at)) == change:
            yield edit.name


def _latest(track: Sequence[tuple[datetime, _T]], when: datetime) -> _T | None:
    """The value of the last entry at or before ``when``; the later one listed
    of two at one time."""
    found: tuple[datetime, _T] | None = None
    for entry in track:
        if entry[0] <= when and (found is None or entry[0] >= found[0]):
            found = entry
    return None if found is None else found[1]
