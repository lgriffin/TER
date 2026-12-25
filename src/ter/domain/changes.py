"""Pull requests a session worked on, and the rule that posts turns to them.

A change is one pull request and what became of it (ADR 0009). A session is
not a change: it can open many, and several sessions can work on one. So each
model turn is posted to the change it was spent on, or kept as unposted
(ADR 0010, TER-PST-001).

The rule is named (:data:`POSTING_RULE`) because another rule gives other
figures. For each turn, in order:

1. **branch**: the change whose head branch the turn was working on, unless
   that change had already closed. Of two changes from one branch, the first
   that was still open;
2. **next**: the next change the same session opened after the turn;
3. otherwise the turn is unposted, with the reason.

The branch a turn works on is the last one a branch-naming command of its
transcript named, not the branch the harness stamps on the record: a session
that works in a second worktree keeps the stamp of the first.

Pure: a source reads the facts, this module only assigns them.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from enum import Enum

__all__ = [
    "DEFAULT_BRANCHES",
    "POSTING_RULE",
    "BranchMark",
    "ChangeOutcome",
    "ChangeState",
    "FileEdit",
    "NamedChange",
    "PostedTurn",
    "PullRequest",
    "Route",
    "SessionChanges",
    "TurnStamp",
    "Unposted",
    "instant",
    "post_turns",
]

#: The rule and its version, which every posting names.
POSTING_RULE = "branch-then-next/1"

#: Branches no change has as its head.
DEFAULT_BRANCHES = frozenset({"main", "master"})


@dataclass(frozen=True, order=True)
class PullRequest:
    """One pull request, by ``owner/name`` in lower case and number."""

    repository: str
    number: int


@dataclass(frozen=True)
class NamedChange:
    """A pull request a session names (TER-SRC-034, TER-SRC-035)."""

    change: PullRequest
    #: When the session opened it, else when it first named it.
    at: datetime
    #: Whether a tool call of the session opened it. A session also names
    #: pull requests it only pushes to, reads or merges.
    opened: bool = False
    #: Its head branch, when the session says it.
    head: str | None = None


@dataclass(frozen=True)
class BranchMark:
    """From ``at`` on, a transcript was working on ``branch``."""

    at: datetime
    branch: str
    #: The subagent whose transcript it is; None for the session's own.
    agent: str | None = None
    #: False for the branch the harness stamps on its records, which knows
    #: nothing of a second worktree.
    named: bool = True


@dataclass(frozen=True)
class FileEdit:
    """A tool call that wrote the file ``name``, which has no folder."""

    at: datetime
    name: str
    agent: str | None = None


@dataclass(frozen=True)
class TurnStamp:
    """When a model turn ran and in which transcript."""

    at: datetime | None
    agent: str | None = None


@dataclass(frozen=True)
class SessionChanges:
    """What a session's transcripts say about pull requests."""

    named: tuple[NamedChange, ...] = ()
    branches: tuple[BranchMark, ...] = ()
    #: What was written, to show a person who judges a posting.
    edits: tuple[FileEdit, ...] = ()


class ChangeOutcome(Enum):
    MERGED = "merged"
    CLOSED = "closed-unmerged"
    OPEN = "open"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ChangeState:
    """What became of a change, as a source read it on ``read_on``."""

    outcome: ChangeOutcome = ChangeOutcome.UNKNOWN
    opened_at: datetime | None = None
    #: When it merged or closed.
    closed_at: datetime | None = None
    head: str | None = None
    read_on: date | None = None


class Route(Enum):
    """How a turn reached its change."""

    BRANCH = "branch"
    NEXT = "next"


class Unposted(Enum):
    """Why a turn reached no change."""

    NO_CHANGE = "session-names-no-change"
    NO_MATCH = "matches-no-change"
    NO_TIME = "turn-has-no-time"


@dataclass(frozen=True)
class PostedTurn:
    """Where one turn went: a change by a route, or a reason it has none."""

    change: PullRequest | None
    route: Route | None = None
    unposted: Unposted | None = None


def instant(value: datetime) -> datetime:
    """``value`` in UTC; a time with no zone is taken as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    try:
        return value.astimezone(UTC)
    except OverflowError:  # the first or last day of the calendar
        return value.replace(tzinfo=UTC)


@dataclass
class _Track:
    """The branch marks of one transcript, in time order."""

    times: list[datetime] = field(default_factory=list)
    marks: list[BranchMark] = field(default_factory=list)

    def at(self, when: datetime) -> BranchMark | None:
        index = bisect_right(self.times, when)
        return self.marks[index - 1] if index else None


class _Branches:
    """Which branch each transcript was working on at a time."""

    def __init__(self, marks: Iterable[BranchMark]) -> None:
        self._tracks: dict[str | None, _Track] = {}
        for mark in sorted(marks, key=lambda m: instant(m.at)):
            track = self._tracks.setdefault(mark.agent, _Track())
            track.times.append(instant(mark.at))
            track.marks.append(mark)

    def at(self, stamp: TurnStamp, when: datetime) -> str | None:
        own = self._tracks.get(stamp.agent, _Track()).at(when)
        if stamp.agent is None:
            return None if own is None else own.branch
        # A subagent that named no branch works on its parent's: the stamp
        # of a default branch only says where the harness was started.
        if own is not None and (own.named or own.branch not in DEFAULT_BRANCHES):
            return own.branch
        return self.at(TurnStamp(stamp.at), when)


@dataclass(frozen=True)
class _Candidate:
    change: PullRequest
    opened: datetime
    #: When it stopped being open; None while nothing says it did.
    closed: datetime | None


def _by_head(
    named: Sequence[NamedChange],
    states: Mapping[PullRequest, ChangeState],
    heads: Mapping[PullRequest, str],
) -> dict[str, list[_Candidate]]:
    """The session's changes by head branch, each list in opening order."""
    found: dict[str, list[_Candidate]] = {}
    for item in named:
        state = states.get(item.change, ChangeState())
        head = state.head or item.head or heads.get(item.change)
        if head is None or head in DEFAULT_BRANCHES:
            continue
        opened = instant(state.opened_at or item.at)
        closed = None if state.closed_at is None else instant(state.closed_at)
        found.setdefault(head, []).append(_Candidate(item.change, opened, closed))
    for head, items in found.items():
        items.sort(key=lambda c: (c.opened, c.change))
        # One branch has one open pull request in a repository at a time, so
        # opening the next says the one before had closed.
        for i, item_ in enumerate(items):
            later = next(
                (
                    c.opened
                    for c in items[i + 1 :]
                    if c.change.repository == item_.change.repository
                ),
                None,
            )
            if item_.closed is None and later is not None:
                found[head][i] = _Candidate(item_.change, item_.opened, later)
    return found


def post_turns(
    turns: Sequence[TurnStamp],
    session: SessionChanges,
    states: Mapping[PullRequest, ChangeState] | None = None,
    heads: Mapping[PullRequest, str] | None = None,
) -> tuple[PostedTurn, ...]:
    """Post each turn of one session by :data:`POSTING_RULE`, in turn order.

    ``states`` says what became of the changes, where a source could tell;
    ``heads`` the head branches other sessions named, for a change this one
    only pushed to.
    """
    if not session.named:
        return tuple(PostedTurn(None, unposted=Unposted.NO_CHANGE) for _ in turns)
    by_head = _by_head(session.named, states or {}, heads or {})
    branches = _Branches(session.branches)
    openings = sorted((instant(c.at), c.change) for c in session.named if c.opened)
    times = [at for at, _ in openings]

    def post(stamp: TurnStamp) -> PostedTurn:
        if stamp.at is None:
            return PostedTurn(None, unposted=Unposted.NO_TIME)
        when = instant(stamp.at)
        branch = branches.at(stamp, when)
        for candidate in by_head.get(branch or "", ()):
            if candidate.closed is None or when < candidate.closed:
                return PostedTurn(candidate.change, Route.BRANCH)
        index = bisect_right(times, when)
        if index < len(openings):
            return PostedTurn(openings[index][1], Route.NEXT)
        return PostedTurn(None, unposted=Unposted.NO_MATCH)

    return tuple(post(stamp) for stamp in turns)
