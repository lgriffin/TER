"""What became of a pull request, as :class:`~ter.ports.driven.ChangeStates`.

Two sources, neither of which goes to the network (ADR 0010):

* :class:`GitChangeStates` reads the history of local clones. A merge commit
  names its pull request, head branch and time, and a squashed one its number
  and time. History cannot tell an open pull request from one closed unmerged,
  so anything else is unknown.
* :class:`GitHubListStates` reads the list the GitHub CLI prints::

      gh pr list --state all --limit 1000 \\
        --json number,state,createdAt,closedAt,mergedAt,headRefName,url

  which holds every state. The states are as of when that was run.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

from ...domain.changes import ChangeOutcome, ChangeState, PullRequest
from ...ports.driven import ChangeStates
from .repository.git import run_git

__all__ = [
    "ChangeStatesError",
    "FirstKnownStates",
    "GitChangeStates",
    "GitHubListStates",
]


class ChangeStatesError(ValueError):
    """A source of pull request states that cannot be read."""


#: The ``owner/name`` a GitHub remote address ends in.
_REMOTE = re.compile(r"github\.com[:/]+([\w.-]+/[\w.-]+?)(?:\.git)?/?$", re.IGNORECASE)
_MERGE = re.compile(r"^Merge pull request #(\d{1,9}) from [^/\s]+/(\S+)$")
_SQUASH = re.compile(r"\(#(\d{1,9})\)$")
_FIELD = "\x1f"
#: Where a clone's default branch is, first found first.
_DEFAULT_REFS = ("origin/HEAD", "origin/main", "origin/master", "main", "master")


class GitChangeStates:
    """Merged pull requests, from the default branch of each clone."""

    name = "git"

    def __init__(self, clones: Iterable[str | Path], read_on: date) -> None:
        git = shutil.which("git")
        if git is None:
            raise ChangeStatesError("the git executable is not on PATH")
        self._states: dict[PullRequest, ChangeState] = {}
        for clone in clones:
            root = Path(clone)
            remote = _REMOTE.search(
                self._run(git, root, ["config", "--get", "remote.origin.url"]).strip()
            )
            if remote is None:
                raise ChangeStatesError(f"{root}: its origin is not a GitHub address")
            self._read(git, root, remote.group(1).lower(), read_on)

    @staticmethod
    def _run(git: str, root: Path, args: Sequence[str]) -> str:
        try:
            run = run_git(git, root, args)
        except OSError as exc:
            raise ChangeStatesError(f"cannot read the clone {root}: {exc}") from None
        if run.returncode != 0:
            why = run.stderr.decode("utf-8", "replace").strip() or "git failed"
            raise ChangeStatesError(f"cannot read the clone {root}: {why}")
        return run.stdout.decode("utf-8", "replace")

    def _read(self, git: str, root: Path, repository: str, read_on: date) -> None:
        for ref in _DEFAULT_REFS:
            try:
                self._run(
                    git, root, ["rev-parse", "--verify", "-q", f"{ref}^{{commit}}"]
                )
            except ChangeStatesError:
                continue
            break
        else:
            raise ChangeStatesError(f"{root} has no main or master branch to read")
        log = self._run(
            git, root, ["log", "--reverse", f"--format=%cI{_FIELD}%s", ref, "--"]
        )
        squashed: dict[PullRequest, ChangeState] = {}
        for line in log.splitlines():
            stamp, sep, subject = line.partition(_FIELD)
            merge = _MERGE.match(subject)
            found = merge or _SQUASH.search(subject)
            if not sep or found is None:
                continue
            change = PullRequest(repository, int(found.group(1)))
            state = ChangeState(
                ChangeOutcome.MERGED,
                closed_at=datetime.fromisoformat(stamp),
                head=merge.group(2) if merge else None,
                read_on=read_on,
            )
            # The first commit to name it merged it; a later one repeats it.
            (self._states if merge else squashed).setdefault(change, state)
        for change, state in squashed.items():
            self._states.setdefault(change, state)

    def state(self, change: PullRequest) -> ChangeState:
        return self._states.get(change, ChangeState())


_ADDRESS = re.compile(r"^https://github\.com/([\w.-]+/[\w.-]+)/pull/(\d{1,9})$")
_OUTCOMES = {
    "MERGED": ChangeOutcome.MERGED,
    "CLOSED": ChangeOutcome.CLOSED,
    "OPEN": ChangeOutcome.OPEN,
}


class GitHubListStates:
    """Pull request states from files of ``gh pr list --json`` output.

    ``read_on`` is the day each file was written when not given, since the
    list does not carry the day it was read.
    """

    name = "github-list"

    def __init__(
        self, files: Iterable[str | Path], read_on: date | None = None
    ) -> None:
        self._states: dict[PullRequest, ChangeState] = {}
        for file in files:
            path = Path(file)
            try:
                rows = json.loads(path.read_text(encoding="utf-8-sig"))
                day = read_on or date.fromtimestamp(path.stat().st_mtime)
            except (OSError, ValueError, RecursionError) as exc:
                raise ChangeStatesError(f"cannot read {path}: {exc}") from None
            if not isinstance(rows, list):
                raise ChangeStatesError(f"{path} is not a list of pull requests")
            for i, row in enumerate(rows):
                try:
                    change, state = _row(row, day)
                except ChangeStatesError as exc:
                    raise ChangeStatesError(f"{path}, item {i}: {exc}") from None
                self._states[change] = state

    def state(self, change: PullRequest) -> ChangeState:
        return self._states.get(change, ChangeState())


def _row(row: object, day: date) -> tuple[PullRequest, ChangeState]:
    if not isinstance(row, dict):
        raise ChangeStatesError("not an object")
    url, said = row.get("url"), row.get("state")
    address = _ADDRESS.match(url) if isinstance(url, str) else None
    if address is None:
        raise ChangeStatesError("no pull request address in 'url'")
    outcome = _OUTCOMES.get(said) if isinstance(said, str) else None
    if outcome is None:
        raise ChangeStatesError("'state' is not MERGED, CLOSED or OPEN")
    closed = _time(row, "mergedAt") or _time(row, "closedAt")
    if outcome is ChangeOutcome.OPEN:
        closed = None
    elif closed is None:
        raise ChangeStatesError("closed, with neither 'mergedAt' nor 'closedAt'")
    head = row.get("headRefName")
    return PullRequest(address.group(1).lower(), int(address.group(2))), ChangeState(
        outcome,
        opened_at=_time(row, "createdAt"),
        closed_at=closed,
        head=head if isinstance(head, str) and head else None,
        read_on=day,
    )


def _time(row: Mapping[str, Any], key: str) -> datetime | None:
    value = row.get(key)
    if value is None:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        raise ChangeStatesError(f"{key!r} is not a time") from None


class FirstKnownStates:
    """Several sources as one: the first that knows a change answers."""

    def __init__(self, sources: Sequence[ChangeStates]) -> None:
        self._sources = tuple(sources)
        self.name = "+".join(s.name for s in self._sources) or "none"

    def state(self, change: PullRequest) -> ChangeState:
        for source in self._sources:
            state = source.state(change)
            if state.outcome is not ChangeOutcome.UNKNOWN:
                return state
        return ChangeState()
