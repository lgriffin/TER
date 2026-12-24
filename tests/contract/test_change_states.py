"""Contract suite for the ``ChangeStates`` port (ADR 0010, TER-PST-004).

A Git clone, a saved ``gh pr list`` and the in-memory fake are given the same
two merged pull requests and must answer alike.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from ter.adapters.driven.change_states import (
    FirstKnownStates,
    GitChangeStates,
    GitHubListStates,
)
from ter.adapters.driven.in_memory import InMemoryChangeStates
from ter.domain.changes import ChangeOutcome, ChangeState, PullRequest
from ter.ports import ChangeStates

from .repository_fixture import git

READ_ON = date(2026, 12, 24)
FIRST, SECOND = PullRequest("o/r", 1), PullRequest("o/r", 2)
MERGED = {
    FIRST: datetime(2026, 12, 1, 9, tzinfo=UTC),
    SECOND: datetime(2026, 12, 2, 9, tzinfo=UTC),
}
Factory = Callable[[Path], ChangeStates]


def _git(tmp: Path) -> ChangeStates:
    git(tmp, "init", "-q")
    git(tmp, "remote", "add", "origin", "git@github.com:O/R.git")
    for change, when in MERGED.items():
        subject = f"Merge pull request #{change.number} from o/branch-{change.number}"
        git(tmp, "commit", "-q", "--allow-empty", "-m", subject, date=when.isoformat())
    return GitChangeStates([tmp], READ_ON)


def _list(tmp: Path) -> ChangeStates:
    path = tmp / "pulls.json"
    rows = [
        {
            "number": change.number,
            "state": "MERGED",
            "mergedAt": when.isoformat().replace("+00:00", "Z"),
            "headRefName": f"branch-{change.number}",
            "url": f"https://github.com/O/R/pull/{change.number}",
        }
        for change, when in MERGED.items()
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")
    return GitHubListStates([path], READ_ON)


def _memory(tmp: Path) -> ChangeStates:
    return InMemoryChangeStates(
        {
            c: ChangeState(
                ChangeOutcome.MERGED,
                closed_at=when,
                head=f"branch-{c.number}",
                read_on=READ_ON,
            )
            for c, when in MERGED.items()
        }
    )


def _first(tmp: Path) -> ChangeStates:
    return FirstKnownStates([InMemoryChangeStates({}), _list(tmp)])


@pytest.fixture(
    params=[_git, _list, _memory, _first],
    ids=["git", "github-list", "in-memory", "first-known"],
)
def states(request: pytest.FixtureRequest, tmp_path: Path) -> ChangeStates:
    factory: Factory = request.param
    return factory(tmp_path)


@pytest.mark.req("TER-PST-004")
def test_adapter_satisfies_the_port(states: ChangeStates) -> None:
    assert isinstance(states, ChangeStates)
    assert states.name


@pytest.mark.req("TER-PST-004")
def test_a_merged_change_has_its_close_head_and_day_read(states: ChangeStates) -> None:
    for change, when in MERGED.items():
        assert states.state(change) == ChangeState(
            ChangeOutcome.MERGED,
            closed_at=when,
            head=f"branch-{change.number}",
            read_on=READ_ON,
        )


@pytest.mark.req("TER-PST-004")
@pytest.mark.parametrize(
    "change", [PullRequest("o/r", 3), PullRequest("o/other", 1)], ids=str
)
def test_a_change_the_source_cannot_tell_is_unknown(
    states: ChangeStates, change: PullRequest
) -> None:
    assert states.state(change) == ChangeState(ChangeOutcome.UNKNOWN)


@pytest.mark.req("TER-PST-004")
def test_the_same_change_yields_an_equal_state(states: ChangeStates) -> None:
    assert states.state(FIRST) == states.state(FIRST)
