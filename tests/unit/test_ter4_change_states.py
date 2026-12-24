"""The two sources of pull request states (ADR 0010, TER-PST-004)."""

from __future__ import annotations

import json
import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest

from ter.adapters.driven import change_states
from ter.adapters.driven.change_states import (
    ChangeStatesError,
    FirstKnownStates,
    GitChangeStates,
    GitHubListStates,
)
from ter.adapters.driven.in_memory import InMemoryChangeStates
from ter.domain.changes import ChangeOutcome, ChangeState, PullRequest

from tests.contract.repository_fixture import git

pytestmark = pytest.mark.req("TER-PST-004")
DAY = date(2026, 12, 24)


def _pr(number: int) -> PullRequest:
    return PullRequest("o/r", number)


def _clone(
    root: Path, *subjects: str, url: str | None = "https://github.com/o/r"
) -> Path:
    root.mkdir(exist_ok=True)
    git(root, "init", "-q")
    if url:
        git(root, "remote", "add", "origin", url)
    for i, subject in enumerate(subjects):
        when = f"2026-12-{i + 1:02d}T09:00:00+00:00"
        git(root, "commit", "-q", "--allow-empty", "-m", subject, date=when)
    return root


def test_git_reads_merges_and_squashes(tmp_path: Path) -> None:
    clone = _clone(
        tmp_path,
        "Add a thing (#7)",
        "Merge pull request #8 from o/feature/x",
        "Mention (#9) in passing",
        'Revert "Add a thing (#7)" (#10)',
        "Follow up on a thing (#7)",
    )
    states = GitChangeStates([clone], DAY)
    # A squash does not keep the branch, and the first commit to name it is it.
    assert states.state(_pr(7)) == ChangeState(
        ChangeOutcome.MERGED,
        closed_at=datetime(2026, 12, 1, 9, tzinfo=UTC),
        read_on=DAY,
    )
    assert states.state(_pr(8)).head == "feature/x"
    assert states.state(_pr(9)) == ChangeState()
    assert states.state(_pr(10)).outcome is ChangeOutcome.MERGED


def test_a_mention_on_a_merged_branch_merges_nothing(tmp_path: Path) -> None:
    clone = _clone(tmp_path, "Start")
    git(clone, "checkout", "-q", "-b", "f")
    git(clone, "commit", "-q", "--allow-empty", "-m", "Follow up on (#30)")
    # A pull request into the branch, which the default branch gets later.
    inner = "Merge pull request #4 from o/inner"
    git(clone, "commit", "-q", "--allow-empty", "-m", inner)
    git(clone, "checkout", "-q", "main")
    outer = "Merge pull request #5 from o/f"
    git(clone, "merge", "-q", "--no-ff", "f", "-m", outer)
    states = GitChangeStates([clone], DAY)
    assert states.state(_pr(30)) == ChangeState()
    assert states.state(_pr(4)).head == "inner"
    assert states.state(_pr(5)).head == "f"


def test_a_merge_commit_wins_over_a_title_that_names_its_number(tmp_path: Path) -> None:
    clone = _clone(tmp_path, "Prepare (#8)", "Merge pull request #8 from o/f")
    state = GitChangeStates([clone], DAY).state(_pr(8))
    assert state.head == "f" and state.closed_at is not None
    assert state.closed_at.day == 2


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/O/R.git",
        "git@github.com:o/r.git",
        "ssh://git@github.com/o/r",
        "https://github.com/o/r/",
    ],
)
def test_git_knows_the_repository_by_its_origin(tmp_path: Path, url: str) -> None:
    clone = _clone(tmp_path, "X (#1)", url=url)
    assert GitChangeStates([clone], DAY).state(_pr(1)).closed_at is not None


def test_git_reads_the_default_branch_not_the_one_checked_out(tmp_path: Path) -> None:
    clone = _clone(tmp_path, "X (#1)")
    git(clone, "checkout", "-q", "-b", "f")
    git(clone, "commit", "-q", "--allow-empty", "-m", "Y (#2)")
    states = GitChangeStates([clone], DAY)
    assert states.state(_pr(1)) != ChangeState()
    assert states.state(_pr(2)) == ChangeState()


def test_git_refuses_what_it_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    # Not inside a working tree, wherever the tests run.
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    with pytest.raises(ChangeStatesError, match="cannot read the clone"):
        GitChangeStates([empty], DAY)
    with pytest.raises(ChangeStatesError, match="cannot read the clone"):
        GitChangeStates([tmp_path / "absent"], DAY)
    with pytest.raises(ChangeStatesError, match="not a GitHub address"):
        GitChangeStates(
            [_clone(tmp_path / "lab", "X", url="https://gitlab.com/o/r")], DAY
        )
    with pytest.raises(ChangeStatesError, match="no main or master"):
        GitChangeStates([_clone(tmp_path / "bare")], DAY)
    monkeypatch.setattr(change_states.shutil, "which", lambda _: None)
    with pytest.raises(ChangeStatesError, match="not on PATH"):
        GitChangeStates([], DAY)


def _row(**changes: Any) -> dict[str, Any]:
    row = {
        "number": 1,
        "state": "CLOSED",
        "createdAt": "2026-12-01T08:00:00Z",
        "closedAt": "2026-12-01T09:00:00Z",
        "mergedAt": None,
        "headRefName": "f",
        "url": "https://github.com/o/r/pull/1",
    }
    return {**row, **changes}


def _write(path: Path, doc: Any) -> Path:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_the_list_holds_every_state(tmp_path: Path) -> None:
    rows = [
        _row(),
        _row(state="OPEN", url="https://github.com/o/r/pull/2", headRefName=""),
        _row(
            state="MERGED",
            url="https://github.com/o/r/pull/3",
            mergedAt="2026-12-01T10:00:00Z",
        ),
    ]
    path = _write(tmp_path / "pulls.json", rows)
    states = GitHubListStates([path], DAY)
    start = datetime(2026, 12, 1, 8, tzinfo=UTC)
    assert states.state(_pr(1)) == ChangeState(
        ChangeOutcome.CLOSED, start, start.replace(hour=9), "f", DAY
    )
    assert states.state(_pr(2)) == ChangeState(
        ChangeOutcome.OPEN, start, None, None, DAY
    )
    assert states.state(_pr(3)).closed_at == start.replace(hour=10)


def test_the_list_was_read_the_day_its_file_was_written(tmp_path: Path) -> None:
    path = _write(tmp_path / "pulls.json", [_row()])
    noon = datetime(2026, 11, 5, 12).timestamp()
    os.utime(path, (noon, noon))
    assert GitHubListStates([path]).state(_pr(1)).read_on == date(2026, 11, 5)


@pytest.mark.parametrize(
    ("doc", "why"),
    [
        ({}, "not a list"),
        ([3], "item 0: not an object"),
        ([_row(url=None)], "no pull request address"),
        ([_row(url="https://github.com/o/r/issues/1")], "no pull request address"),
        ([_row(), _row(state="merged")], "item 1: 'state'"),
        ([_row(state=[])], "'state'"),
        ([_row(closedAt=None)], "neither"),
        ([_row(closedAt=3)], "'closedAt' is not a time"),
        ([_row(createdAt="soon")], "'createdAt' is not a time"),
    ],
)
def test_a_list_it_cannot_read_is_refused(tmp_path: Path, doc: Any, why: str) -> None:
    with pytest.raises(ChangeStatesError, match=why):
        GitHubListStates([_write(tmp_path / "pulls.json", doc)])


def test_a_file_that_is_not_json_is_refused(tmp_path: Path) -> None:
    (tmp_path / "pulls.json").write_bytes(b"\xff{")
    for name in ("pulls.json", "absent.json"):
        with pytest.raises(ChangeStatesError, match="cannot read"):
            GitHubListStates([tmp_path / name])


def test_the_first_source_that_knows_a_change_answers() -> None:
    merged = ChangeState(ChangeOutcome.MERGED, head="f")
    other = ChangeState(ChangeOutcome.CLOSED, head="g")
    states = FirstKnownStates(
        [
            InMemoryChangeStates({_pr(1): merged}),
            InMemoryChangeStates({_pr(1): other, _pr(2): other}),
        ]
    )
    assert [states.state(_pr(n)) for n in (1, 2, 3)] == [merged, other, ChangeState()]
    assert states.name == "in-memory+in-memory"
    assert FirstKnownStates([]).name == "none"
