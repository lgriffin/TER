"""The posting rule ``branch-then-next/1`` (ADR 0010, TER-PST-001)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from ter.domain.changes import (
    POSTING_RULE,
    BranchMark,
    ChangeOutcome,
    ChangeState,
    NamedChange,
    PostedTurn,
    PullRequest,
    Route,
    SessionChanges,
    TurnStamp,
    Unposted,
    instant,
    post_turns,
)

pytestmark = pytest.mark.req("TER-PST-001")

ONE, TWO = PullRequest("o/r", 1), PullRequest("o/r", 2)
ELSEWHERE = PullRequest("o/other", 1)


def at(minute: int) -> datetime:
    return datetime(2026, 12, 1, 10, tzinfo=UTC) + timedelta(minutes=minute)


def opened(change: PullRequest, minute: int, head: str | None = None) -> NamedChange:
    return NamedChange(change, at(minute), True, head)


def touched(change: PullRequest, minute: int, head: str | None = None) -> NamedChange:
    return NamedChange(change, at(minute), False, head)


def closed(minute: int) -> ChangeState:
    return ChangeState(ChangeOutcome.MERGED, closed_at=at(minute))


def post(
    minute: int,
    *named: NamedChange,
    on: tuple[BranchMark, ...] = (),
    states: dict[PullRequest, ChangeState] | None = None,
    heads: dict[PullRequest, str] | None = None,
    agent: str | None = None,
) -> PostedTurn:
    (turn,) = post_turns(
        [TurnStamp(at(minute), agent)], SessionChanges(named, on), states, heads
    )
    return turn


def mark(
    minute: int, branch: str, agent: str | None = None, named: bool = True
) -> BranchMark:
    return BranchMark(at(minute), branch, agent, named)


BRANCH_ONE, NEXT_ONE = PostedTurn(ONE, Route.BRANCH), PostedTurn(ONE, Route.NEXT)
BRANCH_TWO, NEXT_TWO = PostedTurn(TWO, Route.BRANCH), PostedTurn(TWO, Route.NEXT)
NO_MATCH = PostedTurn(None, unposted=Unposted.NO_MATCH)


def test_the_rule_has_a_name_and_version() -> None:
    assert POSTING_RULE == "branch-then-next/1"


def test_a_session_that_names_no_change_is_unposted() -> None:
    assert post(1) == PostedTurn(None, unposted=Unposted.NO_CHANGE)


def test_a_turn_with_no_time_is_unposted() -> None:
    session = SessionChanges((opened(ONE, 5),))
    (turn,) = post_turns([TurnStamp(None)], session)
    assert turn == PostedTurn(None, unposted=Unposted.NO_TIME)


def test_a_turn_on_the_head_branch_goes_to_its_change_before_and_after_opening() -> (
    None
):
    on = (mark(0, "f"),)
    assert post(1, opened(ONE, 5, "f"), on=on) == BRANCH_ONE
    assert post(9, opened(ONE, 5, "f"), on=on) == BRANCH_ONE


def test_the_branch_wins_over_the_next_opening() -> None:
    named = (opened(TWO, 5, "g"), opened(ONE, 8, "f"))
    assert post(1, *named, on=(mark(0, "f"),)) == BRANCH_ONE


def test_a_mark_counts_from_its_own_moment() -> None:
    on = (mark(3, "f"),)
    named = (opened(TWO, 5, "g"), opened(ONE, 8, "f"))
    assert post(2, *named, on=on) == NEXT_TWO
    assert post(3, *named, on=on) == BRANCH_ONE


def test_a_turn_elsewhere_goes_to_the_next_change_opened() -> None:
    named = (opened(ONE, 5, "f"), opened(TWO, 8, "g"))
    on = (mark(0, "main"),)
    assert post(1, *named, on=on) == NEXT_ONE
    assert post(6, *named, on=on) == NEXT_TWO
    # The opening itself is over at its own moment.
    assert post(5, *named, on=on) == NEXT_TWO
    assert post(8, *named, on=on) == NO_MATCH


def test_only_an_opened_change_is_a_next_one() -> None:
    assert post(1, touched(ONE, 5, "f"), on=(mark(0, "g"),)) == NO_MATCH
    assert post(1, touched(ONE, 5, "f"), on=(mark(0, "f"),)) == BRANCH_ONE


def test_work_after_the_merge_is_not_the_changes() -> None:
    on, states = (mark(0, "f"),), {ONE: closed(10)}
    named = (opened(ONE, 5, "f"),)
    assert post(9, *named, on=on, states=states) == BRANCH_ONE
    assert post(10, *named, on=on, states=states) == NO_MATCH
    assert post(11, *named, opened(TWO, 20, "g"), on=on, states=states) == NEXT_TWO


def test_a_reused_branch_moves_to_the_later_change_at_the_merge() -> None:
    named = (opened(ONE, 5, "f"), opened(TWO, 20, "f"))
    on = (mark(0, "f"),)
    states = {ONE: closed(10)}
    assert post(9, *named, on=on, states=states) == BRANCH_ONE
    assert post(12, *named, on=on, states=states) == BRANCH_TWO


def test_a_reused_branch_moves_at_the_next_opening_when_no_state_is_known() -> None:
    named = (opened(ONE, 5, "f"), opened(TWO, 20, "f"))
    on = (mark(0, "f"),)
    assert post(19, *named, on=on) == BRANCH_ONE
    assert post(20, *named, on=on) == BRANCH_TWO


def test_one_branch_name_in_two_repositories_closes_neither() -> None:
    named = (opened(ONE, 5, "f"), opened(ELSEWHERE, 6, "f"))
    assert post(30, *named, on=(mark(0, "f"),)) == BRANCH_ONE


def test_the_opening_time_a_source_gives_orders_reused_branches() -> None:
    # The session only touched ONE, long after another opened it.
    named = (touched(ONE, 25, "f"), opened(TWO, 20, "f"))
    states = {
        ONE: ChangeState(ChangeOutcome.MERGED, opened_at=at(-60), closed_at=at(10))
    }
    assert post(5, *named, on=(mark(0, "f"),), states=states) == BRANCH_ONE
    assert post(15, *named, on=(mark(0, "f"),), states=states) == BRANCH_TWO


def test_a_head_comes_from_the_source_then_the_session_then_other_sessions() -> None:
    on = (mark(0, "f"),)
    said = {ONE: ChangeState(ChangeOutcome.OPEN, head="f")}
    assert post(1, touched(ONE, 5, "wrong"), on=on, states=said) == BRANCH_ONE
    assert post(1, touched(ONE, 5, "g"), on=on, heads={ONE: "f"}) == NO_MATCH
    assert post(1, touched(ONE, 5), on=on, heads={ONE: "f"}) == BRANCH_ONE
    assert post(1, touched(ONE, 5), on=on) == NO_MATCH


@pytest.mark.parametrize("branch", ["main", "master"])
def test_a_default_branch_is_no_changes_head(branch: str) -> None:
    assert post(1, touched(ONE, 5, branch), on=(mark(0, branch),)) == NO_MATCH


def test_a_change_with_no_known_head_does_not_hide_the_next() -> None:
    named = (touched(TWO, 4), touched(ONE, 5, "f"))
    assert post(1, *named, on=(mark(0, "f"),)) == BRANCH_ONE


def test_a_subagent_works_on_the_branch_it_named_else_on_its_parents() -> None:
    named = (opened(ONE, 5, "f"), opened(TWO, 8, "g"))
    on = (mark(0, "f"), mark(0, "main", "a", named=False), mark(3, "g", "a"))
    assert post(1, *named, on=on, agent="a") == BRANCH_ONE
    assert post(3, *named, on=on, agent="a") == BRANCH_TWO
    assert post(3, *named, on=on) == BRANCH_ONE
    assert post(3, *named, on=on, agent="other") == BRANCH_ONE


def test_a_subagent_that_chose_a_default_branch_is_on_it() -> None:
    named = (opened(TWO, 4, "g"), opened(ONE, 5, "f"))
    on = (mark(0, "f"), mark(0, "main", "a"))
    assert post(1, *named, on=on, agent="a") == NEXT_TWO
    stamped = (mark(0, "f"), mark(0, "g", "a", named=False))
    assert post(1, *named, on=stamped, agent="a") == BRANCH_TWO


def test_turns_come_back_in_the_order_given() -> None:
    session = SessionChanges((opened(ONE, 5), opened(TWO, 8)))
    stamps = [TurnStamp(at(m)) for m in (6, 1, 9)]
    assert post_turns(stamps, session) == (NEXT_TWO, NEXT_ONE, NO_MATCH)


def test_times_compare_across_zones() -> None:
    plus_two = timezone(timedelta(hours=2))
    moved = instant(datetime(2026, 1, 1, 12, tzinfo=plus_two))
    assert moved == datetime(2026, 1, 1, 10, tzinfo=UTC) and moved.tzinfo is UTC
    assert instant(datetime(2026, 1, 1, 12)) == datetime(2026, 1, 1, 12, tzinfo=UTC)
    # The first hour of the calendar has no earlier instant to move to.
    assert instant(datetime(1, 1, 1, tzinfo=plus_two)).tzinfo is UTC
