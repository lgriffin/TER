"""Pull requests and branches read from Claude Code transcripts
(TER-SRC-034, TER-SRC-035)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from ter.adapters.driven.claude_code import ClaudeCodeJsonlSource
from ter.adapters.driven.claude_code.pull_requests import (
    TranscriptChanges,
    session_changes,
)
from ter.domain.changes import (
    BranchMark,
    NamedChange,
    PullRequest,
    SessionChanges,
    TurnStamp,
)

ONE, TWO = PullRequest("o/r", 1), PullRequest("o/r", 2)
START = datetime(2026, 12, 1, 10, tzinfo=UTC)


def at(second: float) -> datetime:
    return START + timedelta(seconds=second)


def url(number: int, repository: str = "o/r") -> str:
    return f"https://github.com/{repository}/pull/{number}"


class Transcript:
    """Builds a transcript's records and reads them."""

    def __init__(self, agent: str | None = None) -> None:
        self.changes = TranscriptChanges(agent)
        self.calls = 0

    def feed(self, second: float, record: dict[str, Any]) -> Transcript:
        self.changes.read(record, at(second))
        return self

    def link(self, second: float, number: Any, repository: Any = "o/r") -> Transcript:
        return self.feed(
            second,
            {"type": "pr-link", "prNumber": number, "prRepository": repository},
        )

    def call(self, second: float, name: str, given: Any) -> Transcript:
        self.calls += 1
        block = {
            "type": "tool_use",
            "id": f"c{self.calls}",
            "name": name,
            "input": given,
        }
        return self.feed(second, {"type": "assistant", "message": {"content": [block]}})

    def result(self, second: float, content: Any) -> Transcript:
        block = {
            "type": "tool_result",
            "tool_use_id": f"c{self.calls}",
            "content": content,
        }
        return self.feed(second, {"type": "user", "message": {"content": [block]}})

    def run(
        self, second: float, command: str, output: Any = "", tool: str = "Bash"
    ) -> Transcript:
        self.call(second, tool, {"command": command})
        return self.result(second + 1, output)

    def read(self) -> SessionChanges:
        return session_changes([self.changes])

    @property
    def branches(self) -> list[str]:
        return [m.branch for m in self.changes.marks]


# --- links ---------------------------------------------------------------------


@pytest.mark.req("TER-SRC-034")
def test_each_linked_pull_request_is_named_once_at_its_first_link() -> None:
    t = Transcript().link(9, 2).link(3, 1, "O/R").link(5, 1)
    assert t.read().named == (NamedChange(ONE, at(3)), NamedChange(TWO, at(9)))


@pytest.mark.req("TER-SRC-034")
@pytest.mark.parametrize(
    ("number", "repository"),
    [
        (0, "o/r"),
        (-1, "o/r"),
        (True, "o/r"),
        ("1", "o/r"),
        (None, "o/r"),
        (1, None),
        (1, "o"),
        (1, "o/r/x"),
        (1, 7),
    ],
)
def test_a_link_that_names_no_pull_request_is_passed_over(
    number: Any, repository: Any
) -> None:
    assert Transcript().link(1, number, repository).read() == SessionChanges()


@pytest.mark.req("TER-SRC-034")
def test_a_fact_with_no_time_is_passed_over() -> None:
    changes = TranscriptChanges()
    changes.read({"type": "pr-link", "prNumber": 1, "prRepository": "o/r"}, None)
    changes.read({"type": "user", "gitBranch": "f"}, None)
    assert session_changes([changes]) == SessionChanges()


# --- opened --------------------------------------------------------------------


@pytest.mark.req("TER-SRC-035")
@pytest.mark.parametrize(
    "command",
    [
        "gh pr create --head f --title x",
        "gh pr create -H f --fill",
        "gh pr create --head=f --body 'see #9'",
        "gh pr create --head someone:f",
        "cd x && gh pr create --head f | cat",
        "gh pr create \\\n  --title x \\\n  --head f",
        "gh api repos/o/r/pulls -f title=x -f head=f -f base=main",
        "gh api -X POST repos/o/r/pulls -f head=o:f",
        "git checkout -b f && gh pr create --fill",
        'git switch -c f; gh pr create --head "$BRANCH"',
    ],
)
def test_a_command_that_opens_a_pull_request_names_it_and_its_head(
    command: str,
) -> None:
    named = Transcript().run(1, command, f"Creating...\n{url(1)}\n").read().named
    assert named == (NamedChange(ONE, at(2), True, "f"),)


@pytest.mark.req("TER-SRC-035")
@pytest.mark.parametrize(
    "command",
    [
        "gh pr view 1",
        "gh pr create --dry-run --head f",
        "gh api repos/o/r/pulls",
        "gh api -X PATCH repos/o/r/pulls -f head=f",
        "gh api repos/o/r/pulls/1/comments -f body=x",
        "echo gh pr create",
        "gh",
        "git",
    ],
)
def test_other_commands_open_nothing(command: str) -> None:
    assert Transcript().run(1, command, url(1)).read().named == ()


@pytest.mark.req("TER-SRC-035")
def test_a_powershell_call_and_a_tool_open_pull_requests_too() -> None:
    shell = Transcript().run(1, "gh pr create `\n --head f", url(1), "PowerShell")
    assert shell.read().named == (NamedChange(ONE, at(2), True, "f"),)
    tool = Transcript().call(1, "mcp__github__create_pull_request", {"head": "f"})
    tool.result(2, [{"type": "text", "text": json.dumps({"html_url": url(1)})}, 3])
    assert tool.read().named == (NamedChange(ONE, at(2), True, "f"),)
    odd = Transcript().call(1, "mcp__github__create_pull_request", {"head": 3})
    assert odd.result(2, url(1)).read().named == (NamedChange(ONE, at(2), True),)


@pytest.mark.req("TER-SRC-035")
def test_the_address_alone_on_its_line_is_the_new_one() -> None:
    output = f"Follows {url(2)}\n{url(1)}\n"
    named = Transcript().run(1, "gh pr create --head f", output).read().named
    assert [n.change for n in named] == [ONE]
    # Two addresses inside text do not say which is new.
    vague = f"see {url(2)} and {url(1)}"
    assert Transcript().run(1, "gh pr create --head f", vague).read().named == ()


@pytest.mark.req("TER-SRC-035")
def test_one_call_can_open_several() -> None:
    both = "gh pr create --head f; gh pr create --head g"
    named = Transcript().run(1, both, f"{url(1)}\n{url(2)}").read().named
    assert [(n.change, n.head) for n in named] == [(ONE, "f"), (TWO, "g")]
    # A loop prints more addresses than it has create commands.
    loop = "for b in f g; do gh pr create --head $b; done"
    named = Transcript().run(1, loop, f"{url(1)}\n{url(2)}").read().named
    assert [(n.change, n.opened, n.head) for n in named] == [
        (ONE, True, None),
        (TWO, True, None),
    ]


@pytest.mark.req("TER-SRC-034", "TER-SRC-035")
def test_an_opened_pull_request_keeps_its_opening_over_its_links() -> None:
    t = Transcript().run(1, "gh pr create --head f", url(1)).link(1.9, 1).link(9, 1)
    assert t.read().named == (NamedChange(ONE, at(2), True, "f"),)
    # Printed again by a later create, the first opening stands.
    t.run(20, "gh pr create --head g", url(1))
    assert t.read().named == (NamedChange(ONE, at(2), True, "f"),)


@pytest.mark.req("TER-SRC-035")
def test_a_create_whose_output_was_dropped_is_known_by_its_link() -> None:
    def named(link: float) -> tuple[NamedChange, ...]:
        t = Transcript().run(10, "gh pr create --head f", "[redacted]")
        return t.link(link, 1).read().named

    assert named(10) == (NamedChange(ONE, at(10), True, "f"),)
    assert named(16) == (NamedChange(ONE, at(16), True, "f"),)
    assert named(17) == (NamedChange(ONE, at(17)),)
    assert named(9) == (NamedChange(ONE, at(9)),)


@pytest.mark.req("TER-SRC-035")
def test_one_dropped_create_claims_one_link() -> None:
    t = Transcript().run(10, "gh pr create --head f", "").link(11, 1).link(12, 2)
    assert [(n.change, n.opened) for n in t.read().named] == [(ONE, True), (TWO, False)]


# --- branches --------------------------------------------------------------------


@pytest.mark.req("TER-SRC-035")
@pytest.mark.parametrize(
    ("command", "branch"),
    [
        ("git checkout -b f", "f"),
        ("git checkout -B f origin/main", "f"),
        ("git switch --create f", "f"),
        ("git switch f", "f"),
        ("git -C ../w checkout -b a/b.c", "a/b.c"),
        ("git -c k=v --no-pager switch f", "f"),
        ("git worktree add ../w -b f", "f"),
        ("git push -u origin f", "f"),
        ("git push origin HEAD:refs/heads/f", "f"),
        ("git push origin @:f", "f"),
        ("git push origin +f:refs/heads/f", "f"),
        ("git push origin +g:f", None),
        ("git worktree add ../w f", "f"),
        ("git worktree add --force ../w a/f", "a/f"),
        ("git worktree add ../w/f/", "f"),
        ("git worktree add 'C:\\w\\f'", "f"),
        ("git worktree add --detach ../w", None),
        ("git worktree add ../w origin/main", None),
        ("git worktree add ../w 0b73dbc", None),
        ("git worktree add", None),
        ("/usr/bin/git push origin f", "f"),
        ("git push", None),
        ("git push origin HEAD", None),
        ("git push origin :f", None),
        ("git push origin --delete f", None),
        ("git push --tags origin", None),
        ("git checkout f", None),
        ("git checkout -- f", None),
        ("git checkout -b $NAME", None),
        ("git worktree list", None),
        ("git status", None),
        ("git -C", None),
    ],
)
def test_the_branch_a_git_command_names(command: str, branch: str | None) -> None:
    assert Transcript().run(1, command).branches == ([branch] if branch else [])


@pytest.mark.req("TER-SRC-035")
def test_a_checkout_of_a_branch_seen_before_goes_back_to_it() -> None:
    t = Transcript().run(1, "git checkout -b f").run(3, "git checkout main")
    t.run(5, "git checkout setup.py").run(7, "git checkout f")
    assert t.branches == ["f", "main", "f"]


@pytest.mark.req("TER-SRC-035")
def test_the_harness_stamp_counts_when_it_changes() -> None:
    t = Transcript("a")
    for second, stamp in enumerate(["main", "main", "f", "HEAD", "", None, 3, "f"]):
        t.feed(second, {"type": "user", "gitBranch": stamp})
    assert t.changes.marks == [
        BranchMark(at(0), "main", "a", False),
        BranchMark(at(2), "f", "a", False),
    ]


@pytest.mark.req("TER-SRC-035")
def test_a_create_without_a_head_uses_the_branch_worked_on() -> None:
    def head(*commands: str) -> str | None:
        t = Transcript()
        for i, command in enumerate(commands):
            t.run(i * 5, command)
        t.run(50, "gh pr create --fill", url(1))
        return t.read().named[0].head

    assert head("git push -u origin f") == "f"
    assert head("git checkout -b f", "git push") == "f"
    assert head() is None
    assert head("git checkout -b f", "git checkout main") is None


@pytest.mark.req("TER-SRC-035")
def test_a_link_soon_after_a_push_has_the_pushed_branch() -> None:
    def head(link: float) -> str | None:
        t = Transcript().run(5, "git push origin f").run(10, "git push origin g")
        return t.link(link, 1).read().named[0].head

    assert head(4) is None
    assert head(5) == head(9) == "f"
    assert head(10) == head(70) == "g"
    assert head(71) is None
    # It pushes g from f and stays on f.
    across = Transcript().run(1, "git checkout -b f").run(5, "git push origin g2:g")
    assert across.link(6, 1).read().named[0].head == "g"
    assert across.branches == ["f"]
    on_main = Transcript().run(5, "git push origin main").link(6, 1)
    assert on_main.read().named[0].head is None


@pytest.mark.req("TER-SRC-034", "TER-SRC-035")
def test_subagent_transcripts_add_to_the_sessions() -> None:
    parent = Transcript().link(9, 1).run(1, "git checkout -b f")
    child = Transcript("a").run(5, "gh pr create --head f", url(1))
    child.run(6, "git switch -c g")
    found = session_changes([parent.changes, child.changes])
    assert found.named == (NamedChange(ONE, at(6), True, "f"),)
    assert [(m.agent, m.branch) for m in found.branches] == [
        (None, "f"),
        ("a", "f"),
        ("a", "g"),
    ]


@pytest.mark.req("TER-SRC-034", "TER-SRC-035")
@pytest.mark.parametrize(
    "record",
    [
        {"message": 3},
        {"message": {"content": "text"}},
        {"message": {"content": [3, None]}},
        {"message": {"content": [{"type": "tool_use"}]}},
        {"message": {"content": [{"type": "tool_use", "name": "Bash", "input": 3}]}},
        {
            "message": {
                "content": [
                    {"type": "tool_use", "name": "Bash", "input": {"command": 3}}
                ]
            }
        },
        {
            "message": {
                "content": [
                    {
                        "type": "tool_use",
                        "id": [],
                        "name": "Bash",
                        "input": {"command": "gh pr create"},
                    }
                ]
            }
        },
        {"message": {"content": [{"type": "tool_result", "tool_use_id": []}]}},
        {"message": {"content": [{"type": "tool_result", "tool_use_id": "c9"}]}},
        {"type": ["pr-link"]},
    ],
)
def test_an_odd_record_says_nothing(record: dict[str, Any]) -> None:
    assert Transcript().feed(1, record).read() == SessionChanges()


def test_a_result_of_an_odd_shape_names_nothing() -> None:
    t = Transcript().call(1, "Bash", {"command": "gh pr create"}).result(2, {"x": 1})
    assert t.read().named == ()


# --- through the session source ----------------------------------------------------


@pytest.mark.req("TER-SRC-034", "TER-SRC-035")
def test_the_source_reads_changes_and_when_each_subagent_turn_ran(
    tmp_path: Path,
) -> None:
    def stamp(second: int) -> str:
        return at(second).isoformat().replace("+00:00", "Z")

    def turn(second: int, message: str, out: int) -> dict[str, Any]:
        return {
            "type": "assistant",
            "uuid": f"u{second}",
            "sessionId": "s",
            "timestamp": stamp(second),
            "message": {
                "id": message,
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 1, "output_tokens": out},
            },
        }

    path = tmp_path / "s.jsonl"
    link = {
        "type": "pr-link",
        "sessionId": "s",
        "prNumber": 1,
        "prUrl": url(1),
        "prRepository": "o/r",
        "timestamp": stamp(3),
    }
    path.write_text(
        "\n".join(json.dumps(r) for r in (turn(1, "m1", 1), link)), encoding="utf-8"
    )
    agents = tmp_path / "s" / "subagents"
    agents.mkdir(parents=True)
    (agents / "agent-a.jsonl").write_text(
        "\n".join(
            json.dumps(r) for r in (turn(4, "x", 1), turn(5, "x", 9), turn(6, "y", 2))
        ),
        encoding="utf-8",
    )
    trace = ClaudeCodeJsonlSource().read(path)
    assert trace.changes == SessionChanges((NamedChange(ONE, at(3)),))
    assert trace.subagents is not None
    assert [t.output_tokens for t in trace.subagents.turns] == [9, 2]
    # A turn ran when its first record was written.
    assert trace.subagents.stamps == (TurnStamp(at(4), "a"), TurnStamp(at(6), "a"))
