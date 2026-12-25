"""Synthetic sessions that open and work on pull requests (ADR 0010)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from ter.adapters.driven.in_memory import InMemoryPriceBook
from ter.domain import PriceEntry, Rates
from ter.domain.changes import PullRequest

REPOSITORY = "acme/secret-widgets"
SONNET, UNKNOWN = "claude-sonnet-5", "claude-nobody-9"
START = datetime(2026, 12, 1, 10, tzinfo=UTC)
#: $1 a million input tokens, nothing else: a turn of M tokens costs $1.
M = 1_000_000
BOOK = InMemoryPriceBook(
    [PriceEntry(SONNET, date(2020, 1, 1), Rates(1.0, 0.0, 0.0, 0.0, 0.0))]
)


def stamp(minute: int) -> str:
    at = START + timedelta(minutes=minute)
    return at.isoformat().replace("+00:00", "Z")


def url(number: int) -> str:
    return f"https://github.com/{REPOSITORY}/pull/{number}"


class Session:
    """Writes a session, one model turn a line."""

    def __init__(self, folder: Path, name: str) -> None:
        self.path, self.name = folder / f"{name}.jsonl", name
        self.records: list[dict[str, Any]] = []
        self.agents: dict[str, list[dict[str, Any]]] = {}
        self.count = 0

    def _record(
        self, minute: int, kind: str, message: dict[str, Any]
    ) -> dict[str, Any]:
        self.count += 1
        return {
            "type": kind,
            "uuid": f"{self.name}-{self.count}",
            "sessionId": self.name,
            "timestamp": stamp(minute),
            "message": {"role": kind, **message},
        }

    def ask(self, minute: int, text: str) -> Session:
        self.records.append(self._record(minute, "user", {"content": text}))
        return self

    def turn(
        self,
        minute: int,
        dollars: float = 1,
        *,
        tool: tuple[str, dict[str, Any]] | None = None,
        output: str = "",
        model: str = SONNET,
        agent: str | None = None,
    ) -> Session:
        call = f"{self.name}-call-{self.count}"
        block: dict[str, Any] = {"type": "text", "text": "done"}
        if tool is not None:
            block = {"type": "tool_use", "id": call, "name": tool[0], "input": tool[1]}
        usage = {
            "input_tokens": int(dollars * M),
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }
        message = {
            "id": f"{self.name}-m{self.count}",
            "model": model,
            "content": [block],
            "usage": usage,
        }
        to = self.records if agent is None else self.agents.setdefault(agent, [])
        to.append(self._record(minute, "assistant", message))
        if tool is not None:
            result = {"type": "tool_result", "tool_use_id": call, "content": output}
            to.append(self._record(minute, "user", {"content": [result]}))
        return self

    def shell(self, minute: int, command: str, output: str = "", **kw: Any) -> Session:
        return self.turn(
            minute, tool=("Bash", {"command": command}), output=output, **kw
        )

    def edit(self, minute: int, path: str) -> Session:
        given = {"file_path": path, "old_string": "a", "new_string": "b"}
        return self.turn(minute, tool=("Edit", given))

    def write(self) -> Path:
        self.path.write_text("\n".join(map(json.dumps, self.records)), encoding="utf-8")
        for agent, records in self.agents.items():
            folder = self.path.parent / self.name / "subagents"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"agent-{agent}.jsonl").write_text(
                "\n".join(map(json.dumps, records)), encoding="utf-8"
            )
        return self.path


def write_sessions(folder: Path) -> list[Path]:
    """Two sessions on pull request 1, the first also opening 2; and one on
    neither.

    1: $1 (next) + $2 (branch) + $1 (subagent) + $1 from the second session.
    2: $2 (branch). Unposted: $1 after both, and the third session's $5.
    """
    folder.mkdir(exist_ok=True)
    first = (
        Session(folder, "s1")
        .ask(0, "=Add   the\nwidget")
        .turn(1)
        .shell(2, "git checkout -b widget")
        .edit(3, "/home/dev/widget.py")
        .turn(4, tool=("Write", {"file_path": "C:\\w\\child.py"}), agent="a")
        .shell(5, "gh pr create --head widget", url(1))
        .ask(6, "Now the gadget")
        .shell(10, "git checkout -b gadget")
        .shell(11, "gh pr create --head gadget", url(2))
        .shell(30, "git checkout main")
    )
    # The checkouts and creates cost $1 each as well.
    second = Session(folder, "s2").ask(40, "Fix review").shell(41, "git switch widget")
    third = Session(folder, "s3").ask(50, "Unrelated").turn(51, 5)
    third.turn(52, 1, model=UNKNOWN)
    # The second session only names the change through its link.
    second.records.append(
        {
            "type": "pr-link",
            "sessionId": "s2",
            "prNumber": 1,
            "prUrl": url(1),
            "prRepository": REPOSITORY,
            "timestamp": stamp(42),
        }
    )
    return [s.write() for s in (first, second, third)]


ONE, TWO = PullRequest(REPOSITORY, 1), PullRequest(REPOSITORY, 2)
