"""What a Claude Code transcript says about pull requests and branches.

Claude Code writes a ``pr-link`` record when a session names a pull request:
opened, pushed to, read or merged. The link has no branch and does not say
which. So three more facts are read from the tool calls:

* a call that opens a pull request (``gh pr create``, a ``gh api`` POST to
  ``pulls``, a ``create_pull_request`` tool) and the address its result
  prints, which also covers a pull request with no link;
* the head branch that call names, else the branch being worked on;
* the branches that ``git`` commands name, which follow a session into a
  second worktree where the record's own ``gitBranch`` does not.

On the owner's sessions (24 Dec 2026) the call or the last such command gave
nearly every known head branch, and ``gitBranch`` a third of them.

Command text is read as words, never run. Branch and repository names stay in
memory: no report prints them unless its caller asks.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from ....domain.changes import (
    DEFAULT_BRANCHES,
    BranchMark,
    FileEdit,
    NamedChange,
    PullRequest,
    SessionChanges,
    instant,
)
from ....domain.events import ToolKind
from ....domain.lean.facts import command_words
from ...claude_code_tools import tool_kind

__all__ = ["PR_LINK", "TranscriptChanges", "session_changes"]

#: The record type that names a pull request.
PR_LINK = "pr-link"

#: A link this soon after a finished create belongs to it.
AFTER_CREATE = timedelta(seconds=5)
#: A link this soon after a push call belongs to it; a push takes a while.
AFTER_PUSH = timedelta(seconds=60)

_REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_ADDRESS = re.compile(
    r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/pull/(\d{1,9})(?!\d)"
)
#: Words that cannot be a branch: options, variables, revisions and paths.
_NOT_A_BRANCH = re.compile(r"^[-+.]|[\s$~^:?*\[\\`(){}]|\.\.|@\{|/$|^HEAD$")
#: A line ended by a continuation mark (POSIX, then PowerShell).
#: Shell words a command can follow, as in ``do gh pr create``.
_LEADS = frozenset({"do", "then", "else", "elif", "if", "while", "until", "!", "time"})
_CONTINUED = re.compile(r"[\\`]\r?\n")


def _branch(word: str | None) -> str | None:
    """``word`` as a branch name, None when it cannot be one."""
    if not word:
        return None
    name = word.removeprefix("refs/heads/")
    return None if not name or _NOT_A_BRANCH.search(name) else name


def _option(words: Sequence[str], *names: str) -> str | None:
    """The value of the first of ``names`` given, as ``-b x`` or ``--b=x``."""
    for i, word in enumerate(words):
        for name in names:
            if word == name and i + 1 < len(words):
                return words[i + 1]
            if name.startswith("--") and word.startswith(f"{name}="):
                return word[len(name) + 1 :]
    return None


@dataclass(frozen=True)
class _Command:
    """What one simple command does to the branch being worked on."""

    branch: str | None = None
    #: Only a branch if seen before: ``git checkout x`` also restores a file.
    if_known: bool = False
    push: bool = False
    #: The branch a push updates, when it names one.
    pushed: str | None = None
    create: bool = False


def _worktree_branch(args: Sequence[str], plain: Sequence[str]) -> str | None:
    """The branch ``git worktree add`` checks out: the one ``-b`` makes, else
    the existing one named after the folder, else the folder's own name."""
    made = _option(args, "-b", "-B")
    if made is not None:
        return _branch(made)
    if not plain or "--detach" in args or "-d" in args:
        return None
    if len(plain) == 1:
        return _branch(re.split(r"[/\\]", plain[0].rstrip("/\\"))[-1])
    start = plain[1]
    # A commit or a remote's branch is checked out without a local one.
    detached = start.startswith("origin/") or re.fullmatch(r"[0-9a-f]{7,40}", start)
    return None if detached else _branch(start)


def _git(words: Sequence[str]) -> _Command | None:
    rest = list(words[1:])
    while rest and rest[0].startswith("-"):  # git -C DIR, -c KEY=VALUE
        rest = rest[2:] if rest[0] in ("-C", "-c") else rest[1:]
    if not rest:
        return None
    verb, args = rest[0], rest[1:]
    plain = [a for a in args if not a.startswith("-")]
    if verb in ("checkout", "switch"):
        made = _branch(_option(args, "-b", "-B", "-c", "-C", "--create"))
        if made is not None:
            return _Command(made)
        if len(plain) == 1 and "--" not in args:
            return _Command(_branch(plain[0]), if_known=verb == "checkout")
        return None
    if verb == "worktree" and plain[:1] == ["add"]:
        return _Command(_worktree_branch(args, plain[1:]))
    if verb == "push":
        if any(a in ("--delete", "-d", "--tags") for a in args):
            return None
        # ``git push origin [+]src[:dst]``; without a refspec it pushes the
        # branch already being worked on.
        source, colon, target = (plain[1] if len(plain) > 1 else "").partition(":")
        source = source.lstrip("+")
        if colon and not source:
            return None  # ``:f`` deletes f
        pushed = _branch(target if colon else source)
        # ``main:f`` updates f and leaves the session on main.
        here = not colon or source in ("HEAD", "@") or _branch(source) == pushed
        return _Command(pushed if here else None, push=True, pushed=pushed)
    return None


def _gh(words: Sequence[str]) -> _Command | None:
    if list(words[1:3]) == ["pr", "create"]:
        if "--dry-run" in words:
            return None
        head = _option(words, "--head", "-H")
        return _Command(_branch(head and head.rsplit(":", 1)[-1]), create=True)
    if len(words) > 2 and words[1] == "api":
        fields = [
            words[i + 1]
            for i, word in enumerate(words[:-1])
            if word in ("-f", "-F", "--field", "--raw-field", "--input")
        ]
        target = any(w.split("?")[0].endswith("/pulls") for w in words[2:])
        if target and fields and _option(words, "-X", "--method") in (None, "POST"):
            named = next((f[5:] for f in fields if f.startswith("head=")), None)
            return _Command(_branch(named and named.rsplit(":", 1)[-1]), create=True)
    return None


def _commands(text: str) -> Iterator[_Command]:
    """What each simple command of a shell call says, in order."""
    if "git" not in text and "gh" not in text:
        return
    for words in command_words(_CONTINUED.sub(" ", text)):
        while len(words) > 1 and words[0] in _LEADS:
            words = words[1:]
        found = (
            _git(words)
            if words[0] == "git"
            else _gh(words)
            if words[0] == "gh"
            else None
        )
        if found is not None:
            yield found


def _addresses(text: str) -> tuple[list[PullRequest], list[PullRequest]]:
    """Pull requests a result names: alone on a line, and anywhere."""

    def unique(texts: Iterable[str]) -> list[PullRequest]:
        return list(
            dict.fromkeys(
                PullRequest(m.group(1).lower(), int(m.group(2)))
                for t in texts
                for m in _ADDRESS.finditer(t)
            )
        )

    alone = [s for s in map(str.strip, text.splitlines()) if _ADDRESS.fullmatch(s)]
    return unique(alone), unique([text])


@dataclass
class _Create:
    """A call that opens pull requests, until its result says which."""

    at: datetime
    heads: list[str | None]


@dataclass(frozen=True)
class _Opened:
    change: PullRequest
    at: datetime
    head: str | None


@dataclass
class TranscriptChanges:
    """Collects the facts of one transcript, fed its records in order."""

    agent: str | None = None
    marks: list[BranchMark] = field(default_factory=list)
    links: list[tuple[datetime, PullRequest]] = field(default_factory=list)
    edits: list[FileEdit] = field(default_factory=list)
    opened: list[_Opened] = field(default_factory=list)
    pushes: list[tuple[datetime, str]] = field(default_factory=list)
    #: Finished creates whose result names no pull request.
    unnamed: list[tuple[_Create, datetime]] = field(default_factory=list)
    _creates: dict[str, _Create] = field(default_factory=dict)
    _known: set[str] = field(default_factory=lambda: set(DEFAULT_BRANCHES))
    _stamp: str | None = None

    def read(self, record: Mapping[str, Any], at: datetime | None) -> None:
        """Take in one record; ``at`` is its time, without which it is passed
        over: a fact with no time cannot be placed among the turns."""
        if at is None:
            return
        if record.get("type") == PR_LINK:
            self._link(record, at)
            return
        stamp = record.get("gitBranch")
        if isinstance(stamp, str) and stamp != self._stamp and _branch(stamp):
            self._stamp = stamp
            self._mark(at, stamp, named=False)
        message = record.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        for block in content if isinstance(content, list) else ():
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                self._call(block, at)
            elif block.get("type") == "tool_result":
                self._result(block, at)

    def _mark(self, at: datetime, branch: str, *, named: bool = True) -> None:
        self._known.add(branch)
        self.marks.append(BranchMark(at, branch, self.agent, named))

    def _working(self) -> str | None:
        branch = self.marks[-1].branch if self.marks else None
        return None if branch in DEFAULT_BRANCHES else branch

    def _link(self, record: Mapping[str, Any], at: datetime) -> None:
        repository, number = record.get("prRepository"), record.get("prNumber")
        if (
            isinstance(repository, str)
            and _REPOSITORY.fullmatch(repository)
            and isinstance(number, int)
            and not isinstance(number, bool)
            and number > 0
        ):
            self.links.append((at, PullRequest(repository.lower(), number)))

    def _call(self, block: Mapping[str, Any], at: datetime) -> None:
        name, call_id, given = block.get("name"), block.get("id"), block.get("input")
        if not isinstance(name, str) or not isinstance(given, dict):
            return
        heads: list[str | None] = []
        if name.endswith("create_pull_request"):
            head = given.get("head")
            heads.append(_branch(head) if isinstance(head, str) else None)
        elif tool_kind(name) in (ToolKind.FS_EDIT, ToolKind.FS_WRITE):
            path = given.get("file_path") or given.get("notebook_path")
            if isinstance(path, str) and path:
                file = path.replace("\\", "/").rsplit("/", 1)[-1]
                self.edits.append(FileEdit(at, file, self.agent))
        elif tool_kind(name) is ToolKind.EXEC_SHELL:
            text = given.get("command")
            for command in _commands(text) if isinstance(text, str) else ():
                branch = command.branch
                if command.if_known and branch not in self._known:
                    continue
                if branch is not None:
                    self._mark(at, branch)
                pushed = command.pushed or self._working()
                if command.push and pushed and pushed not in DEFAULT_BRANCHES:
                    self.pushes.append((at, pushed))
                if command.create:
                    heads.append(branch or self._working())
        if heads and isinstance(call_id, str):
            self._creates[call_id] = _Create(at, heads)

    def _result(self, block: Mapping[str, Any], at: datetime) -> None:
        call_id = block.get("tool_use_id")
        create = self._creates.pop(call_id, None) if isinstance(call_id, str) else None
        if create is None:
            return
        alone, anywhere = _addresses(_result_text(block.get("content")))
        # ``gh pr create`` prints the address on a line of its own; an address
        # inside other text may be one the new pull request mentions.
        found = alone or (anywhere if len(anywhere) <= len(create.heads) else [])
        if not found:
            self.unnamed.append((create, at))
            return
        paired = len(found) == len(create.heads)
        for i, change in enumerate(found):
            head = create.heads[i] if paired else None
            self.opened.append(_Opened(change, at, head))


def _result_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        item["text"]
        for item in content
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    )


def session_changes(transcripts: Iterable[TranscriptChanges]) -> SessionChanges:
    """The facts of a session's own transcript and its subagents' as one."""
    parts = list(transcripts)
    first_link: dict[PullRequest, datetime] = {}
    for part in parts:
        for at, change in part.links:
            if change not in first_link or instant(at) < instant(first_link[change]):
                first_link[change] = at
    named: dict[PullRequest, NamedChange] = {}
    for item in sorted(
        (o for part in parts for o in part.opened), key=lambda o: instant(o.at)
    ):
        held = named.get(item.change)
        if held is None:
            named[item.change] = NamedChange(item.change, item.at, True, item.head)
    # A create whose output was dropped is known by the link it left.
    unnamed = sorted(
        (u for part in parts for u in part.unnamed), key=lambda u: instant(u[1])
    )
    links = sorted(first_link.items(), key=lambda kv: (instant(kv[1]), kv[0]))
    for create, done in unnamed:
        heads = list(create.heads)
        for change, at in links:
            if not heads:
                break
            if change in named or not (
                instant(create.at) <= instant(at)
                and instant(at) - instant(done) <= AFTER_CREATE
            ):
                continue
            named[change] = NamedChange(change, at, True, heads.pop(0))
    pushes = [p for part in parts for p in part.pushes]
    for change, at in links:
        if change not in named:
            named[change] = NamedChange(change, at, False, _pushed(pushes, at))
    return SessionChanges(
        tuple(sorted(named.values(), key=lambda n: (instant(n.at), n.change))),
        tuple(m for part in parts for m in part.marks),
        tuple(e for part in parts for e in part.edits),
    )


def _pushed(pushes: Sequence[tuple[datetime, str]], at: datetime) -> str | None:
    """The branch pushed just before a link: a push to the branch of an open
    pull request records one."""
    near = [
        (instant(when), branch)
        for when, branch in pushes
        if timedelta(0) <= instant(at) - instant(when) <= AFTER_PUSH
    ]
    return max(near)[1] if near else None
