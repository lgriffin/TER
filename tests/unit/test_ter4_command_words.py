"""The words of the commands a shell line runs, which the detectors and the
pull request reader both read (TER-SRC-035)."""

from __future__ import annotations

import pytest

from ter.domain.lean.facts import command_words

pytestmark = pytest.mark.req("TER-SRC-035")


@pytest.mark.parametrize(
    ("line", "commands"),
    [
        ("", []),
        ("git push -u origin f", ["git push -u origin f"]),
        ("a b && c d; e || f | g & h", ["a b", "c d", "e", "f", "g", "h"]),
        ("a b\nc d", ["a b", "c d"]),
        ("X=$(a b) c", ["a b", "c"]),
        ("a 'b c'", ["a b c"]),
        # Redirections and their targets go, and the words after them stay.
        ("a > out b", ["a b"]),
        ("a < in b", ["a b"]),
        ("a >> out; b c", ["a", "b c"]),
        ("a > out b > other c && d", ["a b c", "d"]),
        # Assignments, braces and wrappers are peeled off.
        ("X=1 Y=2 a b", ["a b"]),
        ("{ a b }", ["a b }"]),
        ("X=1", []),
        ("sudo", []),
        ("sudo a b", ["a b"]),
        ("/usr/bin/sudo a b", ["a b"]),
        ("sudo -n -E a b", ["a b"]),
        ("env X=1 Y=2 a b", ["a b"]),
        ("env -i X=1 a -b", ["a -b"]),
        ("timeout 5 a b", ["a b"]),
        ("/usr/bin/timeout -k --foreground 5 a b", ["a b"]),
        ("timeout", []),
        ("timeout -k", []),
        ("uv run a b", ["a b"]),
        ("uv run a", ["a"]),
        ("uv run", []),
        ("uv sync a", ["uv sync a"]),
        ("sudo timeout 5 uv run a b", ["a b"]),
        # A program is named without its folder or ``.exe``.
        (".venv/bin/a b/c", ["a b/c"]),
        ("'C:\\Program Files\\Git\\git.exe' push", ["git push"]),
        ("GIT.EXE push", ["GIT push"]),
        ("bin/ a", ["bin/ a"]),
    ],
)
def test_the_commands_of_a_line(line: str, commands: list[str]) -> None:
    assert [" ".join(words) for words in command_words(line)] == commands


def test_a_quoted_word_stays_one_word() -> None:
    assert command_words("a 'b c' d") == [["a", "b c", "d"]]
