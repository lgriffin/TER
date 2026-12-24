"""``python -m ter change``: what sessions cost each pull request (ADR 0010).

Command::

    python -m ter change post SESSIONS... [--clone DIR]... [--pulls FILE]...
                              [--json FILE] [--judge CSV] [--sample N] [--seed N]

``post`` reads sessions, posts each model turn to the pull request it was
spent on by the named rule, and prints what was posted by each route and what
reached no pull request. The two add up to what the sessions cost
(TER-PST-002).

When a pull request closed decides where later turns on its branch go. It is
read from local clones (``--clone``, merged ones only) or from a saved
``gh pr list --json`` (``--pulls``, every state). Without either, the rule
works from the transcripts alone and every outcome is unknown.

``--json`` writes the content-free ``ter.posting/0.1``. ``--judge`` writes a
sample of changes with an empty verdict for a person to fill in. That file
names pull requests, prompts and files, so it stays on their machine.

Exit 0 when the posting was made, 2 when an input cannot be read.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING

from ...domain.capabilities import CapabilityError
from ...domain.changes import POSTING_RULE, ChangeOutcome, Route
from ...domain.pricing import PriceBookError
from .control_cli import session_files

if TYPE_CHECKING:
    from ...application.post_changes import Posting, PostingSample, Spend

__all__ = ["ChangeServices", "add_change_parser", "format_posting", "run_change"]

#: Changes a person judges before the rule is built on (ADR 0010).
SAMPLE = 30


@dataclass(frozen=True)
class ChangeServices:
    """What ``python -m ter change`` needs, wired by the composition root."""

    #: ``post(sessions, clones, pulls)``; raises ``ValueError`` for a session
    #: or a state source that cannot be read.
    post: Callable[[Sequence[Path], Sequence[Path], Sequence[Path]], Posting]
    #: The files of a folder that is one exported session, as for ``control``.
    run_files: Callable[[Path], Sequence[Path]]


def add_change_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    change = commands.add_parser(
        "change", help="what sessions cost each pull request (ADR 0010)"
    )
    sub = change.add_subparsers(dest="change_command", required=True)
    post = sub.add_parser(
        "post", help="post each model turn to the pull request it was spent on"
    )
    post.add_argument(
        "sources",
        type=Path,
        nargs="+",
        metavar="SESSIONS",
        help="session .jsonl files, folders of them, or an imported corpus",
    )
    post.add_argument(
        "--clone",
        type=Path,
        action="append",
        default=[],
        metavar="DIR",
        help="a local clone to read merged pull requests from (repeatable)",
    )
    post.add_argument(
        "--pulls",
        type=Path,
        action="append",
        default=[],
        metavar="FILE",
        help="saved `gh pr list --state all --json number,state,createdAt,"
        "closedAt,mergedAt,headRefName,url` output (repeatable)",
    )
    post.add_argument(
        "--json", type=Path, metavar="FILE", help="write ter.posting/0.1 to FILE"
    )
    post.add_argument(
        "--judge",
        type=Path,
        metavar="CSV",
        help="write a sample of changes to judge to CSV (stays on your machine)",
    )
    post.add_argument(
        "--sample",
        type=int,
        default=SAMPLE,
        metavar="N",
        help=f"changes in the sample (default {SAMPLE})",
    )
    post.add_argument(
        "--seed", type=int, default=1, help="draws the sample (default 1)"
    )


def run_change(
    args: argparse.Namespace,
    services: ChangeServices | None,
    out: IO[str],
    err: IO[str],
) -> int:
    from ...application.post_changes import sample_postings

    if services is None:
        err.write("posting is not available in this installation\n")
        return 2
    for given in (*args.sources, *args.clone, *args.pulls):
        if not given.exists():
            err.write(f"No such file or folder: {given}\n")
            return 2
    if args.judge is not None and args.judge.exists():
        # It may hold verdicts.
        err.write(f"{args.judge} exists; name a new file\n")
        return 2
    if args.sample < 1:
        err.write("--sample must be 1 or more\n")
        return 2
    paths = list(session_files(args.sources, services.run_files))
    if not paths:
        err.write("No session transcripts (.jsonl) found\n")
        return 2
    try:
        posting = services.post(paths, args.clone, args.pulls)
    except PriceBookError as exc:
        err.write(f"Cannot read prices: {exc}\n")
        return 2
    except (OSError, ValueError, CapabilityError) as exc:
        err.write(f"Cannot post: {exc}\n")
        return 2
    try:
        if args.json is not None:
            text = json.dumps(posting.as_dict(), indent=2, ensure_ascii=False) + "\n"
            _folder(args.json)
            args.json.write_text(text, encoding="utf-8")
        if args.judge is not None:
            samples = sample_postings(posting, args.sample, args.seed)
            _write_judge_csv(args.judge, samples)
    except OSError as exc:
        err.write(f"Cannot write: {exc}\n")
        return 2
    out.write(format_posting(posting))
    if args.json is not None:
        err.write(f"Wrote {args.json}\n")
    if args.judge is not None:
        err.write(f"Wrote {len(samples)} change(s) to judge to {args.judge}\n")
    return 0


def _line(label: str, spend: Spend, total: Spend) -> str:
    share = f"{spend.usd / total.usd:6.1%}" if total.usd else "     -"
    return f"  {label:<34} {spend.turns:>7} {spend.usd:>12.2f} {share}\n"


def format_posting(posting: Posting) -> str:
    """The totals, with no pull request named."""
    total = posting.total
    got = [c for c in posting.changes if c.spend.turns]
    outcomes = {
        o: sum(1 for c in posting.changes if c.state.outcome is o)
        for o in ChangeOutcome
    }
    text = (
        f"Posting rule {POSTING_RULE}, states from {posting.states}, "
        f"prices from {posting.price_book}\n"
        f"{len(posting.sessions)} session(s) name {len(posting.changes)} pull "
        f"request(s); {len(got)} received turns\n"
        f"Outcomes: {', '.join(f'{n} {o.value}' for o, n in outcomes.items() if n) or 'none'}\n\n"
        f"  {'':<34} {'turns':>7} {'USD':>12}  share\n"
    )
    for route in Route:
        text += _line(f"posted by {route.value}", posting.route(route), total)
    for reason, spend in posting.unposted:
        text += _line(f"unposted: {reason.value}", spend, total)
    text += _line("total", total, total)
    if total.unpriced_turns:
        text += f"\n{total.unpriced_turns} turn(s) have no price and add no cost\n"
    if posting.estimate_reasons:
        text += f"Cost is estimated: {', '.join(posting.estimate_reasons)}\n"
    return text


_JUDGE_COLUMNS = (
    "verdict (right / wrong / unsure)",
    "note",
    "pull request",
    "outcome",
    "head branch",
    "opened by a session here",
    "turns",
    "subagent turns",
    "usd",
    "usd by branch",
    "usd by next",
    "first turn",
    "last turn",
    "sessions",
    "prompts answered",
    "files edited",
)


def _cell(text: str) -> str:
    """A cell a spreadsheet shows as text, never runs as a formula."""
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def _folder(path: Path) -> None:
    if path.parent != Path():
        path.parent.mkdir(parents=True, exist_ok=True)


def _write_judge_csv(path: Path, samples: Sequence[PostingSample]) -> None:
    """Created private to its owner (0600 on POSIX): it quotes prompts."""
    _folder(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags, 0o600)
    if os.name == "posix":
        os.fchmod(fd, 0o600)
    with open(fd, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_JUDGE_COLUMNS)
        for s in samples:
            c = s.posting
            routes = dict(c.by_route)
            writer.writerow(
                (
                    "",
                    "",
                    f"https://github.com/{c.change.repository}/pull/{c.change.number}",
                    c.state.outcome.value,
                    _cell(c.head or ""),
                    "yes" if c.opened else "no",
                    c.spend.turns,
                    c.subagent_turns,
                    f"{c.spend.usd:.2f}",
                    f"{routes[Route.BRANCH].usd:.2f}",
                    f"{routes[Route.NEXT].usd:.2f}",
                    "" if s.first is None else f"{s.first:%Y-%m-%d %H:%M}",
                    "" if s.last is None else f"{s.last:%Y-%m-%d %H:%M}",
                    _cell(" ".join(s.sessions)),
                    _cell("\n".join(s.prompts)),
                    _cell("\n".join(s.files)),
                )
            )
