"""Posting sessions to pull requests (ADR 0010): the use case and
``python -m ter change post`` (TER-PST-002, TER-PST-003, TER-PST-005,
TER-PST-006)."""

from __future__ import annotations

import csv
import io
import json
import os
import stat
from datetime import timedelta
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from ter import bootstrap
from ter.adapters.driven.in_memory import (
    InMemoryChangeStates,
    InMemorySessionSource,
)
from ter.adapters.driven.json_schemas import schema
from ter.adapters.driving.cli import main as cli_main
from ter.application import post_changes
from ter.application.post_changes import (
    Posting,
    PostingError,
    Spend,
    post_sessions,
    sample_postings,
)
from ter.domain.changes import ChangeOutcome, ChangeState, PullRequest, Route, Unposted

from tests.change_sessions import (
    BOOK,
    ONE,
    REPOSITORY,
    START,
    Session,
    TWO,
    stamp,
    url,
    write_sessions,
)


def _post(paths: list[Path], states: dict[PullRequest, ChangeState] = {}) -> Posting:
    return post_sessions(
        paths, bootstrap.session_source_for, BOOK, InMemoryChangeStates(states)
    )


@pytest.fixture
def posting(tmp_path: Path) -> Posting:
    return _post(write_sessions(tmp_path / "in"))


def _usd(posting: Posting, change: PullRequest) -> dict[Route, tuple[int, float]]:
    (found,) = [c for c in posting.changes if c.change == change]
    return {r: (s.turns, s.usd) for r, s in found.by_route}


@pytest.mark.req("TER-PST-003")
def test_each_change_reports_what_reached_it_by_route(posting: Posting) -> None:
    # Next: the first turn. Branch: checkout, edit, subagent, create, the ask
    # until the gadget branch, and the second session's own turn.
    assert _usd(posting, ONE) == {Route.BRANCH: (5, 5.0), Route.NEXT: (1, 1.0)}
    assert _usd(posting, TWO) == {Route.BRANCH: (2, 2.0), Route.NEXT: (0, 0.0)}
    one, two = posting.changes
    assert (one.sessions, one.subagent_turns, one.opened) == (2, 1, True)
    assert (two.sessions, two.subagent_turns, two.head) == (1, 0, "gadget")
    assert one.head == "widget"


@pytest.mark.req("TER-PST-002")
def test_posted_and_unposted_add_up_to_the_total(posting: Posting) -> None:
    assert dict(posting.unposted) == {
        Unposted.NO_CHANGE: Spend(2, 1, 5.0),
        Unposted.NO_MATCH: Spend(1, 0, 1.0),
        Unposted.NO_TIME: Spend(),
    }
    assert posting.posted == Spend(8, 0, 8.0)
    assert posting.posted + posting.left == posting.total == Spend(11, 1, 14.0)


@pytest.mark.req("TER-PST-002")
def test_a_posting_that_does_not_add_up_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = write_sessions(tmp_path / "in")
    real = post_changes._by_target
    for lost in (lambda s: Spend(s.turns - 1, 0, s.usd), lambda s: Spend(s.turns, 0)):
        monkeypatch.setattr(
            post_changes,
            "_by_target",
            lambda *a, lost=lost: {k: lost(v) for k, v in real(*a).items()},
        )
        with pytest.raises(PostingError, match="posted and unposted come to"):
            _post(paths)


@pytest.mark.req("TER-PST-001", "TER-PST-004")
def test_a_merge_ends_what_a_change_receives(tmp_path: Path) -> None:
    merged = ChangeState(
        ChangeOutcome.MERGED, closed_at=START + timedelta(minutes=20), read_on=START
    )
    posting = _post(write_sessions(tmp_path / "in"), {ONE: merged})
    # The second session worked on the branch after the merge.
    assert _usd(posting, ONE)[Route.BRANCH] == (4, 4.0)
    assert dict(posting.unposted)[Unposted.NO_MATCH] == Spend(2, 0, 2.0)
    assert posting.total.usd == 14.0


@pytest.mark.req("TER-PST-002")
def test_turns_a_source_gives_no_time_for_are_unposted(tmp_path: Path) -> None:
    from dataclasses import replace

    (path, *_) = write_sessions(tmp_path / "in")
    trace = bootstrap.session_source_for(path).read(path)
    assert trace.subagents is not None
    bare = replace(trace, subagents=replace(trace.subagents, stamps=()))
    source = InMemorySessionSource({"x": bare})
    posting = post_sessions(
        [Path("x")], lambda _: source, BOOK, InMemoryChangeStates({})
    )
    assert dict(posting.unposted)[Unposted.NO_TIME] == Spend(1, 0, 1.0)
    # And a source that reads no pull requests posts nothing.
    source = InMemorySessionSource({"x": replace(trace, changes=None)})
    posting = post_sessions(
        [Path("x")], lambda _: source, BOOK, InMemoryChangeStates({})
    )
    assert posting.posted == Spend() and posting.total.turns == 8


@pytest.mark.req("TER-PST-002")
def test_a_session_is_never_posted_twice(tmp_path: Path) -> None:
    path = write_sessions(tmp_path / "in")[0]
    copy = tmp_path / "copy.jsonl"
    copy.write_bytes(path.read_bytes())
    with pytest.raises(PostingError, match="are the same session"):
        _post([path, copy])
    with pytest.raises(PostingError, match="no session"):
        _post([])
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(PostingError, match="cannot read session"):
        _post([bad])


@pytest.mark.req("TER-PST-002")
def test_only_a_session_a_model_answered_makes_the_cost_an_estimate(
    tmp_path: Path,
) -> None:
    unanswered = Session(tmp_path, "unanswered").ask(0, "Hello")
    posting = _post([unanswered.write()])
    assert posting.total == Spend() and posting.estimate_reasons == ()
    # Answered, with no usage recorded: what it cost is not known.
    silent = Session(tmp_path, "silent").ask(0, "Hello").turn(1)
    del silent.records[-1]["message"]["usage"]
    posting = _post([silent.write()])
    assert posting.total == Spend()
    assert "no-usage" in posting.estimate_reasons


@pytest.mark.req("TER-PST-005")
def test_the_document_conforms_and_names_nothing(posting: Posting) -> None:
    doc = posting.as_dict()
    jsonschema.validate(doc, schema("ter.posting/0.1"))
    text = json.dumps(doc)
    for private in ("acme", "widget", "gadget", "s1", "github.com", "/pull/"):
        assert private not in text
    assert doc["rule"] == "branch-then-next/1"
    assert doc["total"] == {"model_turns": 11, "unpriced_turns": 1, "usd": 14.0}
    one, two = doc["changes"]  # type: ignore[misc]
    assert one["repository"] == two["repository"] and one["id"] != two["id"]
    assert doc["estimate_reasons"] == ["unpriced-turns"]


@pytest.mark.req("TER-PST-006")
def test_a_sample_shows_what_the_posted_turns_were_doing(posting: Posting) -> None:
    samples = {s.posting.change: s for s in sample_postings(posting, 30, 1)}
    assert set(samples) == {ONE, TWO}
    one = samples[ONE]
    assert one.prompts == ("=Add the widget", "Fix review")
    assert one.files == ("child.py", "widget.py")
    assert one.sessions == ("s1", "s2")
    assert one.first == START + timedelta(minutes=1)
    assert one.last == START + timedelta(minutes=41)
    assert samples[TWO].prompts == ("Now the gadget",)


@pytest.mark.req("TER-PST-006")
def test_the_seed_draws_the_sample(posting: Posting) -> None:
    def drawn(seed: int) -> PullRequest:
        (sample,) = sample_postings(posting, 1, seed)
        return sample.posting.change

    assert drawn(1) == drawn(1)
    assert {drawn(seed) for seed in range(20)} == {ONE, TWO}


# --- the command -----------------------------------------------------------------


def _run(*argv: object, services: Any = None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = cli_main(
        ["change", "post", *map(str, argv)],
        services or bootstrap.cli_services(),
        stdout=out,
        stderr=err,
    )
    return code, out.getvalue(), err.getvalue()


@pytest.mark.req("TER-PST-002", "TER-PST-003")
def test_the_command_prints_the_totals_and_names_no_pull_request(
    tmp_path: Path,
) -> None:
    write_sessions(tmp_path / "in")
    code, out, err = _run(tmp_path / "in", "--json", tmp_path / "new" / "p.json")
    assert code == 0, err
    assert "Posting rule branch-then-next/1, states from none" in out
    assert "3 session(s) name 2 pull request(s); 2 received turns" in out
    assert "Outcomes: 2 unknown" in out
    assert "1 turn(s) have no price" in out
    assert "acme" not in out and "widget" not in out
    doc = json.loads((tmp_path / "new" / "p.json").read_text(encoding="utf-8"))
    jsonschema.validate(doc, schema("ter.posting/0.1"))
    assert doc["posted"]["model_turns"] == 8


@pytest.mark.req("TER-PST-004")
def test_the_command_reads_states_from_a_list_before_a_clone(tmp_path: Path) -> None:
    from tests.contract.repository_fixture import git

    write_sessions(tmp_path / "in")
    pulls = tmp_path / "pulls.json"
    row = {"url": url(2), "state": "CLOSED", "closedAt": stamp(12)}
    pulls.write_text(json.dumps([row]), encoding="utf-8")
    clone = tmp_path / "clone"
    clone.mkdir()
    git(clone, "init", "-q")
    git(clone, "remote", "add", "origin", f"https://github.com/{REPOSITORY}")
    for number in (1, 2):
        subject = f"Merge pull request #{number} from acme/x"
        git(clone, "commit", "-q", "--allow-empty", "-m", subject)
    code, out, err = _run(tmp_path / "in", "--pulls", pulls, "--clone", clone)
    assert code == 0, err
    assert "states from github-list+git" in out
    assert "Outcomes: 1 merged, 1 closed-unmerged" in out


@pytest.mark.req("TER-PST-006")
def test_the_judging_sheet_is_private_and_runs_no_formula(tmp_path: Path) -> None:
    write_sessions(tmp_path / "in")
    sheet = tmp_path / "judge.csv"
    code, _, err = _run(tmp_path / "in", "--judge", sheet)
    assert code == 0 and "2 change(s) to judge" in err
    if os.name == "posix":
        assert stat.S_IMODE(sheet.stat().st_mode) == 0o600
    with open(sheet, encoding="utf-8-sig", newline="") as handle:
        rows = {r["pull request"]: r for r in csv.DictReader(handle)}
    one = rows[url(1)]
    assert one["verdict (right / wrong / unsure)"] == one["note"] == ""
    assert one["turns"] == "6" and one["subagent turns"] == "1"
    assert one["first turn"] == "2026-12-01 10:01"
    assert one["prompts answered"] == "'=Add the widget\nFix review"
    assert one["head branch"] == "widget"
    # A second run never writes over verdicts.
    filled = sheet.read_bytes()
    code, out, err = _run(tmp_path / "in", "--judge", sheet)
    assert (code, out) == (2, "") and "exists; name a new file" in err
    assert sheet.read_bytes() == filled
    if os.name == "posix":  # nor through a planted link
        (tmp_path / "link.csv").symlink_to(tmp_path / "elsewhere.csv")
        code, out, _ = _run(tmp_path / "in", "--judge", tmp_path / "link.csv")
        assert (code, out) == (2, "") and not (tmp_path / "elsewhere.csv").exists()


@pytest.mark.req("TER-PST-006")
def test_a_change_only_subagents_worked_on_still_shows_its_work(
    tmp_path: Path,
) -> None:
    write = ("Write", {"file_path": "/w/new.py"})
    session = Session(tmp_path, "s").ask(0, "Go")
    session.shell(5, "gh pr create --head f", url(1))
    session.shell(20, "git switch -c f", agent="a").turn(21, tool=write, agent="a")
    session.shell(22, "git switch -c g").edit(23, "/w/other.py")
    posting = _post(
        [session.write()],
        {ONE: ChangeState(ChangeOutcome.OPEN, opened_at=START, head="f")},
    )
    (sample,) = sample_postings(posting, 1, 1)
    assert sample.prompts == ("Go",)
    assert sample.files == ("new.py",)


@pytest.mark.parametrize(
    ("argv", "why"),
    [
        (["absent"], "No such file or folder: absent"),
        (["{in}", "--clone", "absent"], "No such file or folder: absent"),
        (["{in}", "--clone", "{in}"], "Cannot post: cannot read the clone"),
        (["{in}", "--pulls", "{in}/s1.jsonl"], "Cannot post: cannot read"),
        (["{in}", "--sample", "0"], "--sample must be 1 or more"),
        (["{empty}"], "No session transcripts"),
        (["{in}", "--json", "{in}"], "Cannot write"),
    ],
)
def test_the_command_refuses_bad_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str], why: str
) -> None:
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    write_sessions(tmp_path / "in")
    (tmp_path / "empty").mkdir()
    folders = {"in": tmp_path / "in", "empty": tmp_path / "empty"}
    code, out, err = _run(*(a.format(**folders) for a in argv))
    assert (code, out) == (2, "") and why in err


def test_without_the_service_the_command_says_so(tmp_path: Path) -> None:
    from dataclasses import replace

    services = replace(bootstrap.cli_services(), changes=None)
    code, _, err = _run(tmp_path, services=services)
    assert code == 2 and "not available" in err
