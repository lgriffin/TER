"""Counting a session's whole spend (ADR 0009, stage C0).

Cache writes by lifetime (TER-SRC-032, TER-ANL-048 to TER-ANL-050), models the
price book does not name (TER-ANL-051), subagent turns (TER-SRC-033,
TER-REC-007), the harness's own total (TER-REC-008, TER-REC-010) and cost per
verified outcome (TER-REC-009).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from ter.adapters.driven.calibration import default_calibration
from ter.adapters.driven.claude_code import ClaudeCodeJsonlSource
from ter.adapters.driven.in_memory import InMemoryPriceBook
from ter.adapters.driven.json_schemas import schema
from ter.adapters.driven.pricing import JsonPriceBook, default_price_book
from ter.adapters.driven.tokenizers import RegexTokenizer
from ter.application import ExplainSession
from ter.application.explain import ExplainedSession
from ter.application.export_record import check_record, record_of
from ter.domain import PriceEntry, Rates, TokenUsage
from ter.domain.costing import EstimateReason, price_turns, write_rate
from ter.domain.events import HarnessTotal, SubagentTurns
from ter.domain.outcome import CheckEvidence, CheckStatus, OutcomeEvidence
from ter.domain.pricing import TokenCounts, usage_cost
from ter.domain.ter_record import _harness, events_digest

DAY = date(2026, 12, 1)
M = 1_000_000
#: $1 input, $10 output, $0.10 read, $1.25 and $2 writes, per million.
RATES = Rates(1.0, 10.0, 0.1, 1.25, 2.0)
NO_1H = Rates(1.0, 10.0, 0.1, 1.25)
BOOK = InMemoryPriceBook(
    [
        PriceEntry("m", date(2020, 1, 1), RATES),
        PriceEntry("old", date(2020, 1, 1), NO_1H),
    ]
)


def _usage(
    tokens_in: int = 0,
    out: int = 0,
    read: int = 0,
    split: tuple[int, int] | None = None,
    written: int | None = None,
) -> dict[str, Any]:
    """A usage block; ``split`` is its (five-minute, one-hour) cache writes."""
    total = written if written is not None else sum(split or (0, 0))
    block: dict[str, Any] = {
        "input_tokens": tokens_in,
        "output_tokens": out,
        "cache_creation_input_tokens": total,
        "cache_read_input_tokens": read,
    }
    if split is not None:
        block["cache_creation"] = {
            "ephemeral_5m_input_tokens": split[0],
            "ephemeral_1h_input_tokens": split[1],
        }
    return block


def _user(text: str = "Hi") -> dict[str, Any]:
    return {
        "type": "user",
        "uuid": "u1",
        "sessionId": "s",
        "timestamp": "2026-12-01T10:00:00.000Z",
        "message": {"role": "user", "content": [{"type": "text", "text": text}]},
    }


def _turn(
    name: str, usage: object, model: str | None = "m", **record: Any
) -> dict[str, Any]:
    return {
        "type": "assistant",
        "uuid": f"uuid-{name}",
        "sessionId": "s",
        "requestId": f"req-{name}",
        "timestamp": "2026-12-01T10:00:01.000Z",
        "message": {
            "id": f"msg-{name}",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": f"Done {name}."}],
            "stop_reason": "end_turn",
            "usage": usage,
        },
        **record,
    }


def _total(usd: object, **fields: Any) -> dict[str, Any]:
    return {"type": "cost-state", "sessionId": "s", "totalCostUSD": usd, **fields}


def _write(path: Path, records: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [r if isinstance(r, str) else json.dumps(r) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _session(tmp_path: Path, *records: Any, **agents: list[Any]) -> Path:
    path = tmp_path / "s.jsonl"
    _write(path, [_user(), *records])
    for name, lines in agents.items():
        _write(tmp_path / "s" / "subagents" / f"agent-{name}.jsonl", lines)
    return path


class _Outcome:
    """An outcome source that always gives one check with ``status``."""

    name = "one-check"

    def __init__(self, status: CheckStatus) -> None:
        self._status = status

    def outcome(self, ref: str | Path) -> OutcomeEvidence:
        return OutcomeEvidence("run", "junit", (CheckEvidence("t", self._status, "j"),))


def _explain(
    path: Path, status: CheckStatus | None = None, prices: Any = BOOK
) -> ExplainedSession:
    outcomes = None if status is None else _Outcome(status)
    use_case = ExplainSession(
        ClaudeCodeJsonlSource(), RegexTokenizer(), outcomes=outcomes, prices=prices
    )
    return use_case(path, None if status is None else "run")


def _record(
    path: Path, status: CheckStatus | None = None, prices: Any = BOOK
) -> dict[str, Any]:
    """The session's Record as JSON carries it, checked against its schema."""
    doc = record_of(
        _explain(path, status, prices),
        tokenizer="regex",
        calibration=default_calibration().calibration(),
    )
    loaded: dict[str, Any] = json.loads(json.dumps(doc))
    jsonschema.Draft7Validator(schema("ter.record/0.2")).validate(loaded)
    return loaded


def _turn_usage(path: Path) -> TokenUsage:
    (usage,) = [
        e.usage
        for e in ClaudeCodeJsonlSource().read(path).events
        if e.usage is not None
    ]
    return usage


@pytest.mark.req("TER-SRC-032")
class TestWritesByLifetime:
    def test_a_turn_reports_both_lifetimes(self, tmp_path: Path) -> None:
        usage = _turn_usage(_session(tmp_path, _turn("a", _usage(split=(30, 70)))))
        assert usage.cache_creation_tokens == 100
        assert usage.cache_creation_1h_tokens == 70
        assert usage.cache_writes == (30, 70)
        assert not usage.cache_lifetime_unstated

    def test_no_split_is_unstated_not_zero(self, tmp_path: Path) -> None:
        usage = _turn_usage(_session(tmp_path, _turn("a", _usage(written=100))))
        assert usage.cache_creation_1h_tokens is None
        assert usage.cache_writes == (100, 0)
        assert usage.cache_lifetime_unstated

    @pytest.mark.parametrize(
        "split",
        [
            {},
            {"other": 100},
            "100",
            None,
            {"ephemeral_5m_input_tokens": 1, "ephemeral_1h_input_tokens": 1},
            {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": "9"},
            {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": -1},
            {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": False},
        ],
    )
    def test_a_split_that_does_not_add_up_is_not_believed(
        self, tmp_path: Path, split: object
    ) -> None:
        block = _usage(written=100) | {"cache_creation": split}
        usage = _turn_usage(_session(tmp_path, _turn("a", block)))
        assert usage.cache_creation_tokens == 100
        assert usage.cache_creation_1h_tokens is None

    def test_the_split_survives_the_merge_of_a_message_s_records(
        self, tmp_path: Path
    ) -> None:
        first, second = (_turn("a", _usage(split=(0, 9))) for _ in range(2))
        second["uuid"] = "uuid-a2"
        second["message"]["content"] = [{"type": "text", "text": "More."}]
        usage = _turn_usage(_session(tmp_path, first, second))
        assert usage.cache_writes == (0, 9)

    def test_no_writes_leaves_nothing_unstated(self) -> None:
        assert not TokenUsage(cache_read_tokens=5).cache_lifetime_unstated

    def test_more_one_hour_tokens_than_writes_are_capped(self) -> None:
        usage = TokenUsage(cache_creation_tokens=10, cache_creation_1h_tokens=12)
        assert usage.cache_writes == (0, 10)


class TestPricingByLifetime:
    @pytest.mark.req("TER-ANL-048")
    def test_each_lifetime_is_priced_at_its_own_rate(self, tmp_path: Path) -> None:
        record = _record(_session(tmp_path, _turn("a", _usage(split=(M, M)))))
        assert record["cost"]["usd"] == pytest.approx(1.25 + 2.0)
        assert record["cost"]["by_token_type"]["cache_write"] == pytest.approx(3.25)
        assert record["cost"]["estimated"] is False
        assert record["usage"]["cache_write"] == 2 * M
        assert record["usage"]["cache_write_1h"] == M
        assert record["usage"]["cache_write_unstated"] == 0
        assert sum(record["cost"]["by_activity_class"].values()) == pytest.approx(3.25)

    @pytest.mark.req("TER-ANL-048")
    def test_the_shipped_book_prices_one_hour_writes_at_twice_the_input(self) -> None:
        book = default_price_book()
        for model in book.models():
            rates = book.rate(model)
            assert rates.cache_write == pytest.approx(1.25 * rates.input)
            assert rates.cache_write_1h == pytest.approx(2 * rates.input)

    @pytest.mark.req("TER-ANL-048")
    def test_context_enters_at_the_turn_s_own_mix_of_lifetimes(self) -> None:
        mixed = TokenUsage(cache_creation_tokens=4, cache_creation_1h_tokens=1)
        assert write_rate(mixed, RATES) == pytest.approx((3 * 1.25 + 2.0) / 4)
        # As in the turn's cost, one-hour writes with no rate add nothing.
        assert write_rate(mixed, NO_1H) == pytest.approx(3 * 1.25 / 4)
        assert write_rate(TokenUsage(cache_read_tokens=4), RATES) == 1.25
        unstated = TokenUsage(cache_creation_tokens=4)
        assert write_rate(unstated, RATES) == 1.25

    @pytest.mark.req("TER-ANL-049")
    def test_one_hour_writes_without_a_rate_are_counted_not_priced(
        self, tmp_path: Path
    ) -> None:
        turn = _turn("a", _usage(tokens_in=M, split=(M, 3)), model="old")
        cost = _record(_session(tmp_path, turn))["cost"]
        assert cost["usd"] == pytest.approx(1.0 + 1.25)
        assert cost["unpriced_cache_write_1h_tokens"] == 3
        assert cost["estimate_reasons"] == ["unpriced-cache-writes"]
        # The turn itself has a price: only those tokens go without one.
        assert cost["unpriced_turns"] == 0

    @pytest.mark.req("TER-ANL-049")
    def test_the_arithmetic_refuses_to_price_them(self) -> None:
        counts = TokenCounts(cache_write_1h=1)
        message = "^these rates have no one-hour cache-write price$"
        with pytest.raises(ValueError, match=message):
            usage_cost(counts, NO_1H)
        assert usage_cost(TokenCounts(cache_write=M), NO_1H) == 1.25
        assert usage_cost(TokenCounts(cache_write_1h=M), RATES) == 2.0

    @pytest.mark.req("TER-ANL-049")
    def test_a_book_may_leave_the_rate_out_but_not_misstate_it(
        self, tmp_path: Path
    ) -> None:
        def book(**extra: object) -> JsonPriceBook:
            rates = {"input": 1, "output": 5, "cache_read": 0.1, "cache_write": 1.25}
            entry = {
                "model": "m",
                "effective_from": "2025-01-01",
                "source": "test",
                "rates": rates | extra,
            }
            path = tmp_path / "book.json"
            document = {
                "schema": "ter.price_book/1",
                "currency": "USD",
                "unit": "per_million_tokens",
                "prices": [entry],
            }
            path.write_text(json.dumps(document), encoding="utf-8")
            return JsonPriceBook(path)

        assert book().rate("m").cache_write_1h is None
        assert book(cache_write_1h=2).rate("m").cache_write_1h == 2.0
        for bad in ("2", None, True, -1):
            with pytest.raises(ValueError, match="malformed"):
                book(cache_write_1h=bad)

    @pytest.mark.req("TER-ANL-049")
    def test_unpriced_tokens_add_up_over_turns(self) -> None:
        turn = TokenUsage(
            cache_creation_tokens=3, cache_creation_1h_tokens=3, model="old"
        )
        cost = price_turns([turn, turn], BOOK, DAY)
        assert cost.unpriced_cache_write_1h_tokens == 6 and cost.usd == 0.0

    @pytest.mark.req("TER-ANL-048")
    def test_a_free_one_hour_write_is_free_and_not_unpriced(self) -> None:
        free = Rates(1.0, 10.0, 0.1, 1.25, 0.0)
        book = InMemoryPriceBook([PriceEntry("m", date(2020, 1, 1), free)])
        turn = TokenUsage(
            cache_creation_tokens=M, cache_creation_1h_tokens=M, model="m"
        )
        cost = price_turns([turn], book, DAY)
        assert cost.usd == 0.0 and not cost.estimated
        assert dict(cost.by_token_type)["cache_write"] == 0.0
        assert write_rate(turn, free) == 0.0

    @pytest.mark.req("TER-ANL-050")
    def test_an_unstated_lifetime_is_priced_as_five_minutes_and_estimated(
        self, tmp_path: Path
    ) -> None:
        record = _record(_session(tmp_path, _turn("a", _usage(written=M))))
        assert record["cost"]["usd"] == pytest.approx(1.25)
        assert record["cost"]["estimate_reasons"] == ["no-cache-lifetime"]
        assert record["usage"]["cache_write_unstated"] == M
        assert record["usage"]["cache_write_1h"] == 0

    @pytest.mark.req("TER-ANL-050")
    def test_every_reason_reads_as_text(self) -> None:
        for reason in ("no-cache-lifetime", "unpriced-cache-writes"):
            assert "cache writes" in EstimateReason.TEXT[reason]

    @pytest.mark.req("TER-ANL-051")
    def test_a_dated_id_is_priced_only_when_the_book_names_it(self) -> None:
        book = default_price_book()
        named = TokenUsage(output_tokens=M, model="claude-haiku-4-5-20251001")
        other = TokenUsage(output_tokens=M, model="claude-haiku-4-5-20990101")
        cost = price_turns([named, other], book, DAY)
        assert cost.usd == pytest.approx(5.0)
        assert cost.unpriced_turns == 1
        assert cost.unpriced_models == ("claude-haiku-4-5-20990101",)
        assert cost.estimate_reasons == ("unpriced-turns",)


class TestPriceTurns:
    @pytest.mark.req("TER-REC-007")
    def test_adds_up_by_model_and_token_type(self) -> None:
        turns = [
            TokenUsage(input_tokens=M, output_tokens=M, model="old"),
            TokenUsage(cache_read_tokens=M, model="m"),
            TokenUsage(output_tokens=M, model="m"),
        ]
        cost = price_turns(turns, BOOK, DAY)
        assert (cost.turns, cost.usd) == (3, pytest.approx(21.1))
        assert [(c.model, c.turns) for c in cost.by_model] == [("m", 2), ("old", 1)]
        assert [c.usd for c in cost.by_model] == pytest.approx([10.1, 11.0])
        assert dict(cost.by_token_type) == pytest.approx(
            {"input": 1.0, "cache_read": 0.1, "cache_write": 0.0, "output": 20.0}
        )
        assert cost.unpriced_models == () and not cost.estimated

    @pytest.mark.req("TER-REC-007")
    def test_no_turns_and_no_date_are_said(self) -> None:
        cost = price_turns([], BOOK, None)
        assert cost.usd == 0.0 and cost.by_token_type == () and cost.estimated
        assert cost.estimate_reasons == (
            "no-cache-fields",
            "no-usage",
            "no-session-date",
        )

    @pytest.mark.req("TER-ANL-041")
    def test_one_turn_without_cache_fields_marks_the_whole(self) -> None:
        turns = [
            TokenUsage(output_tokens=1, model="m", cache_reported=False),
            TokenUsage(output_tokens=1, model=None),
        ]
        cost = price_turns(turns, BOOK, DAY)
        assert cost.estimate_reasons == ("no-cache-fields", "unpriced-turns")
        assert cost.unpriced_models == ("<unnamed>",)


@pytest.mark.req("TER-REC-007")
class TestSubagents:
    def test_their_turns_are_reported_apart(self, tmp_path: Path) -> None:
        path = _session(
            tmp_path,
            _turn("a", _usage(tokens_in=M)),
            one=[_turn("b", _usage(out=M)), _turn("c", _usage(split=(0, M)))],
            two=[_turn("d", _usage(tokens_in=5), model="nobody")],
        )
        record = _record(path)
        assert record["usage"]["model_turns"] == 1
        assert record["cost"]["usd"] == pytest.approx(1.0)
        block = record["subagents"]
        assert (block["transcripts"], block["unread_records"]) == (2, 0)
        assert block["usage"]["model_turns"] == 3
        assert block["usage"]["cache_write_1h"] == M
        assert [m["model"] for m in block["usage"]["by_model"]] == ["m", "nobody"]
        cost = block["cost"]
        assert cost["usd"] == pytest.approx(12.0)
        assert cost["unpriced_models"] == ["nobody"] and cost["unpriced_turns"] == 1
        assert cost["by_token_type"]["cache_write"] == pytest.approx(2.0)
        assert cost["by_activity_class"] is None
        assert cost["estimated"] and cost["estimate_reasons"] == ["unpriced-turns"]
        assert cost["unpriced_cache_write_1h_tokens"] == 0

    def test_a_session_without_them_has_no_block(self, tmp_path: Path) -> None:
        path = _session(tmp_path, _turn("a", _usage(out=1)))
        assert _record(path)["subagents"] is None
        assert _explain(path).subagent_cost is None

    def test_without_prices_their_usage_stays(self, tmp_path: Path) -> None:
        path = _session(tmp_path, one=[_turn("b", _usage(out=3))])
        block = _record(path, prices=None)["subagents"]
        assert block["cost"] is None and block["usage"]["output"] == 3

    def test_no_content_of_a_subagent_reaches_the_record(self, tmp_path: Path) -> None:
        turn = _turn("b", _usage(out=3))
        turn["message"]["content"][0]["text"] = "zanzibar billing"
        text = json.dumps(_record(_session(tmp_path, zanzibar=[turn])))
        assert "zanzibar" not in text

    def test_an_edited_subagent_figure_is_found(self, tmp_path: Path) -> None:
        path = _session(tmp_path, one=[_turn("b", _usage(out=M))])
        claimed = _record(path)
        claimed["subagents"]["usage"]["output"] += 1
        calibration = default_calibration().calibration()
        check = check_record(
            claimed, _explain(path), tokenizer="regex", calibration=calibration
        )
        assert [d[0] for d in check.differences] == ["subagents.usage.output"]

    def test_a_record_from_before_they_were_counted_still_verifies(
        self, tmp_path: Path
    ) -> None:
        path = _session(
            tmp_path,
            _turn("a", _usage(tokens_in=M, split=(4, 0))),
            _total(3.0),
            one=[_turn("b", _usage(out=M))],
        )
        claimed = _record(path)
        claimed["schema"] = "ter.record/0.1"
        del claimed["subagents"], claimed["harness"]
        del claimed["outcome"]["usd_per_verified_outcome"]
        del claimed["cost"]["unpriced_cache_write_1h_tokens"]
        for tokens in (claimed["usage"], *claimed["usage"]["by_model"]):
            del tokens["cache_write_1h"], tokens["cache_write_unstated"]
        claimed["produced_by"]["event_schema"] = "ter.event/0.5"
        events = ClaudeCodeJsonlSource().read(path).events
        old_digest = events_digest(events, lifetimes=False)
        claimed["integrity"]["events_digest"] = old_digest
        jsonschema.Draft7Validator(schema("ter.record/0.1")).validate(claimed)
        calibration = default_calibration().calibration()
        check = check_record(
            claimed, _explain(path), tokenizer="regex", calibration=calibration
        )
        assert check.differences == () and check.ok
        assert any("subagents" in note for note in check.notes)

    def test_a_current_record_cannot_leave_the_blocks_out(self, tmp_path: Path) -> None:
        path = _session(tmp_path, one=[_turn("b", _usage(out=M))])
        claimed = _record(path)
        del claimed["subagents"]
        check = check_record(
            claimed,
            _explain(path),
            tokenizer="regex",
            calibration=default_calibration().calibration(),
        )
        assert not check.ok and check.notes == ()

    def test_amounts_are_rounded_to_a_millionth_of_a_dollar(
        self, tmp_path: Path
    ) -> None:
        odd = _usage(tokens_in=1, out=1, read=7)
        path = _session(
            tmp_path, _turn("a", odd), _total(0.12345678), one=[_turn("b", odd)]
        )
        record = _record(path, CheckStatus.PASSED)
        # 1 x $1 + 1 x $10 + 7 x $0.10 a million = $0.0000117 a transcript.
        assert record["cost"]["usd"] == 0.000012
        assert record["cost"]["by_token_type"]["cache_read"] == 0.000001
        assert record["subagents"]["cost"]["usd"] == 0.000012
        assert record["subagents"]["cost"]["by_token_type"]["cache_read"] == 0.000001
        assert record["outcome"]["usd_per_verified_outcome"] == 0.000023
        assert record["harness"]["usd"] == 0.123457

    def test_a_session_with_no_step_is_dated_by_its_other_events(
        self, tmp_path: Path
    ) -> None:
        book = InMemoryPriceBook(
            [
                PriceEntry("m", date(2026, 1, 1), RATES),
                PriceEntry("m", date(2026, 12, 20), Rates(9.0, 90.0, 9.0, 9.0)),
            ]
        )
        path = tmp_path / "s.jsonl"
        stop = {
            "type": "system",
            "subtype": "stop_hook_summary",
            "uuid": "stop",
            "sessionId": "s",
            "timestamp": "2026-12-01T10:00:00.000Z",
        }
        late = _turn("x", None, model="<synthetic>")
        late["message"]["content"] = []
        _write(path, [late, stop])
        agent = tmp_path / "s" / "subagents" / "agent-one.jsonl"
        _write(agent, [_turn("b", _usage(out=M))])
        explained = _explain(path, prices=book)
        assert explained.analysis.steps == () and explained.trace.events
        assert explained.subagent_cost is not None
        assert explained.subagent_cost.usd == pytest.approx(10.0)


@pytest.mark.req("TER-REC-005")
def test_the_digest_covers_each_turn_s_cache_lifetimes(tmp_path: Path) -> None:
    """Moving one-hour writes between two turns leaves every sum as it was."""

    def digest(name: str, *splits: tuple[int, int], lifetimes: bool = True) -> str:
        turns = [_turn(str(i), _usage(split=s)) for i, s in enumerate(splits)]
        path = _session(tmp_path / name, *turns)
        events = ClaudeCodeJsonlSource().read(path).events
        return events_digest(events, lifetimes=lifetimes)

    one, other = ((0, 5), (5, 0)), ((5, 0), (0, 5))
    assert digest("a", *one) != digest("b", *other)
    assert digest("a", *one, lifetimes=False) == digest("b", *other, lifetimes=False)


def _turns(path: Path) -> SubagentTurns:
    found = ClaudeCodeJsonlSource().read(path).subagents
    assert found is not None
    return found


@pytest.mark.req("TER-SRC-033")
class TestEachTurnOnce:
    def test_a_turn_the_session_holds_is_not_the_subagent_s(
        self, tmp_path: Path
    ) -> None:
        shared = _turn("a", _usage(out=5))
        path = _session(tmp_path, shared, one=[shared, _turn("b", _usage(out=7))])
        assert [t.output_tokens for t in _turns(path).turns] == [7]

    def test_siblings_repeating_a_turn_count_it_once_at_its_fullest(
        self, tmp_path: Path
    ) -> None:
        path = _session(
            tmp_path,
            one=[_turn("b", _usage(out=1)), _turn("b", _usage(out=9))],
            two=[_turn("b", _usage(out=4))],
        )
        assert [t.output_tokens for t in _turns(path).turns] == [9]

    def test_without_a_message_id_the_request_then_the_record_names_it(
        self, tmp_path: Path
    ) -> None:
        def bare(name: str, *drop: str) -> dict[str, Any]:
            turn = _turn(name, _usage(out=1))
            del turn["message"]["id"]
            for key in drop:
                del turn[key]
            return turn

        path = _session(
            tmp_path,
            one=[
                bare("b"),
                bare("b"),
                bare("c", "requestId"),
                bare("c", "requestId"),
                bare("d", "requestId", "uuid"),
            ],
            two=[
                _user(),
                *[bare("d", "requestId", "uuid") for _ in range(2)],
            ],
        )
        assert len(_turns(path).turns) == 5

    def test_unnamed_turns_at_one_line_of_two_files_are_two_turns(
        self, tmp_path: Path
    ) -> None:
        turn = _turn("b", _usage(out=1))
        del turn["message"]["id"], turn["requestId"], turn["uuid"]
        path = _session(tmp_path, turn, one=[_user(), turn])
        assert len(_turns(path).turns) == 1

    def test_harness_messages_and_other_records_are_no_turns(
        self, tmp_path: Path
    ) -> None:
        path = _session(
            tmp_path,
            one=[
                _user(),
                _turn("b", _usage(out=1), model="<synthetic>"),
                _turn("c", None),
                {"type": "assistant", "message": "text"},
                {"type": "progress"},
            ],
        )
        assert _turns(path) == SubagentTurns(1, (), 0)

    def test_a_torn_line_is_counted_and_passed_over(self, tmp_path: Path) -> None:
        path = _session(
            tmp_path, one=[_turn("b", _usage(out=1)), '{"type": "assis', "[1]", ""]
        )
        agent = tmp_path / "s" / "subagents" / "agent-one.jsonl"
        agent.write_bytes(agent.read_bytes() + b'{"type": "\xe2\x82')
        found = _turns(path)
        assert len(found.turns) == 1 and found.unread_records == 3

    def test_counts_of_the_wrong_type_read_as_absent(self, tmp_path: Path) -> None:
        usage = {"input_tokens": "9", "output_tokens": -1, "cache_read_input_tokens": 2}
        (turn,) = _turns(_session(tmp_path, one=[_turn("b", usage, model=None)])).turns
        assert turn == TokenUsage(cache_read_tokens=2)


@pytest.mark.req("TER-REC-008")
class TestHarnessTotal:
    def test_the_share_covers_the_session_and_its_subagents(
        self, tmp_path: Path
    ) -> None:
        path = _session(
            tmp_path,
            _turn("a", _usage(tokens_in=M)),
            _total(9.0),
            _total(20.0, hasUnknownModelCost=False),
            one=[_turn("b", _usage(out=M))],
        )
        assert _record(path)["harness"] == {
            "usd": 20.0,
            "complete": True,
            "priced_share": 0.55,
        }

    def test_the_share_can_pass_one(self, tmp_path: Path) -> None:
        path = _session(tmp_path, _turn("a", _usage(tokens_in=M)), _total(0.5))
        assert _record(path)["harness"]["priced_share"] == 2.0

    def test_a_source_without_a_total_has_no_block(self, tmp_path: Path) -> None:
        path = _session(tmp_path, _turn("a", _usage(tokens_in=M)))
        assert _record(path)["harness"] is None

    @pytest.mark.parametrize(
        "bad", ["3", None, True, -1, float("nan"), float("inf"), [1]]
    )
    def test_a_total_that_is_not_an_amount_is_passed_over(
        self, tmp_path: Path, bad: object
    ) -> None:
        turn = _turn("a", _usage(tokens_in=M))
        path = _session(tmp_path, turn, _total(2.0), _total(bad))
        assert _record(path)["harness"]["usd"] == 2.0

    def test_the_total_is_still_metadata_for_coverage(self, tmp_path: Path) -> None:
        path = _session(tmp_path, _turn("a", _usage(tokens_in=M)), _total(1.0))
        trace = ClaudeCodeJsonlSource().read(path)
        assert trace.metadata_by_type == {"cost-state": 1} and trace.coverage == 1.0


@pytest.mark.req("TER-REC-010")
class TestHarnessTotalThatFallsShort:
    def test_a_turn_after_the_total_leaves_no_share(self, tmp_path: Path) -> None:
        path = _session(
            tmp_path,
            _turn("a", _usage(tokens_in=M)),
            _total(2.0),
            _turn("b", _usage(tokens_in=M)),
        )
        assert _record(path)["harness"] == {
            "usd": 2.0,
            "complete": False,
            "priced_share": None,
        }

    def test_a_harness_message_after_it_does_not(self, tmp_path: Path) -> None:
        late = _turn("b", _usage(), model="<synthetic>")
        path = _session(tmp_path, _turn("a", _usage(tokens_in=M)), _total(2.0), late)
        assert _record(path)["harness"]["priced_share"] == 0.5

    def test_a_model_the_harness_could_not_price_leaves_no_share(
        self, tmp_path: Path
    ) -> None:
        total = _total(2.0, hasUnknownModelCost=True)
        path = _session(tmp_path, _turn("a", _usage(tokens_in=M)), total)
        harness = _record(path)["harness"]
        assert harness["complete"] is False and harness["priced_share"] is None

    def test_zero_for_a_session_that_ran_is_no_total(self, tmp_path: Path) -> None:
        ran = _session(tmp_path / "own", _turn("a", _usage(tokens_in=M)), _total(0))
        assert ClaudeCodeJsonlSource().read(ran).harness_total is None
        silent = _session(tmp_path / "silent", _turn("a", None), _total(0))
        assert ClaudeCodeJsonlSource().read(silent).harness_total is None
        agent = _session(tmp_path / "sub", _total(0), one=[_turn("b", _usage(out=1))])
        assert ClaudeCodeJsonlSource().read(agent).harness_total is None

    def test_zero_for_a_session_that_ran_nothing_stands(self, tmp_path: Path) -> None:
        path = _session(tmp_path, _total(0), one=[_user()])
        assert ClaudeCodeJsonlSource().read(path).harness_total == HarnessTotal(0.0)
        assert _record(path)["harness"]["priced_share"] is None
        # Nor is a share of zero dollars a number, whatever TER priced.
        block = _harness(HarnessTotal(0.0), 1.0)
        assert block is not None and block["priced_share"] is None

    def test_an_unpriced_session_reaches_an_unknown_share(self, tmp_path: Path) -> None:
        turn = _turn("a", _usage(tokens_in=M), model="nobody")
        path = _session(tmp_path, turn, _total(2.0))
        assert _record(path)["harness"]["priced_share"] is None
        assert _record(path, prices=None)["harness"]["priced_share"] is None


@pytest.mark.req("TER-REC-009")
class TestCostPerVerifiedOutcome:
    def _path(self, tmp_path: Path, model: str = "m") -> Path:
        return _session(
            tmp_path,
            _turn("a", _usage(tokens_in=M), model=model),
            one=[_turn("b", _usage(out=M), model=model)],
        )

    def test_an_accepted_outcome_cost_all_the_session_spent(
        self, tmp_path: Path
    ) -> None:
        outcome = _record(self._path(tmp_path), CheckStatus.PASSED)["outcome"]
        assert outcome["status"] == "accepted"
        assert outcome["usd_per_verified_outcome"] == pytest.approx(11.0)

    def test_a_rejected_or_unknown_outcome_has_no_cost(self, tmp_path: Path) -> None:
        path = self._path(tmp_path)
        rejected = _record(path, CheckStatus.FAILED)["outcome"]
        assert rejected["usd_per_verified_outcome"] is None
        assert _record(path)["outcome"]["usd_per_verified_outcome"] is None

    def test_an_unpriced_session_is_not_a_free_one(self, tmp_path: Path) -> None:
        path = self._path(tmp_path, model="nobody")
        outcome = _record(path, CheckStatus.PASSED)["outcome"]
        assert outcome["generated_tokens_per_verified_outcome"] is not None
        assert outcome["usd_per_verified_outcome"] is None
        unpriced = _record(path, CheckStatus.PASSED, prices=None)["outcome"]
        assert unpriced["usd_per_verified_outcome"] is None
