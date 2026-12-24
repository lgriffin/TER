# The TER Record

A TER Record is one JSON object (`ter.record/0.1`) per session: what was
consumed, what it did, what was verified and how sure TER is. It carries no
prompt, path, file content, tool input or tool output, so it can leave the
machine the session ran on and be joined to billing and telemetry data
without anyone reading the session.
[ADR 0007](../decisions/0007-the-ter-record.md) records why; the JSON Schema
is `src/ter/data/schemas/ter.record/0.1.json`.

```bash
python -m ter record export session.jsonl --out session.record.json
python -m ter record verify session.record.json session.jsonl
```

`export` reads the session the way `python -m ter a3` does (`--tokenizer`,
`--ter`, `--outcome`) and prices it with the shipped price book. `verify`
rebuilds the record from the session it names, with the tokenizer and
TER 3 mode the record says it was built with, and lists every figure that
differs: exit 0 when the session is the one the record's events digest
names and every figure matches, 1 when not, 2 when either cannot be read.

## What it holds

| Block | Holds | Comes from |
|---|---|---|
| `produced_by` | event schema, tokenizer, detector fingerprint, TER 3 method | the run |
| `session` | hashed id, source format, event count, record coverage, usage limits | `SessionTrace` |
| `join` | models, charge period (the session date); principal, credential and conversation stay null | the source |
| `usage` | model turns and provider tokens: input, cache read, cache write, output, in all and by model (`by_model`, for the FOCUS join); cache writes with their one-hour part and the part of no stated lifetime. The session's own turns only | `TokenUsage` on each turn |
| `work` | generated and context tokens, tokens by activity class, waste tokens, flow efficiency by tokens and by time, TER | the L2 scorecard |
| `findings` | per detector: waste, kind, counts, confidence range, avoidable and uncertain tokens, evidence events, judged samples | findings and `ter/data/calibration.json` |
| `outcome` | verdict and check counts, generated tokens and cost per verified outcome; `unknown` with no evidence | `ter.domain.outcome` |
| `shape` | intents, model turns per intent, agent depth, observed Big-T class | [observed shape](l2-explained.md#observed-shape) |
| `cost` | session cost by token type and by activity class, whole turn and output only, with every estimate reason; null without prices. The session's own turns only | [cost by activity class](l2-explained.md#context-inventory-and-dated-cost) |
| `subagents` | transcripts, model turns, usage and cost of the session's subagents; null when it has none | `SubagentTurns` on the trace |
| `harness` | the harness's own cost total, whether it covers the session, and the share of it TER prices; null when the source holds none | Claude Code's last `cost-state` record |
| `integrity` | digests of the event stream and the evidence graph | the events and the graph |

## Rules

- **No content** (TER-REC-002). A finding is its detector and its numbers;
  its title, subject, explanation and evidence ids stay in the A3. The
  schema closes every object, and the only free strings are identifiers TER
  defines, model names the provider reported, dates and digests. A price
  book named by a path is reported as `custom`, and an outcome keeps its
  counts, never a check's name. A test scans each corpus session's text and
  tool arguments for any string that reaches its record.
- **Uncertainty travels with the number** (TER-REC-003, TER-REC-004).
  Tokens and cost a finding below 0.70 claims are `uncertain`, never
  `avoidable`. Each detector carries `calibration`: how many of its findings
  were judged on real sessions, over how many samples, and how many were
  waste, not waste or unsure. Counts are as judged under the rule in force
  that day; they say how much judgement a figure rests on, not its
  precision. The samples are data in `src/ter/data/calibration.json`
  (`ter.calibration/1`), read through the `CalibrationSource` port.
- **No outcome, no per-outcome figure** (TER-REC-006).
- **The whole spend** (TER-REC-007 to TER-REC-010,
  [ADR 0009](../decisions/0009-the-change-as-unit-of-account.md)). A
  subagent's turns sit in its own transcript, so they are reported in
  `subagents`, priced on the session's date, and add to `cost` to give the
  session's spend. A turn that several transcripts repeat counts once
  (TER-SRC-033). No detector reads them, so their `by_activity_class` is
  null. `harness.priced_share` is that spend over the harness's own total. It
  is null when a model turn follows the total or the harness met a model it
  could not price, and it can pass 1. A total of zero for a session whose
  models ran is read as no total. `usd_per_verified_outcome` is the whole
  spend of an accepted session, and null when no turn was priced. One limit:
  `cost-state` carries no time, so a background subagent that works on after
  the last total is not noticed, and the share then reads high.
- **Cache writes by lifetime** (TER-SRC-032, TER-ANL-048 to TER-ANL-050). A
  one-hour write costs twice the input price and a five-minute one 1.25 times
  it. Writes of no stated lifetime are priced as five-minute ones and mark
  the cost `no-cache-lifetime`. When a price has no one-hour rate, as in a
  FOCUS price file, those tokens are counted in
  `unpriced_cache_write_1h_tokens` and left out of the cost.
- **Recomputable** (TER-REC-005). The events digest ties a record to the
  session it was built from; `verify` rebuilds it from there.

## What it does not claim

The Record measures what the tokens did and reports a verdict beside it; it
does not measure value. Most detectors are not calibrated, so `avoidable`
is a hypothesis wherever `calibration.judged` is small. Records are not for
ranking models, vendors, harnesses or people.

The golden Records in `tests/golden/snapshots/record/` price the synthetic
corpus at sonnet rates. On `lean_mix` the avoidable work is 4.2% of the
session's cost priced by its output tokens and 19.3% priced by the whole
turns it consumed. The synthetic usage was written by hand, so only the gap
matters, and whether it holds is a question for real sessions.

## The first real run (25 Nov 2026)

> **Corrected 24 Dec 2026.** The dollar figures in this section count each
> session's own transcript, with every cache write at the five-minute rate.
> Priced by lifetime the rerun's $869.92 is $946.70, and with subagent
> transcripts $2,056.56. The waste share of 3.1% is of what was counted then.
> "No turn was unpriced" held for top-level transcripts only: subagent turns
> name dated model ids the book did not hold.

The owner exported Records for 61 of his own Claude Code sessions (top-level
sessions only; the records stay on his PC). Every export succeeded. Only 7
sessions had a priced turn, because the price book then held three models
and the sessions mostly ran newer ones: 6,042 turns were unpriced, counted
and never guessed. Over the $62.78 those 7 sessions cost:

| Class | Whole turn | Output only | Ratio |
|---|---:|---:|---:|
| avoidable | $0.43 (0.7%) | $0.25 (0.4%) | 1.7× |
| uncertain | $4.40 (7.0%) | $0.78 (1.2%) | 5.7× |
| both | $4.82 (7.7%) | $1.03 (1.6%) | 4.7× |

So the gap the synthetic corpus showed holds on real sessions: pricing waste
by its output alone understates it about fivefold. Most of it is still
uncertain (ADR 0006), so it is a hypothesis until those detectors are
judged.

The run changed three things:

- The price book gained the current models (Claude Opus 5.5 and 5, Sonnet
  5.5 and 5, Fable 5.2 and 5.1) at their published rates, and the Haiku 4.5
  and Opus 4.6 rates TER 3 carried, which were an earlier generation's, were
  corrected (Opus 4.6 now costs a third of the old figure).
- Messages Claude Code writes itself, which name the model `<synthetic>`,
  carry no usage (TER-ANL-044): no model ran, so they are not unpriced turns.
  There were 30.
- A Record counts unpriced turns but not which model each was; the per-model
  counts above came from the session files.

### The rerun with the corrected book

The same 61 sessions, rerun with that book: every export succeeded, 52
sessions had priced turns (the other 9 had no model turns at all), and no
turn was unpriced. Over the $869.92 they cost:

| Class | Whole turn | Output only | Ratio |
|---|---:|---:|---:|
| value adding | $160.56 (18.5%) | $52.67 | |
| necessary non-value-adding | $682.62 (78.5%) | $107.05 | |
| avoidable | $0.71 (0.1%) | $0.35 (0.0%) | 2.0× |
| uncertain | $26.03 (3.0%) | $8.32 (1.0%) | 3.1× |
| avoidable and uncertain | $26.74 (3.1%) | $8.67 (1.0%) | 3.1× |

Over the whole corpus the waste share is smaller than the 7-session sample
suggested (3.1% of cost, not 7.7%), and pricing it by output alone still
understates it about threefold. Almost all of it is uncertain, so the
number to watch is how much of that the judged samples confirm.

### The whole spend (24 Dec 2026)

The same 61 sessions, exported with subagent turns and cache lifetimes
counted (stage C0). Every export succeeded, every Record conforms to its
schema and no turn was unpriced:

| | Turns | USD |
|---|---:|---:|
| The sessions' own turns | 6,379 | 946.70 |
| Their subagents, 225 transcripts | 11,104 | 1,109.10 |
| Together | 17,483 | 2,055.80 |

That is $0.76 less than the read that prompted the work, which counted 13
subagent turns that repeat a turn of the parent.

Forty-nine sessions carry a harness total to compare with. On those TER
prices $1,953.40 of Claude Code's $2,284.40, or 85.5%, just over the 85% the
stage asks for. The share runs from 73.1% to 100% with a median of 97.3%, and
six sessions hold $281.20 of the $331.00 gap. Claude Code counts more cache
reads than the transcripts show, so the likely cause is usage the
transcripts do not hold; it has not been traced.

Of the sessions' own cost, $0.79 is avoidable and $27.08 uncertain. The
subagents' $1,109.10 has no activity class, because nothing analysed it.
