# ADR 0009: The change as the unit of account, and counting all of it first

- Status: accepted
- Date: 2026-12-24
- Source: "What a change costs: TER's next step for tokenomics" (direction
  document, 24 Dec 2026), the sequel to "Upstream of the Bill"
  ([ADR 0007](0007-the-ter-record.md), [ADR 0008](0008-upstream-adapters.md))

## Context

A TER Record covers one session. Work is reviewed, merged and counted by the
change: one pull request and what became of it. The Tokenomics Foundation's
draft VEST schema (Value Evidence for Spend and Telemetry) counts the same
way, and the Foundation's software-engineering guide makes the pull request
the task.

A read-only run over the 61 sessions behind [record.md](../ter4/record.md)'s
first real run showed two things.

**The session is not the change.** One session can name many pull requests,
and one pull request can be worked on by several sessions. An outcome label
per session hides both.

**The count under every later figure is incomplete:**

- A Record counts the model turns of the session's own file. Claude Code
  writes each subagent's turns to a file of its own, and no Record counts
  them.
- The session source reads one cache-write count for each turn, and the price
  book holds one cache-write rate. Anthropic bills a five-minute write at 1.25
  times the input price and a one-hour write at twice. Claude Code records
  both counts on every turn.
- Claude Code writes its own running cost total into the session. TER files
  that record as metadata, so nothing says how much of the total a Record
  reaches.
- A Record reports tokens per verified outcome and no cost per outcome.

## Decision

1. **The change becomes TER's unit of account.** Session Records are the
   entries, and a change is the account they post to. The Record stays one
   object per session.
2. **The count comes first.** Stage C0 completes what a Record counts before
   any object at the change grain is built, because every later figure
   inherits the count.
3. **Stage C0 is six requirements**, entered now as planned:

   | Requirement | Adds |
   |---|---|
   | TER-SRC-032 | Cache writes by lifetime on each model turn |
   | TER-ANL-048 | One-hour cache writes priced at their own rate |
   | TER-ANL-049 | One-hour cache writes with no such rate counted as unpriced |
   | TER-REC-007 | Subagent turns, usage and cost, apart from the session's own |
   | TER-REC-008 | The harness's own cost total, and the share the Record reaches |
   | TER-REC-009 | Cost per verified outcome, subagent cost included |

4. **A subagent's turns are reported in the parent session's Record**, in a
   block of their own, so the session's existing figures keep their meaning.
   Cost per verified outcome and the share of the harness total use both
   together.
5. **A model id the price book does not hold stays unpriced.** That is the
   rule today, and dated ids get no exception by guess: the book names them,
   or they are counted as unpriced.

## Consequences

- **L1 and L2 are open again until C0 lands.** A level is claimed only when
  every requirement at it is verified. TER-SRC-032 sits at L1 and the other
  five at L2. ADR 0007 and ADR 0008 kept such rows out of the catalogue until
  their code arrived; this one enters them first, on purpose, so the gap is
  on record. The CI gates check verified rows only and still pass, and the
  runtime ceiling stays at L4.
- Points P212 to P214 carry the six requirements.
- `ter.record` needs a new version, because its schema is closed, and the
  golden cost snapshots change on purpose.
- The published cost in record.md is what the Records counted, not what the
  sessions cost. It is corrected when C0 reruns those sessions.
- A FOCUS price file whose cache-write rows do not state a lifetime gives no
  one-hour rate, so TER-ANL-049 applies to it.

## Stage C0 as built (24 Dec 2026)

- `ter.record/0.2` holds the new blocks. `ter.record/0.1` still reads and
  verifies on what it holds; its cost can differ, because one-hour writes now
  have a price.
- Four requirements were found while building and entered with it:
  TER-SRC-033 (a turn several transcripts repeat counts once), TER-ANL-050
  (writes of no stated lifetime are priced as five-minute ones and marked
  estimated), TER-ANL-051 (a dated id the book does not name is unpriced)
  and TER-REC-010 (no share of a harness total that does not cover the
  session).
- All ten are verified, so L1 and L2 are met again. The rerun of the 61
  sessions is described in [record.md](../ter4/record.md), without its
  dollar figures, because which of them may be published is not decided.

## Not decided here

- The change record itself: its name, its schema and its requirements.
- The rule that posts a turn to a pull request. A prototype exists and nobody
  has judged it. (Named since in
  [ADR 0010](0010-posting-turns-to-pull-requests.md).)
- What counts as the outcome of a change: merged, or merged and held for a
  set time.
- Whether pull request state is read from Git alone or also from GitHub.
- The VEST exporter, and TER's route into the VEST working groups.

What not to claim: that TER implements VEST, which is a draft, or that TER
reports the cost of a change, which no code here does yet.
