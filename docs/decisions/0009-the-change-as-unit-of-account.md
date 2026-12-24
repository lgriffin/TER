# ADR 0009: The change as TER's unit of account

- Status: accepted
- Date: 2026-12-24
- Source: "What a change costs: TER's next step for tokenomics" (direction
  document, 24 Dec 2026), its staged path and its read of 61 real sessions;
  it follows [ADR 0007](0007-the-ter-record.md) and
  [ADR 0008](0008-upstream-adapters.md)

## Context

TER writes one Record per session. The field has started to count in
changes: the Tokenomics Foundation's draft VEST model makes the pull request
the task and the release the outcome. A session is not a change. Of the 61
sessions read, 21 name two or more pull requests and 12 pull requests are
named by more than one session.

The same read found that the Records left out most of the spend they were
meant to report. They came to $869.92. Pricing cache writes by lifetime gives
$946.70 for the same turns, and counting subagent transcripts $2,056.56.
Every later figure would inherit that gap.

## Decision

1. **The change becomes the account that sessions post to.** A change is one
   pull request and what became of it. The session Record stays one per
   session and nothing below the new grain is replaced.
2. **The work goes in five stages, each behind a gate that can fail.**

   | Stage | Adds | Gate |
   |---|---|---|
   | C0 Count it all | cache lifetimes, subagent turns, dated model ids, the harness total, cost per outcome | on the 61 sessions, priced usage reaches 85% of the harness's own total and no turn is unpriced |
   | C1 Post it | `pr-link` records read, a named posting rule, one change record per pull request (`ter.change/0.1`) | posted plus unposted equals the total; of 30 changes the owner samples, 24 or more are posted right |
   | C2 Hand it over | VEST rows by pinned version, TER's measures as `x_` fields, `focus.task.id` read from spans | VEST's own formulas, run on TER's rows, return TER's figures |
   | C3 Account for the input side | standing context, lapsed cache, turn shape, what-if pricing | every measure recomputes from events, and the parts add up to the input-side cost |
   | C4 Band it | control charts at the change grain, advice only with outcome evidence | a shadow run is judged before any live advice |

   Each stage's requirements enter the catalogue when it starts, so L0 to L4
   stay met.
3. **Subagent turns are a block of the parent's Record** (C0), not Records of
   their own. They are counted and priced and not analysed: their activity
   class is reported as null, never as any class.
4. **A dated model id is priced only when the price book names it** (C0). The
   book lists it as an alias, with its source. TER never drops a date from a
   name to find a price.
5. **The harness's own total is a check, not a source** (C0). A Record
   reports it and the share of it TER prices, and never fills a gap from it.

## Consequences

- `ter.event/0.6` adds the one-hour part of a turn's cache writes. Earlier
  versions still read, and their writes have no stated lifetime.
- `ter.record/0.1` gains `subagents`, `harness`, cache writes by lifetime and
  `usd_per_verified_outcome`. A Record exported earlier still verifies on
  what it holds, with a note; its cost can differ, because one-hour writes
  now have a price.
- Costs rise on purpose wherever a session wrote to the one-hour cache. A
  source that states no lifetime gives an estimated cost.
- A session's `cost` still covers its own turns only, so the split by
  activity class still sums to it. Read `subagents.cost` beside it.
- What not to claim: that a change costs any given amount, that the posting
  rule is right before it is judged, or that TER implements VEST, which is a
  draft.
