# What a pull request cost

`python -m ter change post` divides the cost of recorded sessions over the
pull requests they worked on. [ADR 0010](../decisions/0010-posting-turns-to-pull-requests.md)
records the rule and why.

> **The rule is not judged yet.** Until a person has checked a sample of it
> (point P215), read its figures as a proposal, and do not quote them.

```bash
python -m ter change post ~/.claude/projects --clone ~/code/app --json posting.json
```

It prints how many turns, and how much money, each route of the rule placed
and how much reached no pull request. The two add up to what the sessions
cost, subagent turns included, or the command refuses to print anything. It
never names a pull request on the terminal.

## The rule, `branch-then-next/1`

Each model turn goes to the first of these that applies:

| Route | The turn goes to |
|---|---|
| `branch` | the pull request whose head branch the turn was working on, unless it had already merged or closed |
| `next` | the next pull request the same session opened after the turn |
| unposted | none, with the reason |

The branch a turn worked on is the last one a `git` or `gh` command of its
transcript named. The harness's own branch stamp is used until a command names
one. A subagent that names no branch works on its parent's.

| Unposted reason | Meaning |
|---|---|
| `session-names-no-change` | the session neither opened nor linked a pull request |
| `matches-no-change` | it did, but not on this turn's branch, and it opened none later |
| `turn-has-no-time` | the transcript does not say when the turn ran |

## Saying what became of a pull request

Work on a branch after its pull request merged belongs to something else, so
the rule is better with the merge times. TER reads them from files and makes
no network call:

| Option | Reads | Knows |
|---|---|---|
| `--clone DIR` | merge commits and `(#12)` titles on the clone's default branch | merged ones |
| `--pulls FILE` | saved GitHub CLI output | every state |

```bash
gh pr list --state all --limit 1000 \
  --json number,state,createdAt,closedAt,mergedAt,headRefName,url > pulls.json
python -m ter change post ~/.claude/projects --pulls pulls.json
```

A title that ends in the number of a pull request still open, on a commit made
straight to the default branch, reads as its merge. Where that happens, use
`--pulls`.

Both can be given more than once and together; the saved list answers first.
A pull request neither knows is `unknown`, never assumed open.

## Judging a sample

```bash
python -m ter change post ~/.claude/projects --clone ~/code/app \
  --judge judge.csv --sample 30 --seed 1
```

Each row is a pull request with what was posted to it, when, the prompts those
turns answered and the files they edited. Write `right`, `wrong` or `unsure`
in the first column. The same sessions and seed draw the same sample.

The CSV names pull requests and quotes prompts. It is created readable by its
owner only; keep it on your machine. An existing file is never written over,
so a second run cannot lose verdicts. Files changed by shell commands are not
listed.

## The document

`--json` writes `ter.posting/0.1`
([schema](../../src/ter/data/schemas/ter.posting/0.1.json)): the rule, the
price book, each session's total, the sums by route and by reason, and one
entry per pull request with its outcome, turns and cost by route. Sessions,
repositories and pull requests appear as digests and branches not at all
(TER-PST-005). Money is priced on each session's date, as in its
[Record](record.md).
