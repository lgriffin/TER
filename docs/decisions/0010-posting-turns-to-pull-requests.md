# ADR 0010: Posting model turns to pull requests by a named rule

- Status: accepted; the rule itself is not judged yet
- Date: 2026-12-24
- Source: "What a change costs: TER's next step for tokenomics" (direction
  document, 24 Dec 2026), Stage C1; follows
  [ADR 0009](0009-the-change-as-the-unit-of-account.md)

## Context

ADR 0009 made the change, one pull request and what became of it, TER's unit
of account. A session is not a change, so its cost has to be divided. Three
facts about Claude Code transcripts, measured on the owner's 61 sessions,
shape how:

- Claude Code writes a `pr-link` record when a session names a pull request,
  whether it opened it, pushed to it or only read it. The record does not say
  which, and carries no branch.
- The `gitBranch` stamped on every record is the branch of the folder the
  session started in. Sessions that work in a second worktree keep the first
  one's stamp, so it named the pull request's branch in about a third of the
  cases that could be checked.
- The commands say more. The `--head` of `gh pr create`, else the last branch
  a `git` command named, gave the right branch in nearly all of them.

## Decision

1. **The rule has a name: `branch-then-next/1`.** Every posting carries it,
   because another rule gives other figures. A changed rule gets a new name.
2. **For each model turn, in order:**
   1. *branch*: the pull request whose head branch the turn was working on,
      unless it had already closed. When one branch served several pull
      requests, the first that was still open;
   2. *next*: the next pull request the same session opened after the turn,
      which is where planning and reading before a branch exists goes;
   3. otherwise the turn is *unposted*, with a reason: the session names no
      pull request, none matches, or the turn has no time.
3. **The sums must close.** The sessions' total is priced on its own. A
   posting whose posted and unposted turns or cost do not add up to it is
   refused.
4. **Unposted cost is reported, never spread.** Dividing it over the pull
   requests would hide how much the rule could not place.
5. **TER makes no network call.** What became of a pull request comes through
   the `ChangeStates` port from local clones, which know merged ones only, or
   from a saved `gh pr list`. What neither knows is `unknown`.
6. **The exported document names nothing.** `ter.posting/0.1` holds digests of
   sessions, repositories and pull requests. As with the Record
   ([ADR 0007](0007-the-ter-record.md)), a digest is unkeyed, so someone who
   can guess a pull request's name can confirm the guess.
7. **A person judges the rule before anything is built on it.** `--judge`
   writes a random sample with an empty verdict. The bar is 24 of 30 posted
   right. The change record, its schema and any band of costs wait for it.

## Consequences

- Point P215 is `partial` until the sample is judged.
- Work on a branch after its pull request merged is not charged to it. Without
  a source of states TER cannot see the merge, and that work is posted to the
  merged pull request.
- Reviewing or merging someone's pull request from another branch is not
  posted to it by the branch route.
- A pull request opened by hand on the website, and never linked, does not
  exist for TER.

## Not decided here

- The change record and its requirements.
- What counts as the outcome of a change beyond merged or not.
