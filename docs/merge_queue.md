# Land a pull request through the merge queue

Every change reaches `main` through Mergify's merge queue. The configuration
is [`.mergify.yml`](../.mergify.yml). Original PR heads require `prequeue`.
Temporary batch drafts require `gate`, `boundary allowlists only shrink`
and `import surface`. Development tests run
as admitted Flux jobs; cite their job IDs and results in the PR body.

## Before you queue

1. Name your branch `prismaquant-<issue>` or `prismaquant-<issue>-<word>`.
   Suffixes use lowercase letters, digits and hyphens, for example
   `prismaquant-<issue>-tl3-<node>`.
2. Reference the same issue in the PR body. A partial change uses
   `Refs #<issue>.` with an open parent issue in this repository. A completed
   issue uses a supported closing reference such as `Closes #<issue>`.
   Put the reference at the start of its own line.
3. Run `tools/ci/static_checks.sh --merge-main` (in a Flux job, with the repo's Python 3.12 environment and `uv` on
   `PATH`). It runs the gate's checks that execute no test on your head merged with the current `main`.
   One of them, `tools/ci/test_growth.py`, refuses a PR that adds more than 250 net lines to `tests/*.py`
   unless one of its commits has a `Test-lines: <reason>` trailer. In a queue draft it counts each PR alone.
4. Run the [prequeue command](ci_gate.md#test-selection-before-queue-admission)
   in Flux and check that `prequeue` passed on the current head.

Classic branch protection requires a pull request but no status checks.
The `queue` label path requires two queue conditions on your PR's text: a body
line `Closes #<N>`, `Fixes #<N>`, `Resolves #<N>`, `Refs #<N>` or `Part of #<N>`,
and a branch `prismaquant-<N>[-suffix]` (`ig/`, `pg/`, `pg-train/` and `release`
branches are exempt). Mergify does not check that the issue exists or is open, or
that the branch number equals the issue number; you keep those rules yourself.
The draft requires three checks: `gate`, `boundary allowlists only shrink` and
`import surface`. The last two are jobs of `.github/workflows/ci.yml`, which runs
on each pull request and thus on each draft. If one of the two has failed on
your PR head, Mergify keeps the PR out of the queue. A PR head with no run of
the two jobs can enter the queue. PQ #6317 read 8 heads of TL3b App PRs, the
newest from 2026-12-02, and none had a workflow run; the cause is not known.
Mergify would also apply any classic required
check to the batch draft, so keep required status checks out of classic protection.

## Queue and dequeue

- Add the `queue` label. Mergify adds `queued` after accepting the PR.
- Remove `queue` to take the PR out of the queue.
- People with write permission and TL3b's GitHub App, `tl3-robtand[bot]`, can
  use the comment commands `@mergifyio queue` and `@mergifyio requeue`.
  Put the command at the start of the comment.

## What happens to a PR

Mergify checks up to eight PRs in a draft, and up to two drafts at a time, in
`queue` label order. A PR with the `priority` label goes next after the running drafts.
For each batch, Mergify opens a temporary draft on a `mergify/merge-queue/` branch.
The draft contains the newest `main` and those PRs. Its three required checks must pass before merge.
An external merge resets the check. Original PR heads stay unchanged.

Mergify merges each PR of a passing batch with a merge commit. Mergify splits a failed batch
until it finds the failing PR. Only that PR leaves the queue, with `dequeued` and a link to
the failure. Checks have a 90-minute timeout and no automatic retries.

## Requeue after a failure

A failed PR stays out of the queue even if it still has the `queue` label.
Removing and re-adding that label does not requeue it.

1. Read the failed check and Mergify's comment. Fix the PR, or resolve the
   infrastructure failure, and push any needed changes.
2. Keep the `queue` label and wait for the current head's `prequeue` and
   required checks to pass.
3. Comment `@mergifyio queue`. Mergify rechecks the conditions and queues the PR.
   The older `@mergifyio requeue` command still works but is deprecated.

Never merge outside the queue.
