# Native source sanity

`prism-source-sanity` screens the exact Git objects an owner is about to push.
It is adapted from Runner's native push guard at
[`20c4064`](https://github.com/symbiogenesis/SwiftBonsai2Runner/tree/20c4064ddf840c79d4bcc06fa46a2ba24c1414b8/tools/ci/src),
under the same Apache-2.0 license. Prism uses its own workspace, compiler pin and
workflow policy. Prism's owned tooling uses Rust and PowerShell 7.6 or later.

The tracked `.githooks/pre-push` invokes
[Check-PushSanity.ps1](../../.github/ci/Check-PushSanity.ps1). The owner handles
pushes and CI. Installing the hook or preparing the helper authorizes neither.

## Use the push hook

Prerequisites are native Windows ARM64, PowerShell 7.6 or later, Git, the pinned
Rust toolchain and cached locked dependencies. Enable the tracked hook once:

```powershell
git config core.hooksPath .githooks
```

When the checker and its receipt match committed `HEAD`, the hook extracts only
the checking policy. If the cache is missing, stale or corrupt, the hook makes
one offline rebuild of just the checker from committed `HEAD`, using the local
Cargo cache. It verifies the executable's SHA-256 and source receipt before
checking the original outgoing refs. Repair and checking share the original
push allowance. A repair failure blocks the push.

Automatic repair uses Runner's prebuilt `bonsai-tools.exe` as the native
process-tree supervisor. The hook discovers the Runner maintenance install or
an executable on `PATH`. `BONSAI_TOOLS_PATH` selects an absolute executable
path explicitly. For manual cache preparation, declare a source-build allowance
and run this command under external native process-tree supervision:

```powershell
pwsh -NoLogo -NoProfile -File .github/ci/Check-PushSanity.ps1 -Prepare
```

For a read-only full-tree check with a prepared cache, use the commit's full
object ID:

```powershell
pwsh -NoLogo -NoProfile -File .github/ci/Check-PushSanity.ps1 -Commit <full-object-id>
```

The ordinary hook consumes Git's pre-push input and checks each distinct
outgoing commit once. It peels annotated tags, ignores deletions and unions the
changes selected by every remote base for that commit. A new ref or unavailable
remote base selects the complete tree. It does not contact the remote or query CI.

## Scope and limits

Each commit is materialized through a private Git index in invocation-private
temporary storage. The owner's index and working files do not supply source and
cannot hide a broken historical or non-HEAD tip. An empty `.git` directory lets
actionlint inspect local composite-action inputs without copying live metadata.
Git repository-selection environment variables are removed from child commands,
and local replacement refs cannot substitute other objects for outgoing IDs.

Rust/build/formatter changes select `cargo fmt --all -- --check` with the
outgoing snapshot's dated compiler pin and its resolved Rustfmt executable.
Toolchain auto-installation and Cargo network access are disabled. Formatting
precedes the trusted PowerShell policy, which checks selected scripts for syntax
and script contracts without executing them. It routes workflow changes through
Prism's existing workflow validator. The native checker skips PowerShell when
ASCII paths select neither check. Non-ASCII paths use PowerShell's native comparisons.
Workflow checks require its pinned actionlint; Python and model work are never
invoked by this guard.

Changes to the Foundation bundle workflow, root manifest or checker validate
the bundle's static contract from the immutable snapshot. The check shares the
hosted release fixture's exact control commands, limited scope and job cap.

Native child processes and descendants enter an owned Windows Job before
execution. The original bootstrap elapsed time shares a 270-second admission
and work deadline, leaving reserve inside the five-minute owner allowance for
termination, cleanup and observations. Each command has bounded output and
fails closed on missing tools, invalid input, nonzero exit or exhausted time.
The adapter records power before bootstrap and after cleanup; the native helper
also records its own endpoint observations. Unknown observations stay unknown.
Endpoint snapshots do not establish uninterrupted power stability or qualify a
performance comparison.

This screen does not compile candidate application code, run Clippy, run complete
tests, audit dependencies, benchmark inference or qualify models. Foundation and
the other owning CI lanes retain those verdicts. Local hooks are bypassable by
an owner and do not enforce remote repository policy.

## Hosted validation helpers

The Foundation and source-check workflows build helpers from the checked-out
revision. `prism-ci-policy` selects affected checks and verifies their aggregate
results. `prism-foundation-shards` binds correctness coverage to Cargo's exact
test-unit graph. `prism-ci-command` records child status and named Rust test
receipts, retaining nonblank failure output for diagnosis.

`prism-release-check` verifies the release versions and the Windows executable
headers and imports. The `source-package`, `inference-efficiency` and
`runtime-regression` features select the respective hosted helpers and their
dependencies. The push checker uses its default dependency set.

Prism's source-check workflow audits the complete `Cargo.lock` against a fresh
RustSec database. Vulnerabilities and yanked entries fail the selected audit job.
The audit reports upstream maintenance notices for review.
