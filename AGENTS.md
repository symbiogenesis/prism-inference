# Local delivery workflow

Keep the primary checkout on `main`. An owner request to deploy a new version
authorizes Runner's `scripts/release/Invoke-CoordinatedRelease.ps1` to push the
reviewed release commit to `main` and its matching version tag to GitHub.
The owner handles all other pushes from this clone.

The tracked local push guard must remain enabled with `core.hooksPath = .githooks`.
Every outgoing branch/tag tip must pass its immutable-source checks; missing
prerequisites or failed checks block the push. Do not bypass or disable the hook.
See [local source sanity](docs/build-and-validation.md#local-source-sanity).
A passing local screen does not authorize a push or establish a CI verdict.
Do not create Prism pull requests as the routine delivery workflow. Each agent
must use its own individual Git worktree(s), including workers in a parallel
fan-out, and place each logical change in its own individual commit as soon as
it is ready. At the end of the session, review and integrate all worktrees back
into local `main`, then retire the worktrees and their branches so completed
work and temporary branches are not left behind.

# CI ownership and completion

Account for CI started by a push. When a release depends on those checks, use
the existing runs and confirm their verdicts for the exact pushed commit.

The owner handles CI, including Host CI and Guest CI dispatch, monitoring and
verdicts, except for the Foundation release-bundle operation below.
Other CI needs the owner's explicit direction. Fan-out scripts complete locally
without pushing, dispatching, querying, polling or waiting for CI. Record local
checks and pending CI acceptance accurately; pending CI does not block local
completion.

Agents may dispatch, monitor, download and verify artifacts from, and cancel a
Foundation run needed to produce a release bundle. Hosted release builds use
GitHub's own execution cap, without a repository-imposed build timeout or local
aggregate wall-clock cancellation deadline. Prefer a dedicated bundle-only lane;
its result does not qualify the complete Foundation suite. Cancel invalid-source,
failed or otherwise infeasible work when identified; elapsed local wall time alone
does not require cancellation. Retain unsuccessful attempts and their actual
outcomes without treating them as successful builds or extending closed diagnostic
trials. Existing owner-device, model and diagnostic execution budgets and power
observations remain unchanged. This exception does not authorize Git pushes or
other CI workflows.

# Owner-device execution budgets

Owner-device diagnostics, model qualification and benchmarks default to five
minutes total, preferably less. A dedicated, predeclared workload may use the
smallest justified longer allowance, up to fifteen minutes total. Record its
fixed work, conservative time estimate and reason before starting; fifteen
minutes is a ceiling, not a target. Charge setup, intake, loading, every comparison
arm, power observations, cleanup and evidence retention to one original clock.
Existing narrower capture, helper and workflow limits remain effective until
explicitly extended. Stop early on completion or a known no-go. Do not restart
clocks, retry a failed trial or divide a long matrix into repeated owner runs.
Historical trial deadlines stay closed. Full suites and benchmarks run only in
CI; hosted cloud CI retains its own workflow limits.

Runner's explicit 5/10/15-minute native-runtime acceptance option does not extend
Prism's numerical/accelerator captures or existing external owner helpers.

# Cross-target lint checks

For cfg-sensitive Rust changes or compiler/lint configuration changes, identify
the affected native and fallback branches before local delivery. Select each
changed helper package explicitly with pinned Release Clippy, `--all-targets`
and `-D warnings`; a dependency build does not lint the helper's test targets.
Include an applicable non-ARM target when changing NEON dispatch or stubs.
Use the [focused check recipes](docs/build-and-validation.md#focused-checks-before-local-delivery)
within the existing aggregate owner-device budget. Record unavailable targets
and pending hosted coverage accurately; never widen local work to a full suite
or restart a closed validation allowance.
