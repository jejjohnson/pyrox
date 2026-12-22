# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Package rules load on demand.** Each `packages/<package>/CLAUDE.md`
  imports that package's `AGENTS.md`, so its layout, extension points and
  tests are in context whenever you work on files there.
- **Subagents** (`.claude/agents/`), all read-only; `pyrox-review` uses the
  first two. Run them on any diff that adds code, once, before the pull request:
  - `reuse-reviewer`: does the diff re-implement something in
    `docs/capabilities.md` (the packages, gaussx, kernellib, geonnax)?
  - `model-reviewer`: sites outside the bridge, scope collisions, rebuilt
    `Parameterized` modules, kernels resampled within a call, traced
    control flow, dtypes, keys.
  - `xtreme-distribution-reviewer`, for pyrox-xtreme: the ξ → 0 limit, tail
    cancellation, supports, the NumPyro contract, NaN gradients, compensators,
    float32.
- **GitHub.** When the `gh` CLI is unavailable, use the GitHub MCP tools for
  the same operations (PRs, issues, review threads, check runs).
