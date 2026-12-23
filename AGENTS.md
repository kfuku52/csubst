<!-- BEGIN KF AGENT POLICY: source=https://github.com/kfuku52/kf-agent-policy; version=15; sha256=5b1ab97e403fd5da6de89933816e78c124a0d6d6cfc52d395f8639cf4d33824d -->
# Common agent policy

Repository-specific instructions refine or override these defaults.

## Goal and deliverables

Identify the requested outcome, deliverables and observable acceptance criteria.
Use relevant examples and contracts to choose a check that could fail. For a review,
investigation or plan, deliver that analysis. For implementation, keep working
through verification within the authorized scope. Resolve routine choices
without asking for approval of intermediate steps.

## Execution and verification

- Choose the simplest approach that meets the criteria. For long work, check
  progress against them and resume unfinished items after interruptions.
- Exercise affected behavior in the actual target. Use the repository's checks
  for the change and phase. On failure, diagnose the cause, correct it within
  scope and rerun affected checks. Change approach if progress stalls. Never
  weaken checks or hide errors to get a pass.
- If a decision, permission or dependency blocks one part, finish independent
  work. Verify the outcome of an uncertain external write before retrying.
  Stop at verified completion, an explicit limit or a concrete blocker
  with no authorized way forward.
- Finish by checking each deliverable and reviewing the diff. Report results,
  evidence and any unmet criteria, including skipped checks and blockers.

## Document editing

In Word and similar editors, use the application's default user name for new
tracked changes and comments, with configured initials as-is where supported,
unless explicitly directed otherwise. Never guess missing values or use the
assistant's name as a fallback. Preserve attribution for the original creator
and existing reviewers. Verify attribution in the saved document.

## Repository constraints

- Inspect the worktree and preserve unrelated edits. Keep the task branch or
  use the default branch for new work unless directed otherwise.
- Preserve public APIs, formats and saved data unless a breaking change is
  authorized. Update affected consumers, tests and docs together.
- Validate at trust boundaries and after relevant mutation. Reuse internal
  guarantees. Add runtime checks for concrete failure modes or requirements.
  Keep one-off audits out of normal runs.
- Require demonstrated incompatibility for library pins or upper bounds.
  Keep reproducibility locks separate.

Use the matching skill in `.agents/skills/` for the work in scope.

| Work | Skill | Acceptance |
| --- | --- | --- |
| GitHub push or release | `prepare-github-push` | Version bumped for push, protections and scope preserved |
| Software performance | `benchmark-performance` | Comparable measurements and equivalent results |
| GitHub Actions | `optimize-github-actions` | Required coverage retained, no untrusted PR code on self-hosted runners |
<!-- END KF AGENT POLICY -->

# CSUBST working guide

- See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and [TESTING.md](TESTING.md#choosing-checks)
  for check selection. Consult [README](README.md) for public behavior and
  [architecture](docs/ARCHITECTURE.md) for module boundaries.
- CLI parsing/dispatch starts in `csubst/cli.py`; command orchestration is in
  `main_*`. Parameter validation starts in `param.py`; numerical work is in
  `substitution*`, `omega*`, and the `scan_*` modules. Follow the architecture
  guide for context, I/O, and accelerator contracts.
- Run commands from the repository root in the selected development environment:
  `python -m pip install -e '.[dev]'`, `python -m csubst --help`,
  `make test-fast`, `make lint`, `make typecheck`. Use `make PYTHON=...` when
  needed. Full, native, fallback, and artifact lanes are in TESTING.md; a fast
  pass alone does not cover integration or numerical parity.
- Use `.agents/skills/verify-csubst-change/SKILL.md` when selecting and reporting
  verification for a code change. Use the existing push skill and
  [RELEASING.md](RELEASING.md) for publication.
- Preserve scientific defaults and reference values unless their change is
  explicitly intended. Joint endpoint posteriors and legacy marginal estimates
  are different estimators; consult [ENDPOINT_POSTERIORS.md](docs/ENDPOINT_POSTERIORS.md)
  and [SCAN_CTMC.md](docs/SCAN_CTMC.md) for supported models and rate assumptions.
  Read the relevant method document before changing null models, filtering,
  calibration, seeds, or thresholds. Do not relax tolerances or regenerate
  reference data merely to make a failing test pass.
- Preserve CLI aliases, output schemas/names, cache compatibility, and failure
  behavior; see [CLI_SAFETY.md](docs/CLI_SAFETY.md). Check input protection and
  manifest finalization when touching output code.
- Keep analysis runs in fresh temporary directories. Do not edit bundled
  `csubst/dataset/` fixtures, substitution matrices, vendored sources, or
  `.github/performance_baseline.tsv` as incidental cleanup. Generated C/binaries,
  `build/`, `dist/`, caches, and local environments are not source edits.
  Preserve existing research reports; new artifacts follow [reports/README.md](reports/README.md).
- Run `git diff --check`. Distinguish source tests, installed-wheel behavior and
  scientific calibration. Each claim needs its own evidence.
