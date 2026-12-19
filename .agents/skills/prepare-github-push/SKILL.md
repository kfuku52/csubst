---
name: prepare-github-push
description: Prepare or execute a requested GitHub push or release, including versioning and delivery checks.
---

# Prepare a GitHub push

## Delivery scope

Verify the worktree, upstream, destination and outgoing commits. Keep the task
branch unless directed otherwise. Use the default branch for new work. A request
to prepare stops at a verified candidate. Publish only the requested commits
and refs. Tags, releases and pull requests require their own authorization.

## Acceptance before publication

- Refresh the destination and record its pre-push SHA for all base comparisons,
  including after the tracking ref advances.
- Apply the repository's version scheme for a GitHub push. Use the relevant
  artifact version, or Semantic Versioning if no scheme exists. Local-only
  commits need no bump. Follow repository requirements for metadata and changelogs.
- Run required delivery checks on the final candidate. Diagnose failures, repair
  in scope and recheck. Hold publication while a required check or prerequisite
  is unresolved. Review the diff and outgoing history for unintended files,
  unrelated edits and credentials.
- Honor direct-push exceptions only for their stated actor and scope. Do not
  force, alter protection or invent a branch or PR to bypass rejection.

## Result

For an authorized push, compare the remote ref with the intended commit.
Inspect remote state before retrying an interrupted write. Report destination,
base, version, verified commit, checks and unresolved items. Distinguish local
checks from CI and downstream deployment.
