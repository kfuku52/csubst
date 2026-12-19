---
name: optimize-github-actions
description: Review or improve GitHub Actions workflows, CI coverage and runner usage.
---

# GitHub Actions

Map the relevant events, required checks, runner needs, permissions and downstream
consumers. For a review, identify concrete risks or waste. For edits, preserve
required coverage and release behavior while addressing the requested change.

Consider overlapping push and PR runs, superseded jobs, path filters, platform
coverage, job isolation and artifact consumers where they affect the goal.
Cancel work only when safe. Never run untrusted PR code on a self-hosted runner.
Limit credentials to the steps that use them and preserve write gates unless
a policy change is explicitly authorized.

Validate syntax and exercise or inspect the parsed event conditions, including
events that must skip writes. Correct discrepancies and check again. Report
coverage, any runner savings, evidence and conditions still awaiting a live run.
