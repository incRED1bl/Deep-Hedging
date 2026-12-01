# Repository settings

The [Protect main ruleset](https://github.com/incRED1bl/Deep-Hedging-and-Market-Stability-Neural-vs.-Classical-Option-Hedging-in-an-Agent-Based-Market/rules/28249578) controls merges to `main`.
The [reviewed configuration](main-ruleset.json) lists the intended required checks.
Changing this file in a pull request does not update GitHub settings.

After review, the owner can apply the required Rust check, description and topics together:

```sh
bash scripts/apply_repository_settings.sh
```

The script checks the workflow on `main` and open pull requests, retains other rules and topics,
and reads the resulting settings back from GitHub. The individual changes are described below.

## Branch protection

On November 30, 2026, the GitHub API reported two required checks, `lint` and `test`.
The Rust workflow already [passed on main](https://github.com/incRED1bl/Deep-Hedging-and-Market-Stability-Neural-vs.-Classical-Option-Hedging-in-an-Agent-Based-Market/actions/runs/46420692009).
The intended third required check is `rust-checks` from GitHub Actions (app ID 15368).
It reports on every pull request, including documentation-only changes.

The owner can apply this change in **Settings → Rules → Rulesets → Protect main → Require status checks to pass**.
Add **rust-checks** from **GitHub Actions** alongside **lint** and **test**, then save.
This keeps the other rules and existing required checks intact. Verify the live list from the repository root:

```sh
gh api 'repos/{owner}/{repo}/rules/branches/main' \
  --jq '.[] | select(.type == "required_status_checks") | .parameters.required_status_checks[]'
```

All changes go through pull requests against an up-to-date base. The ruleset has no bypass actors.
It prevents force pushes and deletion of `main`, and requires linear history.
The repository permits squash merges and automatically deletes merged branches when possible.
Approval and conversation resolution are voluntary. New pushes dismiss earlier approvals.

## Repository description and topics

The owner can apply the English **About** text and add these topics from a local checkout:

```sh
gh repo edit --description "A Rust agent-based market and Python experiments for comparing neural and classical option hedging." \
  --add-topic agent-based-modeling --add-topic deep-hedging --add-topic quantitative-finance \
  --add-topic rust --add-topic python
gh repo view --json description,repositoryTopics
```

## Access and automation

The repository owner, @incRED1bl, administers the ruleset and repository metadata.
The collaborators @bani2016up, @Perf0rator4 and @Levonidor have write access.
[CODEOWNERS](../.github/CODEOWNERS) lists all four team members. The linked issue identifies the subject reviewer.
See the [contribution guide](../CONTRIBUTING.md) for review and merge conventions.

CI uses read-only repository contents, commit-pinned actions, and checkouts without persisted credentials.
The [research release workflow](research-release.md) requests contents write access only for submission tags.
