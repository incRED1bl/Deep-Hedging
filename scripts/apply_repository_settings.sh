#!/usr/bin/env bash
# AI assistance: OpenAI Codex. Apply the reviewed settings with an owner account.
set -euo pipefail

repo='repos/incRED1bl/Deep-Hedging-and-Market-Stability-Neural-vs.-Classical-Option-Hedging-in-an-Agent-Based-Market'
ruleset="$repo/rulesets/28249578"
workflow="$repo/actions/workflows/rust-checks.yml"

gh api "$repo/contents/.github/workflows/rust-checks.yml?ref=main" --silent
gh api "$workflow" | jq -e '.state == "active"' >/dev/null
run=$(gh api "$workflow/runs?event=push&branch=main&status=success&per_page=1" \
  | jq -er '.workflow_runs[0].id')
check=$(gh api "$repo/actions/runs/$run/jobs" \
  | jq -er '.jobs[] | select(.name == "rust-checks" and .conclusion == "success") | .check_run_url')
gh api "$check" | jq -e '.app.slug == "github-actions" and .app.id == 15368' >/dev/null

pulls=$(gh api --paginate --slurp "$repo/pulls?state=open&per_page=100" \
  | jq -r '.[][] | [.number, .head.sha] | @tsv')
while IFS=$'\t' read -r number sha; do
  [[ -z "$number" ]] && continue
  gh api "$repo/commits/$sha/check-runs?check_name=rust-checks" \
    | jq -e 'any(.check_runs[]; .app.id == 15368)' >/dev/null \
    || { echo "PR #$number: rust-checks from GitHub Actions has not reported yet" >&2; exit 1; }
done <<< "$pulls"

current=$(gh api "$ruleset")
gate='{"context":"rust-checks","integration_id":15368}'
payload=$(jq -ec --argjson gate "$gate" '
  select(.target == "branch" and .enforcement == "active" and .bypass_actors == []
    and .conditions.ref_name == {"include":["refs/heads/main"],"exclude":[]})
  | {name,target,enforcement,bypass_actors,conditions,rules}
  | (.rules[] | select(.type == "required_status_checks"
      and .parameters.strict_required_status_checks_policy)
    | .parameters.required_status_checks) |= (
      if any(.[]; .context == $gate.context and .integration_id != $gate.integration_id)
      then error("rust-checks has a different source")
      elif index($gate) then . else . + [$gate] end
    )
  | select(any(.rules[]; .type == "required_status_checks"
      and .parameters.strict_required_status_checks_policy
      and (.parameters.required_status_checks | index($gate)) != null))
' <<< "$current")
if ! jq -e --argjson gate "$gate" 'any(.rules[]; .type == "required_status_checks"
  and (.parameters.required_status_checks | index($gate)) != null)' <<< "$current" >/dev/null; then
  gh api --method PUT "$ruleset" --input - --silent <<< "$payload"
fi
gh api "$repo/rules/branches/main" --jq '.[] | select(.type == "required_status_checks").parameters'

gh repo edit "${repo#repos/}" \
  --description "A Rust agent-based market and Python experiments for comparing neural and classical option hedging." \
  --add-topic agent-based-modeling --add-topic deep-hedging --add-topic quantitative-finance \
  --add-topic rust --add-topic python
gh repo view "${repo#repos/}" --json description,repositoryTopics
