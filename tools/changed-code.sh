#!/usr/bin/env bash
# Prints `code=false` when CI may skip the jobs that test code, else `code=true`.
#
#     EVENT=push BEFORE=<commit> GH_TOKEN=<token> tools/changed-code.sh
#
# They may be skipped when a pull request or a push to main changes only the files below, which
# no such job reads. Not on the list, because one does: the README, the book and the guides in
# docs/ (their snippets are tests), docs/evidence/ (gen_showcase draws charts from its tables)
# and CHANGELOG.md (check-semver.sh looks for its Migration section).
#
# Anything unclear counts as code.
set -euo pipefail
DOCS='^(docs/dev/|\.claude/|(AGENTS|CLAUDE|CONTRIBUTING)\.md$)'

docs_only() {
  local base passed files
  case "${EVENT:-}" in
    # Checked out as the merge commit: HEAD^1 is the base.
    pull_request) base=HEAD^1 ;;
    push)
      # The commit before the push must have passed. A push cancels the run before it, and
      # the code of that run would otherwise never be tested on main.
      base=${BEFORE:-}
      [[ $base =~ ^[0-9a-f]{40}$ ]] || return 1
      passed=$(gh run list --workflow ci.yml --branch main --event push --commit "$base" \
        --status success --limit 1 --json databaseId --jq length) || return 1
      [ "$passed" = 1 ] || return 1
      git fetch --quiet --depth=1 origin "$base" || return 1
      ;;
    *) return 1 ;;
  esac
  files=$(git diff --name-only --no-renames "$base" HEAD) || return 1
  echo "$files" >&2
  [ -n "$files" ] && ! grep -qvE "$DOCS" <<<"$files"
}

if docs_only; then echo "code=false"; else echo "code=true"; fi
