#!/usr/bin/env bash
set -euo pipefail

cd dist
shopt -s nullglob
archives=(tintero-"$TAG"-*.tar.gz tintero-"$TAG"-*.zip)
(( ${#archives[@]} > 0 ))
sha256sum --check SHA256SUMS.txt
mv SHA256SUMS.txt "$TAG-SHA256SUMS.txt"
files=("${archives[@]}" "$TAG-SHA256SUMS.txt")
notes="Experimental build of $GITHUB_SHA. For stable releases use https://github.com/$GH_REPO/releases/latest."
options=(--title "Nightly (${GITHUB_SHA:0:12})" --notes "$notes" --prerelease --latest=false)

if ! gh release view nightly --json id >/dev/null; then
  gh release create nightly --target "$GITHUB_SHA" "${options[@]}" "${files[@]}"
  exit 0
fi

# Keep the previous downloads available until all new files have uploaded.
old=$(gh release view nightly --json assets --jq '.assets[].name')
gh release upload nightly --clobber "${files[@]}"
gh release edit nightly "${options[@]}"
gh api --method PATCH "repos/$GH_REPO/git/refs/tags/nightly" -f sha="$GITHUB_SHA" -F force=true
while IFS= read -r name; do
  case "$name" in
    *"$TAG"-*) continue ;;
    tintero-nightly-*|nightly-*-SHA256SUMS.txt) gh release delete-asset nightly "$name" --yes ;;
  esac
done <<< "$old"
