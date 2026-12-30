#!/bin/sh
# Writes the literate sources as markdown pages (bin/show.jl --md) and pushes them to the branch
# docs of origin, where GitHub displays them; main keeps only the code. Run after a push to main.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$root"
julia bin/show.jl --md "$tmp" src cases
cd "$tmp"
git init -q -b docs
git add -A
git commit -qm "pages of $(git -C "$root" rev-parse --short HEAD)"
git push -qf "$(git -C "$root" remote get-url origin)" docs
echo "pages pushed to the branch docs"
