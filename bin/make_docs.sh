#!/bin/sh
# Remakes docs/: the literate sources as markdown pages (bin/show.jl --md), which GitHub displays.
# Run after changing the sources and commit docs/ with them.
set -e
cd "$(dirname "$0")/.."
julia=${JULIA:-$(command -v julia || echo "$HOME/.juliaup/bin/julia")}
rm -rf docs
"$julia" bin/show.jl --md docs src examples
echo "docs/ remade"
