#!/usr/bin/env bash
# Use only committed sources. Keep the new checkout and all original outputs.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
work=$(mktemp -d)
echo "Reproduction directory: $work"
git clone --local --no-hardlinks --no-checkout . "$work"
cd "$work"
git restore --source=HEAD --staged --worktree -- scripts config.yaml environment.yml .gitignore
test ! -e results && test ! -e data && test ! -e figures || exit 1
git rev-parse HEAD
export MPLBACKEND=Agg MPLCONFIGDIR="$work/.mpl"
conda run --no-capture-output -n advmi bash -ec '
for step in 00_load 01_preprocess 02_featurize 03_gp 04_bo 05_campaign 06_summary 07_analysis 08_verify; do
    echo "Running $step"
    python "scripts/$step.py"
done'
