#!/usr/bin/env bash
# Subtask 3 training questions + the 25 smaller databases (3.4 GB, 330 of 339 questions).
# Don't use IBM's `make download`: it fetches about 35 GB.
# The other three, for the last 9 questions, are 11.2 GB more:
#   bash scripts/download_data.sh bike_share_1 codebase_comments coinmarketcap
set -euo pipefail
cd "$(dirname "$0")/.."
REVISION=563d9cd0ab9de07bea48e38d590e1f5a1c200c53   # dataset version of 8 Dec 2026
domains=("$@")
if [ ${#domains[@]} -eq 0 ]; then
  domains=(authors beer_factory book_publishing_company books cars citeseer college_completion
    computer_student disney european_football_1 genes hockey ice_hockey_draft image_and_language
    law_episode mondial_geo music_tracker olympics restaurant soccer_2016 student_loan trains
    university world world_development_indicators)
fi
include=(--include "train/capability_3_multihop_reasoning/*")
for d in "${domains[@]}"; do include+=(--include "databases/$d/*"); done
.venv/bin/hf download ibm-research/VAKRA --repo-type dataset --revision "$REVISION" "${include[@]}" --local-dir data
