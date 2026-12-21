#!/usr/bin/env bash
# Fetch the team's shared CER/WER evaluator (KHCWER) at a pinned commit, into third_party/ (git-ignored).
#   bash evaluation/setup_khcwer.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DIR=third_party/KHCWER
COMMIT=17e44f0
[ -d "$DIR/.git" ] || git clone https://github.com/keosaly/KHCWER "$DIR"
git -C "$DIR" checkout -q "$COMMIT"
echo "KHCWER at $(git -C "$DIR" rev-parse --short HEAD) in $DIR"
