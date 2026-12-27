#!/bin/sh
# Builds paper.pdf from paper.html. Needs matplotlib and Chromium.
cd "$(dirname "$0")" || exit 1
python3 figures.py > /dev/null || exit 1
profile=$(mktemp -d)
chromium --headless=new --disable-gpu --user-data-dir="$profile" --no-pdf-header-footer \
  --print-to-pdf="$PWD/paper.pdf" "file://$PWD/paper.html"
rm -rf "$profile"
