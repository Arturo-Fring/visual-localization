#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
p=.lab/d435
sed -e 's@](../.lab/d435/@](@g' -e 's@](../scripts/@](../../scripts/@g' -E -e 's@\]\(([A-Z_]+\.md)\)@](../../docs/\1)@g' docs/D435.md |
pandoc --standalone --from=gfm --to=html5 --metadata lang=ru --metadata pagetitle="D435 · УИРС · 30 декабря 2026" --toc --toc-depth=2 --include-in-header=scripts/d435/style.html --output="$p/report.html"
