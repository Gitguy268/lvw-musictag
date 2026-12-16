#!/bin/bash
# Full-length FMA tracks from data/fma_manifest.jsonl (CC BY / CC0 only), 8 at a time, resumable.
cd "$(dirname "$0")/.."; source env.sh; mkdir -p raw/fma-audio
python -c "import json;[print(r['id'], r['file']) for r in map(json.loads, open('data/fma_manifest.jsonl'))]" |
  xargs -P 8 -n 2 sh -c 'o=raw/fma-audio/$0.mp3; [ -s "$o" ] && exit 0
    if curl -sfL --retry 3 -m 300 -o "$o.part" "https://files.freemusicarchive.org/storage-freemusicarchive-org/$1" && [ -s "$o.part" ]; then mv "$o.part" "$o"; else rm -f "$o.part"; echo "fail $0"; fi'
