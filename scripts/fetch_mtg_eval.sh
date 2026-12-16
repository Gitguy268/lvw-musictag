#!/bin/bash
# MTG-Jamendo moodtheme split-0 validation+test audio, for evaluation only (dataset is non-commercial).
# Official CDN returned 503 on 2026-12-16, so this reads the rkstgr/mtg-jamendo HF mirror (opus, all tracks)
# and keeps only the ids we evaluate on. The mirror's Apache-2.0 card is wrong; upstream terms apply.
set -euo pipefail
cd "$(dirname "$0")/.."; source env.sh; export HF_XET_HIGH_PERFORMANCE=1
S=raw/mtg-jamendo/data/splits/split-0
OUT=raw/mtg-eval; mkdir -p "$OUT"
tail -n +2 -q $S/autotagging_moodtheme-test.tsv $S/autotagging_moodtheme-validation.tsv | awk -F'\t' 'NF>3{split($4,a,"/"); sub(".mp3","",a[2]); print a[2]".opus"}' | sort -u > "$OUT/want.txt"
one() {
  f=data/$1.tar; m="$OUT/.done-${1/\//-}"; [ -e "$m" ] && return 0
  hf download rkstgr/mtg-jamendo $f --repo-type dataset --local-dir raw/rkstgr >/dev/null 2>&1
  tar tf raw/rkstgr/$f | grep -Fxf "$OUT/want.txt" > "$m.list" || true
  [ -s "$m.list" ] && tar xf raw/rkstgr/$f -C "$OUT" -T "$m.list"
  rm -f raw/rkstgr/$f "$m.list"; touch "$m"; echo "$1 $(ls "$OUT" | grep -c opus)"
}
export -f one; export OUT
{ for i in $(seq 0 21); do echo val/$i; done; for i in $(seq 0 199); do echo train/$i; done; } | xargs -P 4 -I{} bash -c 'one {}'
