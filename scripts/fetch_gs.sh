#!/bin/bash
# GiantSteps tempo + key (test) and GiantSteps MTG key (dev): annotations from GitHub, audio from the JKU backup.
# Evaluation only. The audio is Beatport previews and is never redistributed.
set -eu; cd "$(dirname "$0")/../raw"
for r in tempo key mtg-key; do [ -d gs-$r ] || git clone -q --depth 1 https://github.com/GiantSteps/giantsteps-$r-dataset.git gs-$r; done
(cd gs-tempo && bash audio_dl.sh); (cd gs-key && bash audio_dl.sh)
mkdir -p gs-mtg-key/audio
ls gs-mtg-key/md5 | sed 's/md5$/mp3/' | xargs -P 6 -I{} sh -c '[ -s gs-mtg-key/audio/{} ] || curl -sf -m 120 -o gs-mtg-key/audio/{} "https://www.cp.jku.at/datasets/giantsteps/mtg_key_backup/{}" || echo fail {}'
