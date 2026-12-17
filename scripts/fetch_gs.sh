#!/bin/bash
# GiantSteps tempo + key (test) and GiantSteps MTG key (dev): annotations from GitHub, audio from the JKU backup.
# Evaluation only. The audio is Beatport previews and is never redistributed.
set -eu; cd "$(dirname "$0")/../raw"
for r in tempo key mtg-key; do [ -d gs-$r ] || git clone -q --depth 1 https://github.com/GiantSteps/giantsteps-$r-dataset.git gs-$r; done
# audio_dl.sh downloads every file again, so only run it while audio is missing
for r in tempo key; do [ "$(ls gs-$r/audio 2>/dev/null | wc -l)" -ge "$(ls gs-$r/md5 | wc -l)" ] || (cd gs-$r && bash audio_dl.sh); done
mkdir -p gs-mtg-key/audio
ls gs-mtg-key/md5 | sed 's/md5$/mp3/' | xargs -P 6 -I{} sh -c '[ -s gs-mtg-key/audio/{} ] || curl -sf -m 120 -o gs-mtg-key/audio/{} "https://www.cp.jku.at/datasets/giantsteps/mtg_key_backup/{}" || echo fail {}'
