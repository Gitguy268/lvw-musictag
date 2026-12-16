#!/bin/bash
# bash run.sh <stage>   stages: data baseline train eval export publish (each can be re-run; most resume)
set -euo pipefail; cd "$(dirname "$0")"; source env.sh; mkdir -p logs artifacts runs
lists() {
  for s in gs-tempo gs-key gs-mtg-key fma; do d=raw/$s/audio; [ $s = fma ] && d=raw/fma-audio
    ls $d/*.mp3 | awk '{n=$0; sub(".*/","",n); sub(".mp3$","",n); print n"\t"$0}' > data/lists/$s.tsv; done; }
case "${1:-}" in
data)  # downloads, spectrograms + DSP features, teacher labels, CLAP2 crop embeddings, synthetic clips
  for f in tracks raw_tracks genres echonest; do [ -s raw/fma/metadata/$f.csv ] ||
    hf download philgzl/fma-medium metadata/$f.csv --repo-type dataset --local-dir raw/fma >/dev/null; done
  python scripts/fma_manifest.py; bash scripts/fetch_fma.sh; bash scripts/fetch_gs.sh; bash scripts/fetch_mtg_eval.sh
  mkdir -p data/lists; lists
  for s in gs-tempo gs-key gs-mtg-key fma; do JOBS=6 python -u prep.py $s data/lists/$s.tsv; done
  python clap.py prompts validation   # per-tag caption choice on MTG validation (eval-only data, user decision 2026-12-16)
  python clap.py crops fma
  python synth.py 12000 ;;
baseline)  # gate baselines and teacher scores, before any training
  python eval_librosa.py; python gs.py
  python labels.py tempo-eval gs-tempo; python labels.py key-eval gs-key; python labels.py key-eval gs-mtg-key
  python clap.py mtg validation ;;
train)
  python train.py pack
  /usr/bin/time -l python -u train.py run main 2> logs/train-time.txt ;;
eval) python eval.py runs/main/best.pt gates ;;
export)
  python export.py runs/main/best.pt artifacts/export
  python scripts/js_fixture.py runs/main/best.pt && node js/parity.test.mjs artifacts/export/lvw-musictag.onnx ;;
publish) python scripts/publish.py ;;
*) sed -n 2p "$0"; exit 1 ;;
esac
