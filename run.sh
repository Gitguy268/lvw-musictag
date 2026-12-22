#!/bin/bash
# bash run.sh <stage>   stages: data baseline train key eval export, or all (= every stage in order; each can be re-run)
# Nothing here uploads anything: results stay in runs/ and $OUT (default artifacts/export) on this drive.
set -euo pipefail; cd "$(dirname "$0")"; source env.sh; mkdir -p logs artifacts runs
OUT="${OUT:-artifacts/export}"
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
  python -c "import json,sys; sys.exit(len(json.load(open('data/synth/labels.json'))) < 12000)" 2>/dev/null || python synth.py 12000 ;;
baseline)  # gate baselines and teacher scores, before any training
  python eval_librosa.py; python gs.py
  python labels.py tempo-eval gs-tempo; python labels.py key-eval gs-key; python labels.py key-eval gs-mtg-key
  python clap.py mtg validation ;;
train)  # re-pack (and re-label) only when the CLAP crop set changed since the last pack
  [ data/fma/index.json -nt data/fma/clap.jsonl ] || { rm -f data/fma/labels.json; python train.py pack; }
  /usr/bin/time -l python -u train.py run main 2> >(tee logs/train-time.txt >&2) ;;
key)  # v2: relabel keys with the v1 model, retrain only the key branch, compare on the dev set
  python -u train.py relabel; python -u train.py key key2; python scripts/key_dev.py runs/main/best.pt runs/key2/best.pt ;;
eval) python eval.py "${CKPT:-runs/main/best.pt}" gates ;;
export)  # ONNX fp32/fp16/int8, OpenVINO, MLX, GGUF, safetensors, Go .bin; parity report in $OUT/parity.json
  python export.py "${CKPT:-runs/main/best.pt}" "$OUT"
  python scripts/js_fixture.py "${CKPT:-runs/main/best.pt}" && node js/parity.test.mjs "$OUT/lvw-musictag.onnx" ;;
all) for s in data baseline train eval export; do echo "== $s $(date)"; bash "$0" $s; done ;;
*) sed -n 2p "$0"; exit 1 ;;
esac
