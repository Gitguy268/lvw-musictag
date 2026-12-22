# Progress

## 2026-12-16, setup

- HOUSE-RULES.md (/Volumes/SDrive/ml-lab/prompts/) does not exist. Following the sibling ml-lab projects instead:
  everything on SDrive, train on the M4, PROGRESS.md, open-source checklist files, publish with honest scores.
- Servers on 2026-12-16: FMA (os.unil.ch) 503, MTG-Jamendo CDN + essentia.upf.edu 503, Beatport previews 404,
  Zenodo 403. Working: files.freemusicarchive.org (full FMA tracks), cp.jku.at GiantSteps backup, HF mirrors.
- Licences:
  - FMA audio: kept only tracks whose `license_url` is creativecommons.org/licenses/by/* or publicdomain/zero/*
    (7,282 tracks, 30 s to 15 min, ~499 h). Dropped SA, ND, NC, PD mark and "Sound Recording Common Law".
  - FMA metadata (genres, credits): CC BY 4.0.
  - MTG-Jamendo: metadata CC BY-NC-SA 4.0 and the dataset as a whole is non-commercial research only
    (README). Evaluation only: no MTG audio or labels in training, prompt choice on validation, test touched once.
    Audio from the rkstgr/mtg-jamendo HF mirror (its Apache-2.0 card is wrong; upstream terms apply).
  - GiantSteps tempo/key annotations CC BY-SA 4.0, audio Beatport previews: evaluation only, never redistributed.
- Gate definitions fixed before seeing any numbers:
  - Tempo: GiantSteps tempo, annotations_v2 (Schreiber & Müller 2018 corrections) for the gate; v1 also reported.
    Acc1 = within 4% of the reference. Baseline: librosa.beat.beat_track defaults on librosa.load defaults.
  - Key: GiantSteps key (604), MIREX weighted score (1 / 0.5 fifth / 0.3 relative / 0.2 parallel).
  - Mood: MTG-Jamendo moodtheme split-0 test, macro ROC-AUC over the 56 tags.

## 2026-12-16 afternoon: app integrations (stopped at the usage limit)

Done (tested with a random-weight checkpoint, not trained yet):
- `export.py`: ONNX (checked against PyTorch), safetensors, float16 BN-folded `lvw-musictag.bin` for Go, labels.json.
- `js/musictag.ts`: shared browser module (front end matches features.py to 1e-6, crops, decode, fetchVerified, createSession, beatGrid). `node js/parity.test.mjs <onnx>` passes (ORT-web vs PyTorch 5e-5). Pure-JS forward was 5 s/song: dropped.
- `scripts/js_fixture.py [ckpt]` writes tests/parity/ (deterministic signal). Rerun with the trained ckpt and copy expected.json + .bin into needle.
- needle: scratchpad clone, branch `musictag` (uncommitted): musictag/ pure-Go port (parity test passes, ~0.7 s/file), `needle analyze`, analysis table, `list --mood/--key/--bpm`. Embedded .bin is RANDOM: replace before pushing.
- vinyl-shelf: branch `musictag`, 3 local commits (music-metadata 13 typecheck fix for broken main, feature, module tweak). Unit tests 27/27. MODEL_SHA256 placeholder `@MODEL_SHA256@` must be set after HF upload. e2e test with routed model still to write.
- bumva: branch `beat-snap`, 1 local commit; uses transformers.js's own onnxruntime-web (1.31.0-dev, pinned explicitly) so no second wasm. Same MODEL_SHA256 placeholder.
- Scratch clones live in /private/tmp/claude-501/s/506899229978/scratchpad/{needle,vinyl-shelf,bumva}: they may be wiped by a reboot. Nothing pushed.

Background (my processes; check `logs/`):
- prep chain fma (task b6l7uvovj) ~2,140/7,144; gs-mtg-key prep ~1,270/1,486.
- CLAP2-large MTG validation restarted with seeked crop decoding (`logs/clap-mtg-val.log`).
- MTG test-split student crops cache (`logs/mtg-test-crops.log`, data/mtg-eval/*.npy) for a fast mood gate.

Next: CLAP val result → `clap.py crops fma` → synth 12000 + probe_key (stop rule) → train.py pack/run (set mood_mu/sd) → evaluate gates once → export → set hashes in the 3 apps → PRs, GitHub repo, HF card with data-licence table, memory note.

## 2026-12-16 evening
- HOUSE-RULES.md arrived (pasted by the user). Plan sent for the one-time OK; waiting before training.
- Prep finished: FMA 7,144 tracks (2 rejected), GS MTG key 1,486, GS tempo 664, GS key 604.
- CLAP2-large zero-shot mood/theme on MTG validation (n=3,802, 56 tags): macro ROC-AUC 0.7025 (worst uplifting 0.48, best trailer 0.96). Below the 0.75 gate.
- MTG test-split student crops cached: 4,231 tracks in data/mtg-eval/.
- FMA CC BY metadata as permissive mood labels: 221 of 7,282 tracks carry an MTG mood word in their tags; echonest valence/energy covers 342. Too few to train on.

## 2026-12-16 21:50, plan OK
- The user OK'd the plan and chose option 1: per-tag caption choice on the MTG-Jamendo validation split
  (`clap.py prompts validation` -> data/prompts.json; 9 candidate caption sets per tag). Test split scored once.
- The user asked to start the heavy work (CLAP crops, synth, training) only after lvw-decrackle and lvw-coversr
  have finished. Waiting for both: signal = Gitguy268/lvw-decrackle and Gitguy268/lvw-coversr exist on GitHub
  and no process runs from either folder.
- Done meanwhile (no compute): git repo (core.fileMode false), run.sh stages data/baseline/train/eval/export/publish,
  scripts/fetch_gs.sh, evaluate.py renamed eval.py, clap.py `prompts` command and cached MTG embeddings.
- 2026-12-17 ~09:00: paused at the user's request; the watcher is stopped. Resume only when the user says so.

## 2026-12-17, resumed: ready for the owner's own run (no publishing)
- The owner resumed the project and asked for commands to train and export locally. Nothing is to be
  published automatically: the `publish` stage is removed from run.sh, no HF upload, no GitHub repo, no app PRs.
  Results stay on SDrive (runs/, artifacts/, $OUT). This overrides house-rules steps 7-8 for now.
- LvW-DeCrackle and LvW-CoverSR are both published (2026-12-17); no process runs from either folder.
- export.py now writes ONNX fp32 / fp16 / int8 (static QDQ, calibrated on 64 FMA training crops), OpenVINO IR
  (fp16 weights), MLX (mlx_musictag.py + safetensors), GGUF (weights container: llama.cpp has no graph for this
  CNN; read with mlx_musictag.load_gguf), safetensors and the Go .bin, and checks each against PyTorch on 16 real
  FMA crops -> $OUT/parity.json. CoreML / TFLite not made (no target app uses them).
- train.py: mood_mu / mood_sd now set from the training tracks' CLAP2 crop embeddings (were left at 0/1);
  synthetic clips are required (it used to skip them silently); float64 batches broke MPS (fixed);
  validation split is never empty.
- run.sh: `all` = data baseline train eval export; train re-packs only when clap.jsonl is newer than index.json;
  synth only re-made when it holds fewer than 12000 clips; fetch_gs.sh no longer re-downloads GiantSteps audio.
- Smoke chain (deleted afterwards, test sets not scored): CLAP2 crops 0.53 tracks/s (87 tracks kept, real work);
  synth 200 clips in 3.6 s; 200 training steps on 87 tracks in 52 s (0.26 s/step), peak memory 4.4 GB;
  export of that checkpoint: fp32 ONNX, MLX and GGUF match PyTorch to 1e-5; fp16 ONNX and OpenVINO agree on
  BPM (±4%) and key on 16/16 crops; int8 on 15/16; onnxruntime-web runs all three ONNX files (93-122 ms per song).
- Estimated full run (from the rates above): CLAP crops ~3.7 h, MTG caption choice ~1 h (not measured),
  30000 steps ~2.2 h, plus pack, teacher labels and baselines.
- `clap.py prompts validation` + `clap.py mtg validation` tested on a 200-track copy in the scratchpad
  (3.3 min, so ~1 h for 3,802; nothing written under data/). Every tag has >= 23 positives in the full split.
- Handed over 2026-12-17: the owner runs `caffeinate -i bash run.sh all 2>&1 | tee logs/all.log`.

## 2026-12-17, training complete on SDrive

- Finished all 30,000 steps (91 min in the training loop, batch 64). Used 6,512 training tracks, 630 validation tracks split by artist, and 12,000 synthetic clips. Two workers shared the original 79,113 FP16 crop targets. Checked 256 samples against the original loader in FP32.
- All 15 validation records are in runs/main/log.jsonl. Best score 3.4451 at step 22,000 (runs/main/best.pt), final checkpoint runs/main/last.pt. Both loaded with finite weights.
- See artifacts/gates.json for the corrected results. The initial evaluation in logs/all.log matched annotation versions against track IDs and skipped tempo. Fixed eval.py and scored tempo only. GiantSteps v2 Acc1 was 69.13% on 664 tracks (librosa 36.30%). Key MIREX was 0.6510 on 604. Mood macro ROC-AUC was 0.7065 on 4,231 test tracks, below the 0.75 target. Key and mood were scored once.
- Verified artifacts/export/model.safetensors exactly matches best.pt. All six format checks on 16 crops and the JS parity test passed (artifacts/export/parity.json and logs/export-verified.log). For OpenVINO on this Mac, set INFERENCE_PRECISION_HINT=f32 with the compressed FP16 weights. Default FP16 computation gave invalid embeddings. No publishing.
- Gate: **FAIL**. Tempo passes (0.691, needed librosa + 10 points = 0.463); key misses (0.651, needed 0.70); mood misses
  (0.706, needed 0.75). Model size 9.25 MB passes (limit 10 MB). Speed in a real browser not measured.
- clap.py now takes a song's length from prep.jsonl: 13 FMA files have wrong lengths in their headers, and one (61480)
  stopped the run. prefetch() holds at most 8 songs in memory.

## 2026-12-18, published on request

HF Lucasgitguy-co/LvW-MusicTag (Apache-2.0, gate FAILED on the card), GitHub Gitguy268/lvw-musictag. CREDITS.csv credits the 7,282 FMA training songs. js/musictag.ts now has the real MODEL_SHA256 (e0ba4f36...). App branches (needle, vinyl-shelf, bumva) not pushed.

## 2026-12-22, key retrain (rule written before training)

Dev probe (GiantSteps MTG key, n=1,159, MIREX): released model 0.620 with the 4 gate crops. With 16 crops plus
transposed copies its most confident 50% scores 0.756; the DSP key teacher scored 0.648 on the 30% it labelled.
So the released model relabels the FMA songs (`train.py relabel`, most confident 50% -> data/fma/labels_key2.json)
and only the key branch (k2d, key) is trained again from runs/main/best.pt (`train.py key key2`, 10,000 steps).
Everything else is frozen, so tempo, mood, genre and embedding must stay bit-identical.
Rule: final step only, no checkpoint picking. Publish only if dev MIREX (same 4 crops) beats 0.620 and the paired
bootstrap 95% interval of the difference is above 0. Then the key test set is scored once (its second use, to be
said on the card). Otherwise nothing is published.

Result: relabelling kept 3,571 of 7,142 songs (confidence cut 0.45). 10,000 steps in 6 minutes. Dev MIREX 0.6204 -> 0.6565,
paired bootstrap 95% interval +0.0192 to +0.0536: **PASS**. Key test set, scored once for v2: 0.6510 -> 0.6863, still under
the 0.70 gate. Tempo, mood, genre and embedding are bit-identical in the FP32 ONNX (20 dev tracks). Export in
artifacts/export-key2, parity passed for all formats. Published on HF as v2 (v1 kept under the tag `v1`).
Rebuild: `bash run.sh key`, then `CKPT=runs/key2/best.pt OUT=artifacts/export-key2 bash run.sh export`.
