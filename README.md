<div align="center">

# LvW-MusicTag

Tempo, key, mood and genre for a whole song from one 9 MB model that runs on the CPU or in a browser.

[Model](https://huggingface.co/Lucasgitguy-co/LvW-MusicTag) · [Results](#results) · [Use it](#use-it) · [Training](#training) · [Limits](#limits)

![licence](https://img.shields.io/badge/licence-Apache--2.0-blue) ![params](https://img.shields.io/badge/params-2.26M-purple) ![onnx](https://img.shields.io/badge/ONNX-9.25%20MB-orange) ![ci](https://github.com/Gitguy268/lvw-musictag/actions/workflows/ci.yml/badge.svg)

</div>

One small CNN (2.26M parameters, 9.25 MB ONNX) that reads a song and gives its tempo, key, mood/theme tags and genre. It looks at four 10.24-second crops of a 16 kHz log-frequency spectrogram and averages them. Made for music apps that run it locally: a terminal player, a record shelf, a video editor's beat snap.

## Results

It failed its release gate: tempo passes, key and mood miss. I set the gate before training. Tempo and mood were scored once. The key set was scored twice: once for v1 (0.651) and once for v2, the current weights.

| Check | Result | Gate | |
|---|---|---|---|
| tempo, GiantSteps v2, Acc1 (within 4%) | 0.691 (n=664) | librosa `beat_track` 0.363 + 0.10 = 0.463 | pass |
| key, GiantSteps key, MIREX score | 0.686 (n=604) | 0.70 | fail |
| mood/theme, MTG-Jamendo split-0 test, macro ROC-AUC over 56 tags | 0.706 (n=4,231) | 0.75 | fail |
| model size | 9.25 MB | 10 MB | pass |
| one 3-minute song in a browser | about 90 ms in Node (onnxruntime-web, 1 thread); not measured in a browser | 1 s | not measured |

Tempo Acc2 (octave errors allowed) is 0.875 on v2; on the original v1 annotations Acc1 is 0.618 and Acc2 0.810. Per-tag mood scores are in `gates.json`: the best are heavy (0.91), children (0.88) and fun (0.87); holiday, movie and melodic are below 0.5.

The misses come from the teachers more than from training time. The CLAP2-large mood teacher scored about 0.75 on validation, so the student can't go much past that with this data.

Version 2 (2026-12-22) only changes the key branch. The v1 model relabelled the training songs, averaging 16 crops and five transpositions, and I kept the half it was most sure of. On the development set (GiantSteps MTG key, 1,159 tracks) key went from 0.620 to 0.656, with a 95% interval of +0.019 to +0.054 for the gain. Tempo, mood, genre and the embedding are bit-identical to v1 in the FP32 ONNX file. The old weights are under the tag `v1` on Hugging Face.

## Files

| File | What |
|---|---|
| `lvw-musictag.onnx` | FP32, input `spec` [n, 1, 160, 256], outputs `tempo` [n, 256] (BPM 30 to 285), `key` [n, 24], `mood` [n, 56], `genre` [n, 16], `embedding` [n, 960] |
| `lvw-musictag.fp16.onnx`, `lvw-musictag.int8.onnx` | FP16 weights, and static INT8 calibrated on training crops |
| `openvino/` | OpenVINO IR, FP16-compressed weights. On Apple silicon compile it with `INFERENCE_PRECISION_HINT=f32`: the default FP16 math overflows and gives wrong mood scores |
| `lvw-musictag-mlx.safetensors`, `mlx_musictag.py` | MLX for Apple silicon |
| `lvw-musictag.gguf` | GGUF as a weights container only (llama.cpp has no graph for this CNN); load it with `mlx_musictag.load_gguf` |
| `lvw-musictag.bin` | FP16 weights with batch norm folded, for the pure-Go port |
| `model.safetensors` | PyTorch weights (`model.py`) |
| `labels.json` | key, mood and genre names and the front-end settings |
| `parity.json`, `gates.json` | every format against PyTorch, and the gate scores |
| `CREDITS.csv` | artist, title and licence of the 7,282 training songs |

Every format was checked against PyTorch on 16 test crops and passed (`parity.json`).

## Use it

Python, with `features.py` and `eval.py` from the GitHub repo:

```python
import json, numpy as np, onnxruntime as ort
import features as F                  # 16 kHz log-frequency spectrogram, same as training
from eval import crops                # 4 crops of 10.24 s, as in the gate

S = F.spectrogram(F.decode("song.mp3"))
tempo, key, mood, genre, emb = ort.InferenceSession("lvw-musictag.onnx").run(None, {"spec": crops(S)})
soft = lambda z: (e := np.exp(z - z.max(1, keepdims=True))) / e.sum(1, keepdims=True)
labels = json.load(open("labels.json"))
print(30 + soft(tempo).mean(0).argmax(), labels["keys"][soft(key).mean(0).argmax()])
print([labels["moods"][i] for i in mood.mean(0).argsort()[::-1][:3]])
```

Browser, with `js/musictag.ts` and onnxruntime-web 1.31.1:

```ts
import * as ort from "onnxruntime-web/wasm";
import * as mt from "./musictag.ts";

const model = await mt.fetchVerified(mt.MODEL_URL, mt.MODEL_SHA256);   // refuses a file with the wrong hash
const session = await mt.createSession(ort, model);
const pcm = await mt.decodeToPCM(await file.arrayBuffer());            // mono 16 kHz
const { bpm, key, moods, genres } = await mt.analyze(ort, session, pcm);
```

Mood scores are z-scores against the training songs: above about 1 is a clear tag.

## Training

`bash run.sh all` (stages: data, baseline, train, eval, export) on an M4 MacBook Air (30,000 steps, batch 64, about 1.5 hours on the GPU, after several hours of CLAP2 teacher embeddings). `bash run.sh key` then retrains the key branch for 10,000 steps, about 6 minutes plus relabelling.

- Audio: 7,282 songs from the Free Music Archive whose licence is CC BY or CC0 (about 499 hours). Tracks under SA, ND or NC licences were left out. 6,512 for training, 630 for validation, split by artist.
- Tempo and key: DSP teachers in `labels.py`, used only on songs where their own checks agree, plus 12,000 synthetic clips (`synth.py`) with an exact key and tempo.
- Mood/theme: distilled from the audio embeddings of [CLAP2-large](https://huggingface.co/laion/clap2-large-audioxl-s1B) (Apache-2.0); the 56 tag scores come from a fixed matrix of CLAP2 text embeddings. The caption per tag was chosen on the MTG-Jamendo validation split, so that split is not clean for this model. No MTG-Jamendo audio or labels were used for training.
- Genre: FMA's genre labels (16 top genres).

Set up with `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt` (ffmpeg on the PATH). `run.sh` downloads FMA, GiantSteps and the MTG-Jamendo evaluation split, makes the teacher labels and synthetic clips, trains and exports into `artifacts/export`. `bash run.sh train` and `all` start training from scratch and replace `runs/main/best.pt`; `bash run.sh eval` and `bash run.sh export` only read it. The trained files are on [Hugging Face](https://huggingface.co/Lucasgitguy-co/LvW-MusicTag), not in git. `python scripts/credits.py` rebuilds `CREDITS.csv`.

## Limits

- Key scores 0.686 (MIREX-weighted, so near misses count partly) on electronic dance music. Check it before you rely on it for DJ mixing.
- Mood tags are rough. Some tags are near chance (holiday, movie, melodic).
- Tempo is the strong part, but half and double tempo still happen (Acc1 0.69 vs Acc2 0.88).
- The test sets are electronic dance music (GiantSteps) and Jamendo songs; other music may score differently.

## Licence

Code and weights: Apache-2.0. The training songs are CC BY or CC0 and their artists are credited in `CREDITS.csv` (FMA: Defferrard, Benzi, Vandergheynst and Bresson, "FMA: A Dataset for Music Analysis", ISMIR 2017). MTG-Jamendo (CC BY-NC-SA 4.0, research only) and GiantSteps (annotations CC BY-SA 4.0, Beatport audio) were used for evaluation and caption choice only and are not redistributed. This project is not affiliated with any of them.
