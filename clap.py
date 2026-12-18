"""CLAP2 (laion/clap2-*-audioxl-s1B, Apache-2.0) as the mood/theme teacher.

python clap.py mtg <validation|test> [size]   zero-shot macro ROC-AUC of the teacher on MTG-Jamendo moodtheme
python clap.py prompts validation [size]  per-tag caption choice -> data/prompts.json (MTG val: eval-only data)
python clap.py crops <set> [size]             embeddings of every 10.24 s student crop of data/<set>/spec
"""
import json, os, subprocess, sys
import numpy as np, torch
import tags

SR = 32000
CROP = 10.24  # the student's input length (256 frames at 25 fps)
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'


def load(size='large', text=True):
    """The audio tower runs in half precision on the GPU (cosine to fp32 >= 0.9999995 on 36 crops, 19% faster)."""
    import open_clip
    hub = f'hf-hub:laion/clap2-{size}-audioxl-s1B'
    model, pre = open_clip.create_model_from_pretrained(hub)
    if not text: del model.text
    if DEV == 'mps': model.audio.half()
    return model.eval().to(DEV), pre(), open_clip.get_tokenizer(hub)


PROMPTS = 'data/prompts.json'  # per-tag captions chosen on MTG validation by `clap.py prompts`


def candidates(t):
    caps, tmpl = tags.CAPTIONS[t], [f'{t} music.', f'This is a {t} song.', f'Music with a {t} feel.', f'A track tagged {t}.']
    return [caps] + [[c] for c in caps] + [[c] for c in tmpl] + [caps + tmpl]


@torch.no_grad()
def caption_vec(model, tok, caps):
    e = model.encode_text(tok(caps).to(DEV), normalize=True).mean(0)
    return e / e.norm()


def text_matrix(model, tok):
    chosen = json.load(open(PROMPTS)) if os.path.exists(PROMPTS) else tags.CAPTIONS
    return torch.stack([caption_vec(model, tok, chosen[t]) for t in tags.MOODS])  # [56, D]


def mtg_embed(model, pre, split):
    """Mean CLAP2 audio embedding of 6 even crops per MTG track, cached in data/clap_mtg_<split>.npz."""
    f = f'data/clap_mtg_{split}.npz'
    if os.path.exists(f): z = np.load(f); return z['E'], z['Y']
    rows = [(i, t) for i, t in mtg_split(split) if os.path.exists(f'raw/mtg-eval/{i}.opus')]
    def load_mtg(row):
        a = f'raw/mtg-eval/{row[0]}.opus'
        return inputs(pre, crops_at(a, even_starts(duration(a))))
    E, Y = [], []
    for n, ((i, t), clips) in enumerate(zip(rows, prefetch(load_mtg, rows))):
        if not clips: continue
        e = embed(model, clips).mean(0)
        E.append((e / e.norm()).cpu().numpy()); Y.append([m in t for m in tags.MOODS])
        if n % 500 == 0: print(n, len(rows), flush=True)
    E, Y = np.array(E, np.float32), np.array(Y, int); np.savez(f, E=E, Y=Y)
    return E, Y


def inputs(pre, clips):
    """CPU half of embed(): run it on the decode threads so the GPU never waits for it."""
    return [pre((torch.from_numpy(c[None].copy()), SR)) for c in clips]


@torch.no_grad()
def embed(model, items):
    from torch.nn.utils.rnn import pad_sequence
    batch = {k: pad_sequence([x[k] for x in items], batch_first=True).to(DEV) for k in items[0]}
    if DEV == 'mps': batch['patches'] = batch['patches'].half()
    return model.encode_audio(batch, normalize=True).float()


def decode32(path):
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path), '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-']
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


def duration(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(path)],
                         capture_output=True, text=True).stdout.strip()
    return float(out) if out and out != 'N/A' else 0.0


def crops_at(path, starts):
    """CROP-second clips at the given start times (s), each decoded by seeking: whole songs take ~3 s to decode."""
    w, out = int(CROP * SR), []
    for t in starts:
        cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-ss', f'{t:.3f}', '-t', str(CROP), '-i', str(path),
               '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-']
        y = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)
        if len(y) >= w * 0.98: out.append(np.pad(y, (0, max(0, w - len(y))))[:w])
    return out


def even_starts(dur, n=6):
    """Start times of n crops spread over the middle 90% (as even_crops)."""
    a, b = dur * .05, max(dur * .95 - CROP, dur * .05)
    return np.linspace(a, b, n).tolist() if dur >= CROP else [0.0]


def prefetch(fn, items, workers=6):
    """fn over items in order, decoded ahead on threads (ffmpeg runs outside the GIL)."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    items, q = iter(items), deque()
    with ThreadPoolExecutor(workers) as ex:
        while True:
            for x in items:  # at most 8 results wait in memory (ex.map keeps all of them: 17 GB on 2026-12-17)
                q.append(ex.submit(fn, x))
                if len(q) >= 8: break
            if not q: return
            yield q.popleft().result()


def even_crops(y, n=6):
    """n crops of CROP seconds spread over the middle 90% (the student's inference crops)."""
    w = int(CROP * SR)
    a, b = int(len(y) * .05), max(int(len(y) * .95) - w, int(len(y) * .05) + 1)
    return [y[s:s + w] for s in np.linspace(a, b, n).astype(int) if len(y[s:s + w]) == w] or [y[:w]]


def mtg_split(split):
    rows = []
    for l in list(open(f'raw/mtg-jamendo/data/splits/split-0/autotagging_moodtheme-{split}.tsv'))[1:]:
        f = l.rstrip('\n').split('\t')
        rows.append((f[3].split('/')[1][:-4], {t.split('---')[1].strip() for t in f[5:]}))
    return rows


def macro_auc(scores, labels):
    from sklearn.metrics import roc_auc_score
    per = {t: float(roc_auc_score(labels[:, i], scores[:, i])) for i, t in enumerate(tags.MOODS) if 0 < labels[:, i].sum() < len(labels)}
    return float(np.mean(list(per.values()))), per


if __name__ == '__main__':
    cmd, arg, size = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else 'large')
    model, pre, tok = load(size, text=cmd != 'crops')
    if cmd == 'mtg':
        E, Y = mtg_embed(model, pre, arg)
        auc, per = macro_auc(E @ text_matrix(model, tok).cpu().numpy().T, Y)
        json.dump(dict(split=arg, size=size, n=len(E), prompts=os.path.exists(PROMPTS), macro_auc=auc, per_tag=per),
                  open(f'artifacts/clap2_{size}_mtg_{arg}{"_prompts" if os.path.exists(PROMPTS) else ""}.json', 'w'), indent=1)
        print(arg, size, len(E), 'macro ROC-AUC', round(auc, 4))
    elif cmd == 'prompts':
        # pick, per tag, the caption set with the best ROC-AUC on this split (validation; test stays untouched)
        assert arg != 'test'
        from sklearn.metrics import roc_auc_score
        E, Y = mtg_embed(model, pre, arg)
        chosen, rep = {}, {}
        for j, t in enumerate(tags.MOODS):
            cs = candidates(t)
            sc = [roc_auc_score(Y[:, j], E @ caption_vec(model, tok, c).cpu().numpy()) for c in cs]
            k = int(np.argmax(sc)); chosen[t] = cs[k]; rep[t] = dict(default=sc[0], chosen=sc[k], pick=k)
        json.dump(chosen, open(PROMPTS, 'w'), indent=1)
        json.dump(dict(split=arg, n=len(E), default=float(np.mean([r['default'] for r in rep.values()])),
                       chosen=float(np.mean([r['chosen'] for r in rep.values()])), per_tag=rep),
                  open('artifacts/clap2_prompts.json', 'w'), indent=1)
        print('default', round(np.mean([r['default'] for r in rep.values()]), 4), 'chosen', round(np.mean([r['chosen'] for r in rep.values()]), 4))
    elif cmd == 'crops':
        # grid crop k covers [k*CROP, (k+1)*CROP) of the audio prep.py kept (centre 360 s); up to MAXK per track
        MAXK = 12
        done = set(json.loads(l)['id'] for l in open(f'data/{arg}/clap.jsonl')) if os.path.exists(f'data/{arg}/clap.jsonl') else set()
        paths = dict(l.rstrip('\n').split('\t') for l in open(f'data/lists/{arg}.tsv'))
        sec = {r['id']: r['sec'] for r in map(json.loads, open(f'data/{arg}/prep.jsonl')) if 'err' not in r}
        todo = [i for i in sec if i not in done]
        os.makedirs(f'data/{arg}/clap', exist_ok=True)
        with open(f'data/{arg}/clap.jsonl', 'a') as log:
            def load_fma(i):
                # prep.py's decoded length; the header lies for damaged files (61480: 246 s claimed, 55 s decodes)
                d = sec[i] if sec[i] < 360 else duration(paths[i]); off = max(0.0, (d - 360) / 2); K = int(min(d, 360) // CROP)
                ks = sorted(set(np.linspace(0, K - 1, min(K, MAXK)).round().astype(int).tolist())) if K else []
                clips = crops_at(paths[i], [off + k * CROP for k in ks])
                return ks[:len(clips)], inputs(pre, clips)
            for n, (i, (ks, clips)) in enumerate(zip(todo, prefetch(load_fma, todo))):
                if not clips: continue
                e = embed(model, clips).cpu().numpy().astype(np.float16)
                np.save(f'data/{arg}/clap/{i}.npy', e)
                log.write(json.dumps(dict(id=i, k=ks)) + '\n'); log.flush()
                if n % 250 == 0: print(n, len(todo), flush=True)
