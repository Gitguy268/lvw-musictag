"""Track-level evaluation with the same inference the apps use: N crops of 10.24 s spread over the middle 90%,
softmax/z-scores averaged over crops.

python eval.py <ckpt> dev            GiantSteps MTG key (key + Beatport BPM), dev only
python eval.py <ckpt> gates          GiantSteps tempo + key, MTG-Jamendo moodtheme test -> artifacts/gates.json
"""
import subprocess
import glob, json, os, sys
import numpy as np, torch
import clap, features as F, gs, labels as L, tags
from model import MusicTag, NFRAMES, bpm_of

NCROPS = 4
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'


def crop_starts(n, k=NCROPS):
    a, b = int(n * .05), int(n * .95) - NFRAMES
    if b <= a: return [max(0, (n - NFRAMES) // 2)]
    return np.linspace(a, b, k).astype(int).tolist()


def crops(S):
    if S.shape[1] < NFRAMES: S = np.pad(S, ((0, 0), (0, NFRAMES - S.shape[1])))
    return np.stack([S[:, s:s + NFRAMES] for s in crop_starts(S.shape[1])])[:, None].astype(np.float32)


@torch.no_grad()
def predict(m, S):
    tl, kl, mood, gl, e = m(torch.from_numpy(crops(S)).to(DEV))
    tp = tl.softmax(1).mean(0, keepdim=True)
    return dict(bpm=float(bpm_of(tp.log())[0]), key=int(kl.softmax(1).mean(0).argmax()),
                mood=mood.mean(0).cpu().numpy(), genre=gl.sigmoid().mean(0).cpu().numpy())


def load(ckpt):
    m = MusicTag().to(DEV).eval()
    m.load_state_dict(torch.load(ckpt, map_location=DEV))
    return m


def specs(name):
    return {os.path.basename(p)[:-4]: p for p in glob.glob(f'data/{name}/spec/*.npy')}


def tempo_key(m, tname, kname, trefs, krefs):
    out = {}
    if trefs:
        sp = specs(tname)
        ids = sorted(set(sp).intersection(*trefs.values()))
        if not ids: raise ValueError(f'No matching tempo tracks for {tname}')
        est = {i: predict(m, np.load(sp[i]).astype(np.float32))['bpm'] for i in ids}
        for v, r in trefs.items():
            out[f'tempo_acc1_{v}'] = gs.acc1([est[i] for i in ids], [r[i] for i in ids])
            out[f'tempo_acc2_{v}'] = gs.acc2([est[i] for i in ids], [r[i] for i in ids])
        out['tempo_n'] = len(ids)
    if krefs:
        sp = specs(kname); ids = sorted(i for i in krefs if i in sp)
        est = [predict(m, np.load(sp[i]).astype(np.float32))['key'] for i in ids]
        out['key_mirex'] = gs.mirex(est, [krefs[i] for i in ids]); out['key_n'] = len(ids)
    return out


def mtg_crops(i):
    """The student's 4 crops of an MTG track as [4, 160, 256], decoded by seeking and cached in data/mtg-eval/."""
    out = f'data/mtg-eval/{i}.npy'
    if os.path.exists(out): return np.load(out).astype(np.float32)
    f = f'raw/mtg-eval/{i}.opus'
    n = max(0, 1 + (int(clap.duration(f) * F.SR) - F.NFFT) // F.HOP)
    span = ((NFRAMES - 1) * F.HOP + F.NFFT) / F.SR
    x = []
    for s in crop_starts(n):
        cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-ss', f'{s * F.HOP / F.SR:.4f}', '-t', f'{span:.4f}', '-i', f,
               '-ac', '1', '-ar', str(F.SR), '-f', 'f32le', '-']
        pcm = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)
        S = F.spectrogram(pcm)
        x.append(np.pad(S, ((0, 0), (0, max(0, NFRAMES - S.shape[1]))))[:, :NFRAMES])
    x = np.stack(x)
    os.makedirs('data/mtg-eval', exist_ok=True)
    np.save(out, x.astype(np.float16))
    return x


@torch.no_grad()
def mood_gate(m, split='test'):
    rows = [(i, t) for i, t in clap.mtg_split(split) if os.path.exists(f'raw/mtg-eval/{i}.opus')]
    S, Y = [], []
    for (i, t), x in zip(rows, clap.prefetch(lambda r: mtg_crops(r[0]), rows)):
        S.append(m(torch.from_numpy(x[:, None].astype(np.float32)).to(DEV))[2].mean(0).cpu().numpy())
        Y.append([x in t for x in tags.MOODS])
    auc, per = clap.macro_auc(np.array(S), np.array(Y, int))
    return dict(mood_auc=auc, mood_n=len(rows), mood_split=split, mood_per_tag=per)


if __name__ == '__main__':
    m = load(sys.argv[1])
    if sys.argv[2] == 'dev':
        r = L.mtg_key_refs()
        print(tempo_key(m, 'gs-mtg-key', 'gs-mtg-key', {'beatport': {k: v['bpm'] for k, v in r.items() if v.get('bpm')}},
                        {k: v['key'] for k, v in r.items() if v.get('key') is not None}))
    else:
        v2 = gs.tempo_refs('v2')
        res = tempo_key(m, 'gs-tempo', 'gs-key', {'v2': v2, 'v1': gs.tempo_refs('v1')}, gs.key_refs())
        if sys.argv[2] == 'gates': res.update(mood_gate(m))
        res['ckpt'] = sys.argv[1]
        print({k: v for k, v in res.items() if k != 'mood_per_tag'})
        json.dump(res, open(f'artifacts/{sys.argv[3] if len(sys.argv) > 3 else "gates"}.json', 'w'), indent=1)
