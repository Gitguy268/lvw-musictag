"""Decode each track once and cache what the student and the DSP teachers need.

usage: python prep.py <set> <list.tsv: id<TAB>path>
writes data/<set>/spec/<id>.npy   features.py spectrogram, float16 [160, frames]
       data/<set>/oe/<id>.npy     librosa onset strength, 100 fps, float16 (tempo teacher input)
       data/<set>/chroma/<id>.npy chroma_cqt of the harmonic part of three 20 s windows, [3, 12, frames]
       data/<set>/prep.jsonl      one line per track (sec, rms, or err)
Labels are decided later (labels.py), so teacher rules can change without decoding again.
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np, librosa
import features as F

MAX_SEC, OE_HOP, WIN = 360, 160, 20


def windows(n, k=3, w=WIN * F.SR):
    """k windows of w samples centred in k equal parts of the middle 90% of n samples."""
    a, b = int(n * .05), int(n * .95)
    c = a + (np.arange(k) + .5) * (b - a) / k
    return [(max(0, int(x - w / 2)), min(n, int(x + w / 2))) for x in c]


def work(item):
    tid, path, out = item
    try:
        y = F.decode(path)
        if len(y) < F.SR * 20: return dict(id=tid, err='short')
        if len(y) > F.SR * MAX_SEC:
            a = (len(y) - F.SR * MAX_SEC) // 2
            y = y[a:a + F.SR * MAX_SEC]
        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms < 1e-3: return dict(id=tid, err='silent')
        np.save(f'{out}/spec/{tid}.npy', F.spectrogram(y).astype(np.float16))
        oe = librosa.onset.onset_strength(y=y, sr=F.SR, hop_length=OE_HOP)
        np.save(f'{out}/oe/{tid}.npy', oe.astype(np.float16))
        ch = [librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y[a:b], margin=2, kernel_size=17), sr=F.SR, hop_length=2048)
              for a, b in windows(len(y))]
        n = min(c.shape[1] for c in ch)
        np.save(f'{out}/chroma/{tid}.npy', np.stack([c[:, :n] for c in ch]).astype(np.float16))
        return dict(id=tid, sec=len(y) / F.SR, rms=rms)
    except Exception as e:  # a broken file is skipped, never fatal
        return dict(id=tid, err=repr(e)[:200])


if __name__ == '__main__':
    name, lst = sys.argv[1], sys.argv[2]
    out = f'data/{name}'
    for d in ('spec', 'oe', 'chroma'): os.makedirs(f'{out}/{d}', exist_ok=True)
    log = f'{out}/prep.jsonl'
    done = {json.loads(l)['id'] for l in open(log)} if os.path.exists(log) else set()
    items = [l.rstrip('\n').split('\t') for l in open(lst) if l.strip()]
    items = [(i, p, out) for i, p in items if i not in done]
    print(len(items), 'to do', flush=True)
    with Pool(int(os.environ.get('JOBS', 7))) as pool, open(log, 'a') as f:
        for n, r in enumerate(pool.imap_unordered(work, items, chunksize=2)):
            f.write(json.dumps(r) + '\n'); f.flush()
            if n % 250 == 0: print(n, flush=True)
