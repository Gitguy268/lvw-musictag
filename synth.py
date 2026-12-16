"""Synthetic songs with an exact key and tempo (ours, no third-party audio or labels).

python synth.py <n> -> data/synth/frames.npy [n*256, 160] float16 + data/synth/labels.json
Each clip is 10.24 s: a chord progression in a random key (65% minor), bass on chord roots, an arpeggio or
lead from the scale, random additive timbres, and drums at a random BPM. 10% of clips are drums only (no key).
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
import features as F

SR, DUR = F.SR, 10.24 + .2  # a little extra so 256 whole frames fit
MAJOR, MINOR = [0, 2, 4, 5, 7, 9, 11], [0, 2, 3, 5, 7, 8, 10]
PROG = {0: [[0, 4, 5, 3], [0, 3, 4, 3], [5, 3, 0, 4], [0, 5, 3, 4], [0, 3, 0, 4]],   # scale degrees, 0-based
        1: [[0, 5, 2, 6], [0, 3, 5, 4], [0, 6, 5, 6], [0, 3, 0, 4], [0, 0, 5, 6], [0, 5, 3, 4]]}


def tone(f, n, rng, kind, bright):
    t = np.arange(n) / SR
    if kind == 'fm':
        return np.sin(2 * np.pi * f * t + rng.uniform(.5, 3) * np.sin(2 * np.pi * f * rng.choice([1, 2, 3]) * t))
    y = np.zeros(n)
    for h in range(1, int(min(8000 / f, 40)) + 1):
        if kind == 'square' and h % 2 == 0: continue
        a = (1 / h if kind in ('saw', 'square') else 1 / h ** 2) * np.exp(-h / bright)
        y += a * np.sin(2 * np.pi * f * h * t + rng.uniform(0, 6.28))
    return y


def env(n, rng, pluck):
    a = np.minimum(1, np.arange(n) / (SR * .005))
    return a * (np.exp(-np.arange(n) / (SR * rng.uniform(.08, .4))) if pluck else 1)


def clip(seed):
    rng = np.random.default_rng(seed)
    n = int(DUR * SR)
    bpm = float(rng.uniform(70, 180))
    beat = 60 / bpm
    y = np.zeros(n)
    drums_only = rng.random() < .1
    tonic, minor = int(rng.integers(12)), int(rng.random() < .65)
    scale = MINOR if minor else MAJOR
    prog = PROG[minor][rng.integers(len(PROG[minor]))]
    bars = rng.choice([1, 2])  # bars per chord
    if not drums_only:
        for part in ('pad', 'bass', 'lead'):
            if part != 'pad' and rng.random() < .25: continue
            kind = rng.choice(['saw', 'square', 'soft', 'fm'])
            bright, pluck = rng.uniform(3, 20), rng.random() < (.3 if part == 'pad' else .7)
            step = beat * (4 * bars if part == 'pad' and not pluck else rng.choice([.5, 1, .25] if part != 'pad' else [1, 2]))
            gain = rng.uniform(.4, 1) * (.6 if part == 'lead' else 1)
            t0, i = 0.0, 0
            while t0 < DUR:
                chord_i = prog[int(t0 / (beat * 4 * bars)) % 4]
                root = scale[chord_i]
                triad = [scale[(chord_i + k) % 7] + 12 * ((chord_i + k) // 7) for k in (0, 2, 4)]
                if part == 'pad': notes = [48 + tonic + p for p in triad] + ([60 + tonic + triad[0]] if rng.random() < .5 else [])
                elif part == 'bass': notes = [28 + tonic + root + (12 if rng.random() < .3 else 0)]
                else:
                    deg = rng.choice(7) if rng.random() < .4 else rng.choice([chord_i, chord_i + 2, chord_i + 4])
                    notes = [64 + tonic + scale[deg % 7] + 12 * (deg // 7)]
                a, b = int(t0 * SR), min(n, int((t0 + step) * SR))
                if b > a:
                    for m in notes:
                        y[a:b] += gain / len(notes) ** .5 * tone(440 * 2 ** ((m - 69) / 12), b - a, rng, kind, bright) * env(b - a, rng, pluck)
                t0 += step; i += 1
    if drums_only or rng.random() < .85:
        k, s, h = rng.random() < .9, rng.random() < .8, rng.random() < .8
        sub = rng.choice([2, 4])
        for j in range(int(DUR / beat * sub) + 1):
            a = int(j * beat / sub * SR)
            if a >= n: break
            m = min(n - a, int(.3 * SR)); t = np.arange(m) / SR
            if k and j % sub == 0:
                y[a:a + m] += 1.2 * np.sin(2 * np.pi * (50 + 120 * np.exp(-t * 30)) * t) * np.exp(-t * 12)
            if s and j % (2 * sub) == sub:
                y[a:a + m] += .5 * rng.standard_normal(m) * np.exp(-t * 25)
            if h:
                w = rng.standard_normal(m); w = np.diff(w, prepend=0)
                y[a:a + m] += .15 * w * np.exp(-t * 60)
    y += 10 ** rng.uniform(-4, -2.5) * rng.standard_normal(n)
    y = y / (np.abs(y).max() + 1e-9) * rng.uniform(.3, .95)
    S = F.spectrogram(y.astype(np.float32))[:, :256]
    return S.T.astype(np.float16), dict(bpm=bpm, key=None if drums_only else tonic + 12 * minor)


if __name__ == '__main__':
    N = int(sys.argv[1])
    os.makedirs('data/synth', exist_ok=True)
    out = np.lib.format.open_memmap('data/synth/frames.npy', 'w+', np.float16, (N * 256, F.NBINS))
    labs = []
    with Pool(6) as p:
        for i, (S, lab) in enumerate(p.imap(clip, range(N), chunksize=16)):
            out[i * 256:(i + 1) * 256] = S; labs.append(lab)
            if i % 2000 == 0: print(i, flush=True)
    out.flush(); json.dump(labs, open('data/synth/labels.json', 'w'))
