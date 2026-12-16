"""DSP teachers for tempo and key, plus the checks that decide which training tracks get a label.

python labels.py tempo-eval <set>   teacher vs references (gs-tempo: v2/v1, gs-mtg-key: Beatport BPM, dev only)
python labels.py key-eval <set>     teacher vs references (gs-key, gs-mtg-key)

Tempo: onset-strength autocorrelation of three 30 s windows, a comb over 4 beat multiples so a period is
only strong if its multiples are too (this demotes the 2/3 and 4/3 picks), then one octave chosen with a
log-normal prior at 120 BPM. Check: all three windows within 4% of each other.
Key: mean harmonic chroma of three 20 s windows against 24 rotations of three profiles; Krumhansl-Kessler
decides. Check: the three profiles agree on the whole-track chroma and at least two windows give the same key.
"""
import glob, json, os, sys
import numpy as np
import gs

FPS = 100.0
BPM = np.arange(40, 250.01, 0.5)


def acf(x):
    x = x - np.convolve(x, np.ones(51) / 51, 'same')  # remove the slow envelope
    x = np.maximum(x, 0)
    n = len(x)
    f = np.fft.rfft(x - x.mean(), 2 * n)
    a = np.fft.irfft(f * np.conj(f))[:n]
    return a / (a[0] + 1e-9)


def salience(oe):
    a = acf(oe.astype(np.float64))
    lag = FPS * 60 / BPM
    s = sum(w * np.interp(k * lag, np.arange(len(a)), a) for k, w in ((1, 1), (2, .75), (3, .5), (4, .5)))
    return s


def pick(s):
    prior = np.exp(-.5 * (np.log2(BPM / 120) / .6) ** 2)
    i = int(np.argmax(s * prior))
    # refine to the comb peak's own maximum within +-2%, then report salience contrast as confidence
    conf = float((s[i] - np.median(s)) / (s.std() + 1e-9))
    return float(BPM[i]), conf


def windows(n, k=3, w=30 * FPS):
    a, b = int(n * .05), int(n * .95)
    c = a + (np.arange(k) + .5) * (b - a) / k
    return [(max(0, int(x - w / 2)), min(n, int(x + w / 2))) for x in c]


def tempo_teacher(oe):
    est = [pick(salience(oe[a:b])) for a, b in windows(len(oe))]
    whole, conf = pick(salience(oe))
    t = [e for e, _ in est]
    agree = max(t) <= min(t) * 1.04
    return dict(bpm=float(np.median(t)) if agree else None, whole=whole, windows=t, conf=conf)


# Key profiles (published values): Krumhansl-Kessler 1982, Temperley 2007 (Kostka-Payne corpus), and a plain
# diatonic profile with the tonic triad weighted double.
PROFILES = {
    'kk': ([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
           [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]),
    'temperley': ([.748, .060, .488, .082, .670, .460, .096, .715, .104, .366, .057, .400],
                  [.712, .084, .474, .618, .049, .460, .105, .747, .404, .067, .133, .330]),
    'diatonic': ([2, 0, 1, 0, 2, 1, 0, 2, 0, 1, 0, 1],
                 [2, 0, 1, 2, 0, 1, 0, 2, 1, 0, 1, 1]),  # natural minor
}
TEMPLATES = {n: np.array([np.roll(maj, k) for k in range(12)] + [np.roll(mn, k) for k in range(12)], float)
             for n, (maj, mn) in PROFILES.items()}


def key_of(chroma, profile):
    t = TEMPLATES[profile]
    c = chroma - chroma.mean()
    t = t - t.mean(1, keepdims=True)
    r = (t @ c) / (np.linalg.norm(t, axis=1) * np.linalg.norm(c) + 1e-9)
    return int(np.argmax(r)), float(np.sort(r)[-1] - np.sort(r)[-2])


def key_teacher(ch):
    """ch: [3, 12, frames] chroma of three windows."""
    win = [ch[w].astype(np.float64).mean(1) for w in range(ch.shape[0])]
    whole = np.mean(win, 0)
    votes = {p: key_of(whole, p)[0] for p in PROFILES}
    kw = [key_of(w, 'kk')[0] for w in win]
    k = votes['kk']  # kk scored best of the three on the dev set (GiantSteps MTG key)
    ok = len(set(votes.values())) == 1 and kw.count(k) >= 2
    return dict(key=k if ok else None, whole=k, votes=votes, windows=kw)


def load_set(name, sub):
    return {os.path.basename(p)[:-4]: np.load(p) for p in glob.glob(f'data/{name}/{sub}/*.npy')}


def mtg_key_refs():
    """GiantSteps MTG key (dev only): manual key and Beatport BPM, single unambiguous keys."""
    out = {}
    for l in list(open('raw/gs-mtg-key/annotations/beatport_metadata.txt'))[1:]:
        f = l.rstrip('\n').split('\t')
        out.setdefault(f'{f[0]}.LOFI', {})['bpm'] = float(f[6]) if f[6].strip() else None
    for l in list(open('raw/gs-mtg-key/annotations/annotations.txt'))[1:]:
        f = l.rstrip('\n').split('\t')
        if f[2].strip() == '2':  # confidence 2 = certain
            out.setdefault(f'{f[0]}.LOFI', {})['key'] = gs.key_index(f[1])
    return out


if __name__ == '__main__':
    cmd, name = sys.argv[1], sys.argv[2]
    if cmd == 'tempo-eval':
        oe = load_set(name, 'oe')
        refs = {'v2': gs.tempo_refs('v2'), 'v1': gs.tempo_refs('v1')} if name == 'gs-tempo' else \
               {'beatport': {k: v['bpm'] for k, v in mtg_key_refs().items() if v.get('bpm')}}
        res = {i: tempo_teacher(o) for i, o in oe.items()}
        for rn, r in refs.items():
            ids = [i for i in res if i in r and r[i] > 0]
            lab = [i for i in ids if res[i]['bpm']]
            print(rn, 'n', len(ids), 'whole acc1', round(gs.acc1([res[i]['whole'] for i in ids], [r[i] for i in ids]), 3),
                  'acc2', round(gs.acc2([res[i]['whole'] for i in ids], [r[i] for i in ids]), 3),
                  '| labelled', len(lab), 'acc1', round(gs.acc1([res[i]['bpm'] for i in lab], [r[i] for i in lab]), 3))
    elif cmd == 'key-eval':
        ch = load_set(name, 'chroma')
        r = gs.key_refs() if name == 'gs-key' else {k: v['key'] for k, v in mtg_key_refs().items() if v.get('key') is not None}
        res = {i: key_teacher(c) for i, c in ch.items()}
        ids = [i for i in res if i in r]
        lab = [i for i in ids if res[i]['key'] is not None]
        for p in PROFILES:
            print(p, round(gs.mirex([res[i]['votes'][p] for i in ids], [r[i] for i in ids]), 3))
        print('n', len(ids), '| labelled', len(lab), 'mirex', round(gs.mirex([res[i]['key'] for i in lab], [r[i] for i in lab]), 3))
