"""GiantSteps tempo/key references and the gate metrics."""
import glob, os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'raw')
PITCH = {'C': 0, 'C#': 1, 'Db': 1, 'D': 2, 'D#': 3, 'Eb': 3, 'E': 4, 'F': 5, 'F#': 6, 'Gb': 6, 'G': 7,
         'G#': 8, 'Ab': 8, 'A': 9, 'A#': 10, 'Bb': 10, 'B': 11}
KEYS = [f'{n} major' for n in 'C C# D Eb E F F# G Ab A Bb B'.split()] + \
       [f'{n} minor' for n in 'C C# D Eb E F F# G Ab A Bb B'.split()]


def tempo_refs(version='v2'):
    d = f'{ROOT}/gs-tempo/annotations{"_v2" if version == "v2" else ""}/tempo'
    return {os.path.basename(p)[:-4]: float(open(p).read().split()[0]) for p in glob.glob(f'{d}/*.bpm')}


def key_index(text):
    """'C minor' -> 12; returns None for anything that is not a single major/minor key."""
    p = text.strip().split()
    if len(p) != 2 or p[0] not in PITCH or p[1] not in ('major', 'minor'): return None
    return PITCH[p[0]] + (12 if p[1] == 'minor' else 0)


def key_refs():
    out = {}
    for p in glob.glob(f'{ROOT}/gs-key/annotations/key/*.key'):
        k = key_index(open(p).read())
        if k is not None: out[os.path.basename(p)[:-4]] = k
    return out


def acc1(est, ref):
    return float(np.mean([abs(e - r) <= 0.04 * r for e, r in zip(est, ref)]))


def acc2(est, ref):
    return float(np.mean([any(abs(e * f - r) <= 0.04 * r for f in (1, 2, 3, .5, 1 / 3)) for e, r in zip(est, ref)]))


def mirex(est, ref):
    """MIREX weighted key score: same 1, fifth (est a fifth above/below ref, same mode) .5, relative .3, parallel .2."""
    s = []
    for e, r in zip(est, ref):
        em, rm, et, rt = e // 12, r // 12, e % 12, r % 12
        if e == r: s.append(1.)
        elif em == rm and (et - rt) % 12 in (5, 7): s.append(.5)
        elif em != rm and ((rm == 0 and et == (rt + 9) % 12) or (rm == 1 and et == (rt + 3) % 12)): s.append(.3)
        elif em != rm and et == rt: s.append(.2)
        else: s.append(0.)
    return float(np.mean(s))


if __name__ == '__main__':
    assert mirex([0], [0]) == 1 and mirex([7], [0]) == .5 and mirex([5], [0]) == .5
    assert mirex([21], [0]) == .3 and mirex([12], [0]) == .2 and mirex([3], [12]) == .3 and mirex([1], [0]) == 0
    assert acc1([104], [100]) == 1 and acc1([105], [100]) == 0 and acc2([50], [100]) == 1
    print('ok', len(tempo_refs()), len(tempo_refs('v1')), len(key_refs()))
