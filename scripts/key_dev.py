"""python scripts/key_dev.py <old.pt> <new.pt>: checks only the key branch changed, then compares dev key (paired bootstrap)."""
import sys; sys.path.insert(0, '.')
import numpy as np, torch
import eval as E, gs, labels as L

sd = [torch.load(p, map_location='cpu') for p in sys.argv[1:3]]
diff = [k for k in sd[0] if not torch.equal(sd[0][k], sd[1][k])]
assert diff and all(k.startswith(('k2d.', 'key.')) for k in diff), diff
a, b = (E.load(p) for p in sys.argv[1:3])
r = {k: v['key'] for k, v in L.mtg_key_refs().items() if v.get('key') is not None}
sp = E.specs('gs-mtg-key'); ids = sorted(i for i in r if i in sp)
s = np.array([[gs.mirex([E.predict(m, S)['key']], [r[i]]) for m in (a, b)]
              for i in ids for S in [np.load(sp[i]).astype(np.float32)]])
d = s[:, 1] - s[:, 0]
bs = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
lo, hi = np.percentile(bs, [2.5, 97.5])
print('n', len(ids), 'old', round(s[:, 0].mean(), 4), 'new', round(s[:, 1].mean(), 4), 'diff', round(d.mean(), 4),
      'ci', round(lo, 4), round(hi, 4), 'PASS' if lo > 0 else 'FAIL')
