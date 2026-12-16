"""Parity fixture for the JS and Go ports: a 30 s test signal, its Python spectrogram crops and model outputs."""
import json, sys
import numpy as np, torch
sys.path.insert(0, '.')
import features as F; import eval as evaluate
from model import MusicTag

t = np.arange(F.SR * 30) / F.SR  # deterministic so the Go test can rebuild it: two tones and a 120 BPM click
pcm = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 277.2 * t)
       + 0.4 * (np.sin(2 * np.pi * 2 * t) > 0.95)).astype(np.float32)
S = F.spectrogram(pcm)
m = MusicTag().eval()
if len(sys.argv) > 1: m.load_state_dict(torch.load(sys.argv[1], map_location='cpu'))
x = torch.from_numpy(evaluate.crops(S))
with torch.no_grad(): out = m(x)
import os
os.makedirs('tests/parity', exist_ok=True)
arrays = dict(pcm=pcm, crops=x.numpy(), **{k: v.numpy() for k, v in zip(['tempo', 'key', 'mood', 'genre', 'embedding'], out)})
for k, v in arrays.items(): v.astype('<f4').tofile(f'tests/parity/{k}.f32')
json.dump(dict(starts=evaluate.crop_starts(S.shape[1]), shapes={k: list(v.shape) for k, v in arrays.items()}),
          open('tests/parity/meta.json', 'w'))
print('fixture', x.shape)
json.dump(dict(starts=evaluate.crop_starts(S.shape[1]), spec_row_sums=x[0, 0].sum(1).tolist(),
               **{k: v.numpy().tolist() for k, v in zip(['tempo', 'key', 'mood', 'genre'], out)}),
          open('tests/parity/expected.json', 'w'))
