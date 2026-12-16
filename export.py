"""Export a trained checkpoint.

python export.py <ckpt> <outdir>
  <outdir>/lvw-musictag.onnx       browser / onnxruntime (input spec [n,1,160,256])
  <outdir>/lvw-musictag.bin        Go port: JSON header line + little-endian float16 tensors, batchnorm folded
  <outdir>/model.safetensors       PyTorch weights
  <outdir>/labels.json             key, mood and genre names in output order
"""
import json, os, sys
import numpy as np, torch
from safetensors.torch import save_file
import tags
from model import MusicTag

KEYS = [f'{n} {m}' for m in ('major', 'minor') for n in 'C C# D Eb E F F# G Ab A Bb B'.split()]


def fold(seq):
    """conv(no bias) -> batchnorm -> relu  ==>  (weight, bias) of one conv with bias."""
    conv, bn = seq[0], seq[1]
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * s.reshape(-1, *[1] * (conv.weight.dim() - 1))
    return w, bn.bias - bn.running_mean * s


def go_tensors(m):
    t = {}
    bn = m.inorm
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    t['inorm'] = torch.stack([s[0], bn.bias[0] - bn.running_mean[0] * s[0]])  # x' = a*x + b
    named = {'stem': m.stem, 't2d.1': m.t2d[1], 't2d.3': m.t2d[3], 'k2d.1': m.k2d[1], 'k2d.2': m.k2d[2],
             'k2d.3': m.k2d[3], **{f'tcn.{i}': b for i, b in enumerate(m.tcn)},
             **{f'g2d.{i}': m.g2d[i] for i in (1, 3, 5, 7, 8)}}
    for n, seq in named.items():
        w, b = fold(seq); t[n + '.w'], t[n + '.b'] = w, b
    for n, lin in {'tempo': m.tempo, 'key.0': m.key[0], 'key.2': m.key[2], 'gfc': m.gfc[0], 'emb': m.emb,
                   'genre': m.genre}.items():
        t[n + '.w'], t[n + '.b'] = lin.weight, lin.bias
    t['text'], t['mood_mu'], t['mood_sd'] = m.text, m.mood_mu, m.mood_sd
    return {k: v.detach().float().contiguous() for k, v in t.items()}


def write_bin(t, path):
    header, off, blobs = {}, 0, []
    for k, v in t.items():
        a = v.numpy().astype('<f2')
        header[k] = dict(shape=list(a.shape), offset=off)
        blobs.append(a.tobytes()); off += a.nbytes
    with open(path, 'wb') as f:
        f.write(json.dumps(header, separators=(',', ':')).encode() + b'\n')
        for b in blobs: f.write(b)


if __name__ == '__main__':
    ckpt, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    m = MusicTag().eval()
    m.load_state_dict(torch.load(ckpt, map_location='cpu'))
    x = torch.randn(4, 1, 160, 256)
    torch.onnx.export(m, x, f'{out}/lvw-musictag.onnx', input_names=['spec'],
                      output_names=['tempo', 'key', 'mood', 'genre', 'embedding'], dynamic_axes={'spec': {0: 'n'}},
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    ref = [o.detach().numpy() for o in m(x)]
    got = ort.InferenceSession(f'{out}/lvw-musictag.onnx').run(None, {'spec': x.numpy()})
    assert all(np.abs(a - b).max() < 1e-3 for a, b in zip(ref, got)), 'onnx mismatch'
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, f'{out}/model.safetensors')
    write_bin(go_tensors(m), f'{out}/lvw-musictag.bin')
    json.dump(dict(keys=KEYS, moods=tags.MOODS, genres=tags.GENRES, bpm_min=30, bpm_bins=256, sample_rate=16000,
                   n_fft=2048, hop=640, bins=160, frames=256, crops=4), open(f'{out}/labels.json', 'w'), indent=1)
    print({f: os.path.getsize(f'{out}/{f}') for f in os.listdir(out)})
