"""LvW-MusicTag forward pass in MLX (Apple silicon). Needs only mlx and numpy.

from mlx_musictag import load, forward
w = load('lvw-musictag-mlx.safetensors')          # or load_gguf('lvw-musictag.gguf')
tempo, key, mood, genre, emb = forward(w, spec)   # spec: [n, 160, 256] log-frequency crops (see features.py)

Weights are the batchnorm-folded tensors export.py writes (same set as the Go port), kept in PyTorch layout;
convolution weights are transposed to MLX layout at load time. Pooling sizes divide the input exactly, so they
are plain reshapes.
"""
import mlx.core as mx
import numpy as np


def _prep(t):
    w = {}
    for k, v in t.items():
        v = mx.array(np.asarray(v, np.float32))
        if k.endswith('.w') and v.ndim == 4: v = v.transpose(0, 2, 3, 1)   # O,I,H,W -> O,H,W,I
        elif k.endswith('.w') and v.ndim == 3: v = v.transpose(0, 2, 1)    # O,I,K -> O,K,I
        w[k] = v
    return w


def load(path):
    return _prep(mx.load(path))


def load_gguf(path):
    from gguf import GGUFReader
    return _prep({t.name: np.asarray(t.data).reshape([int(d) for d in reversed(t.shape)]) for t in GGUFReader(path).tensors})


def _pool(x, a, b, op):  # x [B, H, W, C], window (a, b) with stride = window
    B, H, W, C = x.shape
    x = x.reshape(B, H // a, a, W // b, b, C)
    return x.max(axis=(2, 4)) if op == 'max' else x.mean(axis=(2, 4))


def _c2(w, n, x, k=3):
    return mx.maximum(mx.conv2d(x, w[n + '.w'], padding=k // 2) + w[n + '.b'], 0)


def _lin(w, n, x):
    return x @ w[n + '.w'].T + w[n + '.b']


def forward(w, spec):
    """spec [n, 160, 256] -> tempo logits [n, 256], key logits [n, 24], mood z-scores [n, 56], genre logits [n, 16],
    embedding [n, 960], as numpy arrays (same outputs as the ONNX model)."""
    x = mx.array(np.asarray(spec, np.float32))[..., None]           # NHWC [n, 160, 256, 1]
    x = x * w['inorm'][0] + w['inorm'][1]
    h = _c2(w, 'stem', x)
    t = _pool(h, 8, 1, 'max'); t = _c2(w, 't2d.1', t)
    t = _pool(t, 4, 1, 'max'); t = _c2(w, 't2d.3', t)
    t = _pool(t, 5, 1, 'max')[:, 0]                                  # [n, 256, 48]
    for i, d in enumerate((1, 2, 4, 8, 16, 32)):
        y = mx.maximum(mx.conv1d(t, w[f'tcn.{i}.w'], padding=2 * d, dilation=d) + w[f'tcn.{i}.b'], 0)
        t = y if i == 0 else t + y
    tempo = _lin(w, 'tempo', t.mean(axis=1))
    k = _pool(h, 1, 8, 'mean')
    k = _c2(w, 'k2d.1', k); k = _c2(w, 'k2d.2', k); k = _c2(w, 'k2d.3', k, 1)
    k = k.mean(axis=2).transpose(0, 2, 1).reshape(k.shape[0], -1)   # PyTorch order: channel-major [n, 8*160]
    key = _lin(w, 'key.2', mx.maximum(_lin(w, 'key.0', k), 0))
    g = _pool(h, 4, 4, 'max'); g = _c2(w, 'g2d.1', g)
    g = _pool(g, 2, 2, 'max'); g = _c2(w, 'g2d.3', g)
    g = _pool(g, 2, 2, 'max'); g = _c2(w, 'g2d.5', g)
    g = _pool(g, 2, 2, 'max'); g = _c2(w, 'g2d.7', g); g = _c2(w, 'g2d.8', g)
    g = mx.maximum(_lin(w, 'gfc', mx.concatenate([g.mean(axis=(1, 2)), g.max(axis=(1, 2))], 1)), 0)
    e = _lin(w, 'emb', g)
    e = e / mx.maximum(mx.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    mood = (e @ w['text'].T - w['mood_mu']) / w['mood_sd']
    out = [tempo, key, mood, _lin(w, 'genre', g), e]
    mx.eval(out)
    return [np.array(o) for o in out]
