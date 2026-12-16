"""LvW-MusicTag front end, version 1. The JS (js/musictag.js) and Go (needle) ports must match this exactly.

PCM: mono float32 at 16 kHz in [-1, 1].
Frames: frame i covers samples [i*HOP, i*HOP + NFFT); only whole frames (no padding, no centring).
Spectrum: periodic Hann window, |rfft|^2 (bins 0..1024, 7.8125 Hz apart).
Filterbank: 160 triangular filters, 24 per octave, centred at 65.406 Hz * 2^(j/24) (C2 up to ~6.45 kHz).
  Each filter reaches the neighbouring centres, widened to at least +-1 FFT bin, and its weights sum to 1.
  Log-frequency rather than mel: the key head needs semitone resolution and pitch-shift augmentation
  becomes an exact shift by 2 bins per semitone.
Output: log(1 + filterbank power), shape [160, frames], 25 frames per second.
"""
import subprocess
import numpy as np

SR, NFFT, HOP, NBINS, BPO, FMIN = 16000, 2048, 640, 160, 24, 65.406
FPS = SR / HOP  # 25


def filterbank():
    df = SR / NFFT
    f = np.arange(NFFT // 2 + 1) * df
    w = np.zeros((NBINS, f.size), np.float64)
    for j in range(NBINS):
        c = FMIN * 2 ** (j / BPO)
        lo, hi = c * 2 ** (-1 / BPO), c * 2 ** (1 / BPO)
        lo, hi = min(lo, c - df), max(hi, c + df)
        w[j] = np.maximum(0, np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)))
        w[j] /= w[j].sum()
    return w.astype(np.float32)


FB = filterbank()
WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)).astype(np.float32)


def spectrogram(pcm):
    pcm = np.asarray(pcm, np.float32)
    n = 1 + (len(pcm) - NFFT) // HOP if len(pcm) >= NFFT else 0
    if n == 0: return np.zeros((NBINS, 0), np.float32)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    p = np.abs(np.fft.rfft(pcm[idx] * WINDOW, axis=1)) ** 2
    return np.log1p(FB @ p.T.astype(np.float32)).astype(np.float32)


def decode(path, max_sec=None):
    """Any file ffmpeg reads -> mono 16 kHz float32."""
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-i', str(path)] + (['-t', str(max_sec)] if max_sec else []) + \
          ['-ac', '1', '-ar', str(SR), '-f', 'f32le', '-']
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


if __name__ == '__main__':
    assert np.allclose(FB.sum(1), 1, atol=1e-5) and (FB > 0).sum(1).min() >= 2
    t = np.arange(SR * 3) / SR
    s = spectrogram(0.5 * np.sin(2 * np.pi * 440 * t))
    assert s.shape == (NBINS, 1 + (SR * 3 - NFFT) // HOP)
    assert abs(s[:, 10].argmax() - round(BPO * np.log2(440 / FMIN))) <= 0, s[:, 10].argmax()  # A4 lands on its bin
    print('ok', s.shape)
