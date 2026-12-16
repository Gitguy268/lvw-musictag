"""LvW-MusicTag: one CNN over a 10.24 s log-frequency spectrogram [1, 160, 256] with three heads.

stem (shared) -> tempo branch (collapse frequency, dilated temporal convs) -> 256 BPM bins (30..285)
              -> key branch (collapse time, keep pitch) -> 24 keys
              -> tag branch (2D pyramid) -> 960-d CLAP2-space embedding -> 56 mood/theme scores (fixed text
                 matrix) + 16 FMA genre logits
Only conv / batchnorm / relu / pooling / linear, so the Go port in needle stays small.
"""
import torch, torch.nn as nn, torch.nn.functional as F

NBINS, NFRAMES = 160, 256
BPM_MIN, N_BPM = 30, 256
N_KEY, N_MOOD, N_GENRE, EMB = 24, 56, 16, 960


def cbr(i, o, k=3, d=1, conv=nn.Conv2d):
    return nn.Sequential(conv(i, o, k, padding=d * (k // 2), dilation=d, bias=False),
                         (nn.BatchNorm2d if conv is nn.Conv2d else nn.BatchNorm1d)(o), nn.ReLU(inplace=True))


class MusicTag(nn.Module):
    def __init__(self):
        super().__init__()
        self.inorm = nn.BatchNorm2d(1)
        self.stem = cbr(1, 16)
        # tempo: keep 25 fps time resolution, fold frequency away
        self.t2d = nn.Sequential(nn.MaxPool2d((8, 1)), cbr(16, 32), nn.MaxPool2d((4, 1)), cbr(32, 48), nn.MaxPool2d((5, 1)))
        self.tcn = nn.ModuleList([cbr(48 if d == 1 else 64, 64, 5, d, nn.Conv1d) for d in (1, 2, 4, 8, 16, 32)])
        self.tempo = nn.Linear(64, N_BPM)
        # key: average time away early, keep all 160 pitch bins, dense layer sees absolute pitch
        self.k2d = nn.Sequential(nn.AvgPool2d((1, 8)), cbr(16, 24), cbr(24, 24), cbr(24, 8, 1))
        self.key = nn.Sequential(nn.Linear(8 * NBINS, 64), nn.ReLU(inplace=True), nn.Linear(64, N_KEY))
        # tags: 2D pyramid from 40 x 64 down to 5 x 8 (mood and genre do not need fine resolution)
        self.g2d = nn.Sequential(nn.MaxPool2d(4), cbr(16, 48), nn.MaxPool2d(2), cbr(48, 96), nn.MaxPool2d(2), cbr(96, 192),
                                 nn.MaxPool2d(2), cbr(192, 256), cbr(256, 256))
        self.gfc = nn.Sequential(nn.Linear(512, 512), nn.ReLU(inplace=True))
        self.emb = nn.Linear(512, EMB)
        self.genre = nn.Linear(512, N_GENRE)
        # mood = cos(embedding, caption embedding) as a z-score over the training set; text matrix fixed from CLAP2
        self.register_buffer('text', torch.zeros(N_MOOD, EMB))
        self.register_buffer('mood_mu', torch.zeros(N_MOOD))
        self.register_buffer('mood_sd', torch.ones(N_MOOD))

    def forward(self, x):
        """x [B, 1, 160, 256] -> tempo logits [B, 256], key logits [B, 24], mood z-scores [B, 56],
        genre logits [B, 16], embedding [B, 960] (unit length)."""
        h = self.stem(self.inorm(x))
        t = self.t2d(h).flatten(1, 2)  # [B, 48, 256]
        for i, blk in enumerate(self.tcn):
            t = blk(t) if i == 0 else t + blk(t)
        tempo = self.tempo(t.mean(2))
        key = self.key(self.k2d(h).mean(3).flatten(1))
        g = self.g2d(h)
        g = self.gfc(torch.cat([g.mean((2, 3)), g.amax((2, 3))], 1))
        e = F.normalize(self.emb(g), dim=1)
        mood = (e @ self.text.T - self.mood_mu) / self.mood_sd
        return tempo, key, mood, self.genre(g), e


def bpm_of(logits):
    """Softmax-weighted mean over +-2 bins around the top bin, in BPM."""
    p = logits.softmax(-1)
    i = p.argmax(-1, keepdim=True)
    idx = (i + torch.arange(-2, 3, device=p.device)).clamp(0, N_BPM - 1)
    w = p.gather(-1, idx)
    return BPM_MIN + (w * idx).sum(-1) / w.sum(-1)


if __name__ == '__main__':
    m = MusicTag().eval()
    n = sum(p.numel() for p in m.parameters())
    out = m(torch.randn(2, 1, NBINS, NFRAMES))
    assert [o.shape[1] for o in out] == [N_BPM, N_KEY, N_MOOD, N_GENRE, EMB]
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc: m(torch.randn(1, 1, NBINS, NFRAMES))
        print('GMAC per crop', round(fc.get_total_flops() / 2e9, 3))
    except Exception as e: print(e)
    print('params', n, 'MB fp32', round(n * 4 / 2 ** 20, 2))
