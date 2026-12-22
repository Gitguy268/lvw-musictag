"""Train LvW-MusicTag on FMA CC BY / CC0 tracks with teacher labels.

python train.py pack            data/fma/frames.npy [frames, 160] float16 + data/fma/index.json
python train.py run <name>      runs/<name>/{best.pt, log.jsonl}
python train.py relabel         key labels from runs/main/best.pt, most confident half -> data/fma/labels_key2.json
python train.py key <name>      retrain only the key branch on those labels -> runs/<name>/best.pt (last step)

Targets per 10.24 s crop: tempo (DSP teacher, labelled tracks only), key (DSP teacher), FMA genres (metadata),
CLAP2 embedding of that crop (mood/theme comes from it through the fixed caption matrix).
Augmentation adjusts labels: time-stretch by r multiplies the tempo, a shift of s semitones (2 bins each)
rotates the key.
"""
import json, math, os, random, sys, time
import numpy as np, torch, torch.nn.functional as F
import labels as L, tags
from model import MusicTag, NBINS, NFRAMES, BPM_MIN, N_BPM, EMB, bpm_of

D = 'data/fma'
CROP_FR = 256  # 10.24 s at 25 fps, same grid as clap.py
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'


def pack():
    ok = [r['id'] for r in map(json.loads, open(f'{D}/prep.jsonl')) if 'err' not in r]
    ok = [i for i in ok if os.path.exists(f'{D}/clap/{i}.npy')]
    n = {i: np.load(f'{D}/spec/{i}.npy', mmap_mode='r').shape[1] for i in ok}
    out = np.lib.format.open_memmap(f'{D}/frames.npy', 'w+', np.float16, (sum(n.values()), NBINS))
    idx, o = {}, 0
    for i in ok:
        out[o:o + n[i]] = np.load(f'{D}/spec/{i}.npy').T
        idx[i] = [o, n[i]]; o += n[i]
    out.flush(); json.dump(idx, open(f'{D}/index.json', 'w'))
    print('packed', len(idx), o)


def make_labels(ids):
    import pandas as pd
    g = pd.read_csv('raw/fma/metadata/genres.csv', index_col=0)
    man = {str(r['id']): r for r in map(json.loads, open('data/fma_manifest.jsonl'))}
    out = {}
    for i in ids:
        t = L.tempo_teacher(np.load(f'{D}/oe/{i}.npy'))
        k = L.key_teacher(np.load(f'{D}/chroma/{i}.npy'))
        top = {g.loc[g.top_level[x], 'title'] for x in man[i]['genres_all'] if x in g.index}
        out[i] = dict(bpm=t['bpm'], key=k['key'], genres=[tags.GENRES.index(x) for x in top],
                      artist=man[i]['artist'])
    ks = {r['id']: r['k'] for r in map(json.loads, open(f'{D}/clap.jsonl'))}
    for i in out: out[i]['clapk'] = ks[i]  # which 10.24 s grid crops have a CLAP2 embedding
    return out


class Crops(torch.utils.data.Dataset):
    def __init__(self, ids, lab, aug, n):
        self.ids, self.lab, self.aug, self.n = ids, lab, aug, n
        self.idx = json.load(open(f'{D}/index.json'))
        self.frames = None
        # Share the original fp16 targets so workers don't reopen a drive file for every crop.
        self.emb = torch.empty((sum(len(lab[i]['clapk']) for i in ids), EMB), dtype=torch.float16).share_memory_()
        self.offset = {}
        start = 0
        for i in ids:
            e = np.load(f'{D}/clap/{i}.npy')
            assert e.shape == (len(lab[i]['clapk']), EMB) and e.dtype == np.float16, i
            self.offset[i] = start
            self.emb[start:start + len(e)].copy_(torch.from_numpy(e))
            start += len(e)

    def __len__(self): return self.n

    def __getitem__(self, j):
        if self.frames is None: self.frames = np.load(f'{D}/frames.npy', mmap_mode='r')
        rng = random.Random(j) if not self.aug else random
        i = self.ids[rng.randrange(len(self.ids))]
        lab = self.lab[i]; o, n = self.idx[i]
        c = rng.randrange(len(lab['clapk']))
        k = lab['clapk'][c]
        r = rng.uniform(.84, 1.19) if self.aug and rng.random() < .8 else 1.0
        s = rng.randint(-5, 6) if self.aug and rng.random() < .8 else 0
        src = int(round(CROP_FR * r))
        mid = (k + .5) * CROP_FR + (rng.uniform(-12, 12) if self.aug else 0)
        a = int(np.clip(mid - src / 2, 0, max(0, n - src)))
        x = np.asarray(self.frames[o + a:o + min(n, a + src)], np.float32).T  # [160, src]
        if x.shape[1] < src: x = np.pad(x, ((0, 0), (0, src - x.shape[1])))
        if src != CROP_FR:
            t = np.linspace(0, src - 1, CROP_FR)
            i0 = np.floor(t).astype(int); i1 = np.minimum(i0 + 1, src - 1); f = (t - i0)[None]
            x = (x[:, i0] * (1 - f) + x[:, i1] * f).astype(np.float32)
        if s:
            x = np.roll(x, 2 * s, 0)
            if s > 0: x[:2 * s] = 0
            else: x[2 * s:] = 0
        bpm = lab['bpm'] * r if lab['bpm'] else -1.0
        if not BPM_MIN <= bpm <= BPM_MIN + N_BPM - 1: bpm = -1.0
        key = -100 if lab['key'] is None else (lab['key'] % 12 + s) % 12 + 12 * (lab['key'] // 12)
        gen = np.zeros(16, np.float32); gen[lab['genres']] = 1
        emb = self.emb[self.offset[i] + c].float()
        return torch.from_numpy(x[None]), bpm, key, gen, float(bool(lab['genres'])), emb, 1.0


class Synth(torch.utils.data.Dataset):
    """synth.py clips: exact key and tempo, no genre or embedding target."""
    def __init__(self, n, lo=0, hi=None):
        self.lab = json.load(open('data/synth/labels.json'))
        self.lo, self.hi, self.n, self.frames = lo, hi or len(self.lab), n, None

    def __len__(self): return self.n

    def __getitem__(self, j):
        if self.frames is None: self.frames = np.load('data/synth/frames.npy', mmap_mode='r')
        i = random.randrange(self.lo, self.hi)
        x = np.asarray(self.frames[i * CROP_FR:(i + 1) * CROP_FR], np.float32).T
        l = self.lab[i]
        return (torch.from_numpy(x[None]), l['bpm'], -100 if l['key'] is None else l['key'], np.zeros(16, np.float32),
                0.0, torch.zeros(960), 0.0)


def tempo_target(bpm):
    b = torch.arange(N_BPM, device=bpm.device) + BPM_MIN
    t = torch.exp(-.5 * ((b[None] - bpm[:, None]) / 1.0) ** 2)
    return t / t.sum(1, keepdim=True)


def run(name, steps=int(os.environ.get('STEPS', 30000)), bs=64):
    os.makedirs(f'runs/{name}', exist_ok=True)
    idx = json.load(open(f'{D}/index.json'))
    labf = f'{D}/labels.json'
    if not os.path.exists(labf): json.dump(make_labels(list(idx)), open(labf, 'w'))
    lab = json.load(open(labf))
    arts = sorted({v['artist'] for v in lab.values()}); random.Random(0).shuffle(arts)
    va_art = set(arts[:max(1, len(arts) // 20)])
    tr = [i for i in lab if lab[i]['artist'] not in va_art]; va = [i for i in lab if lab[i]['artist'] in va_art]
    print('tracks', len(tr), len(va), 'tempo labels', sum(bool(lab[i]['bpm']) for i in tr),
          'key labels', sum(lab[i]['key'] is not None for i in tr), flush=True)
    assert os.path.exists('data/synth/labels.json'), 'synthetic key/tempo clips missing: run python synth.py 12000'
    sets = [Crops(tr, lab, True, steps * bs), Synth(steps * bs // 4)]
    dl = torch.utils.data.DataLoader(torch.utils.data.ConcatDataset(sets), bs, shuffle=True, num_workers=2,
                                     persistent_workers=True)
    vdl = torch.utils.data.DataLoader(Crops(va, lab, False, 4096), 256)
    m = MusicTag().to(DEV)
    import clap
    cm, _, tok = clap.load('large'); m.text.copy_(clap.text_matrix(cm, tok).to(DEV)); del cm
    # mood z-score: per-caption mean/std of the cosine over the training tracks' CLAP2 crop embeddings, so the
    # apps' "top moods" are not just the captions with the highest baseline similarity
    if DEV == 'mps': torch.mps.empty_cache()
    text = m.text.cpu().T
    c = torch.cat([F.normalize(e.float(), dim=1) @ text for e in sets[0].emb.split(4096)])
    m.mood_mu.copy_(c.mean(0).to(DEV)); m.mood_sd.copy_(c.std(0).clamp(min=1e-4).to(DEV)); del c
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=.05)
    best, t0 = -1, time.time()
    log = open(f'runs/{name}/log.jsonl', 'a')
    for step, (x, bpm, key, gen, gm, emb, em) in enumerate(dl, 1):
        x, bpm, key, gen, gm, emb, em = (v.float().to(DEV) if v.dtype.is_floating_point else v.to(DEV)
                                         for v in (x, bpm, key, gen, gm, emb, em))
        m.train()
        tl, kl, ml, gl, e = m(x)
        tm = bpm > 0
        lt = -(tempo_target(bpm[tm]) * tl[tm].log_softmax(1)).sum(1).mean() if tm.any() else tl.sum() * 0
        lk = F.cross_entropy(kl, key, ignore_index=-100) if (key >= 0).any() else kl.sum() * 0
        lg = (F.binary_cross_entropy_with_logits(gl, gen, reduction='none').mean(1) * gm).sum() / gm.sum().clamp(min=1)
        le = ((1 - (e * F.normalize(emb, dim=1)).sum(1)) * em).sum() / em.sum().clamp(min=1)
        loss = lt + lk + lg + 4 * le
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 200 == 0:
            print(step, f'{time.time() - t0:.0f}s', 'tempo', round(lt.item(), 3), 'key', round(lk.item(), 3),
                  'genre', round(lg.item(), 3), 'emb', round(le.item(), 3), flush=True)
        if step % 2000 == 0 or step == steps:
            v = validate(m, vdl)
            v.update(step=step, time=time.time() - t0)
            log.write(json.dumps(v) + '\n'); log.flush(); print(v, flush=True)
            if v['score'] > best:
                best = v['score']; torch.save(m.state_dict(), f'runs/{name}/best.pt')
            torch.save(m.state_dict(), f'runs/{name}/last.pt')
        if step >= steps: break


@torch.no_grad()
def validate(m, vdl):
    """Crop-level agreement with the teachers on held-out FMA artists."""
    m.eval(); ta, kc, kn, tn, cos = 0, 0, 0, 0, []
    for x, bpm, key, gen, gm, emb, em in vdl:
        tl, kl, ml, gl, e = m(x.to(DEV))
        bpm, key = bpm.float().to(DEV), key.to(DEV)  # collate makes float64; MPS has none
        tm = bpm > 0
        ta += ((bpm_of(tl[tm]) - bpm[tm]).abs() <= .04 * bpm[tm]).sum().item(); tn += tm.sum().item()
        km = key >= 0
        kc += (kl[km].argmax(1) == key[km]).sum().item(); kn += km.sum().item()
        cos.append((e * F.normalize(emb.to(DEV), dim=1)).sum(1).cpu())
    r = dict(tempo_acc1=ta / max(tn, 1), key_acc=kc / max(kn, 1), emb_cos=torch.cat(cos).mean().item())
    r['score'] = r['tempo_acc1'] + r['key_acc'] + 2 * r['emb_cos']
    return r


@torch.no_grad()
def relabel():
    """Key per song from the released model: mean over 16 crops and 5 transpositions, kept for the surer half."""
    m = MusicTag().to(DEV).eval(); m.load_state_dict(torch.load('runs/main/best.pt', map_location=DEV))
    lab = json.load(open(f'{D}/labels.json')); idx = json.load(open(f'{D}/index.json'))
    fr = np.load(f'{D}/frames.npy', mmap_mode='r'); prob = {}
    for j, i in enumerate(lab, 1):
        o, n = idx[i]
        st = np.linspace(int(n * .05), max(int(n * .05), int(n * .95) - NFRAMES), 16).astype(int)
        x = [np.asarray(fr[o + a:o + min(n, a + NFRAMES)], np.float32).T for a in st]
        x = torch.from_numpy(np.stack([np.pad(c, ((0, 0), (0, NFRAMES - c.shape[1]))) for c in x])[:, None]).to(DEV)
        p = 0
        for s in range(-2, 3):
            y = torch.roll(x, 2 * s, 2)
            if s > 0: y[:, :, :2 * s] = 0
            elif s < 0: y[:, :, 2 * s:] = 0
            p = p + m(y)[1].softmax(1).mean(0).view(2, 12).roll(-s, 1).flatten() / 5
        prob[i] = p.cpu().numpy()
        if j % 500 == 0: print(j, len(lab), flush=True)
    cut = float(np.median([p.max() for p in prob.values()]))
    for i, p in prob.items(): lab[i]['key'] = int(p.argmax()) if p.max() >= cut else None
    json.dump(lab, open(f'{D}/labels_key2.json', 'w'))
    print('cut', round(cut, 3), 'labelled', sum(v['key'] is not None for v in lab.values()), 'of', len(lab))


def run_key(name, steps=int(os.environ.get('STEPS', 10000)), bs=64):
    os.makedirs(f'runs/{name}', exist_ok=True)
    lab = {i: v for i, v in json.load(open(f'{D}/labels_key2.json')).items() if v['key'] is not None}
    m = MusicTag().to(DEV); m.load_state_dict(torch.load('runs/main/best.pt', map_location=DEV))
    m.requires_grad_(False).eval()  # eval: the frozen batch norms keep their statistics
    part = [m.k2d, m.key]
    for q in part: q.requires_grad_(True).train()
    ps = [p for q in part for p in q.parameters()]
    dl = torch.utils.data.DataLoader(torch.utils.data.ConcatDataset(
        [Crops(list(lab), lab, True, steps * bs), Synth(steps * bs // 4)]), bs, shuffle=True, num_workers=3)
    opt = torch.optim.AdamW(ps, 1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.05)
    t0 = time.time()
    for step, (x, _, key, *_) in enumerate(dl, 1):
        h = m.stem(m.inorm(x.to(DEV)))
        loss = F.cross_entropy(m.key(m.k2d(h).mean(3).flatten(1)), key.to(DEV), ignore_index=-100)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 200 == 0: print(step, f'{time.time() - t0:.0f}s', 'key', round(loss.item(), 3), flush=True)
        if step >= steps: break
    torch.save(m.state_dict(), f'runs/{name}/best.pt')


if __name__ == '__main__':
    if sys.argv[1] == 'pack': pack()
    elif sys.argv[1] == 'relabel': relabel()
    elif sys.argv[1] == 'key': run_key(sys.argv[2])
    else: run(sys.argv[2])
