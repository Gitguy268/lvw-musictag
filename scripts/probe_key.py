"""Key probe: train on synthetic clips only, then score key (and tempo) on the dev set. Not the release model."""
import json, sys, time, torch, torch.nn.functional as F
sys.path.insert(0, '.')
import train, labels as L; import eval as evaluate
from model import MusicTag

steps, bs = int(sys.argv[1]), 64
m = MusicTag().to(train.DEV)
dl = torch.utils.data.DataLoader(train.Synth(steps * bs), bs, num_workers=4)
opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=.05)
t0 = time.time()
for step, (x, bpm, key, *_) in enumerate(dl, 1):
    x, bpm, key = x.to(train.DEV), bpm.to(train.DEV).float(), key.to(train.DEV)
    m.train(); tl, kl, *_ = m(x)
    loss = -(train.tempo_target(bpm) * tl.log_softmax(1)).sum(1).mean() + F.cross_entropy(kl, key, ignore_index=-100)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 250 == 0: print(step, round(time.time() - t0), round(loss.item(), 3), flush=True)
    if step >= steps: break
torch.save(m.state_dict(), 'runs/probe_key.pt')
m.eval(); r = L.mtg_key_refs()
print(evaluate.tempo_key(m, 'gs-mtg-key', 'gs-mtg-key', {'beatport': {k: v['bpm'] for k, v in r.items() if v.get('bpm')}},
                         {k: v['key'] for k, v in r.items() if v.get('key') is not None}))
