"""Gate baseline: librosa.beat.beat_track with defaults on GiantSteps tempo."""
import json, sys
from multiprocessing import Pool
import librosa, numpy as np
import gs

def run(tid):
    y, sr = librosa.load(f'{gs.ROOT}/gs-tempo/audio/{tid}.mp3')
    t, _ = librosa.beat.beat_track(y=y, sr=sr)
    return tid, float(np.atleast_1d(t)[0])

if __name__ == '__main__':
    v2, v1 = gs.tempo_refs('v2'), gs.tempo_refs('v1')
    with Pool(8) as p: est = dict(p.map(run, sorted(v2)))
    ids = sorted(v2)
    res = {'librosa': librosa.__version__, 'n': len(ids),
           'acc1_v2': gs.acc1([est[i] for i in ids], [v2[i] for i in ids]),
           'acc2_v2': gs.acc2([est[i] for i in ids], [v2[i] for i in ids]),
           'acc1_v1': gs.acc1([est[i] for i in ids], [v1[i] for i in ids]),
           'acc2_v1': gs.acc2([est[i] for i in ids], [v1[i] for i in ids])}
    json.dump({'summary': res, 'est': est}, open('artifacts/librosa_gs_tempo.json', 'w'), indent=1)
    print(res)
