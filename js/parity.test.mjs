// node js/parity.test.mjs <model.onnx>: the JS front end and output decoding match Python (tests/parity).
import { readFileSync } from 'fs';
import * as mt from './musictag.ts';
const dir = new URL('../tests/parity/', import.meta.url);
const f32 = n => { const b = readFileSync(new URL(n + '.f32', dir)); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); };
const meta = JSON.parse(readFileSync(new URL('meta.json', dir)));
const pcm = f32('pcm'), crops = f32('crops');
const starts = mt.cropStarts(mt.frameCount(pcm.length));
if (JSON.stringify(starts) !== JSON.stringify(meta.starts)) throw new Error(`crop starts ${starts} vs ${meta.starts}`);
let worst = 0;
starts.forEach((s, c) => {
  const S = mt.spectrogram(pcm, s, mt.NFRAMES), o = c * mt.NBINS * mt.NFRAMES;
  for (let i = 0; i < S.length; i++) worst = Math.max(worst, Math.abs(S[i] - crops[o + i]));
});
console.log('spectrogram max abs diff', worst.toExponential(2));
if (worst > 1e-3) throw new Error('spectrogram mismatch');
if (process.argv[2]) {
  const ort = await import('onnxruntime-web');
  ort.env.wasm.numThreads = 1;
  const session = await ort.InferenceSession.create(readFileSync(process.argv[2]));
  const t = performance.now();
  const res = await mt.analyze(ort, session, pcm);
  console.log('analyze', (performance.now() - t).toFixed(0), 'ms', res.bpm, res.key, res.moods[0].tag, res.genres[0].genre);
  const out = await session.run({ spec: new ort.Tensor('float32', crops, [starts.length, 1, 160, 256]) });
  let d = 0;
  for (const k of ['tempo', 'key', 'mood', 'genre']) { const ref = f32(k); out[k].data.forEach((v, i) => { d = Math.max(d, Math.abs(v - ref[i])); }); }
  console.log('model max abs diff', d.toExponential(2));
  if (d > 1e-3) throw new Error('model mismatch');
}
const beats = mt.beatGrid(pcm, 120);
const step = beats[1] - beats[0];
if (Math.abs(step - 0.5) > 1e-6) throw new Error('beat step ' + step);
console.log('beats', beats.length, 'first', beats[0].toFixed(3), 'ok');
