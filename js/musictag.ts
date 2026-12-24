// LvW-MusicTag in the browser: the front end of features.py, crop selection, output decoding, model loading
// and a beat grid for snapping. Pass in onnxruntime-web (`import * as ort from 'onnxruntime-web/wasm'`).
// Copied as-is into apps that use it; the source is https://github.com/Gitguy268/lvw-musictag (Apache-2.0).
export const SR = 16000,
  NFFT = 2048,
  HOP = 640,
  NBINS = 160,
  NFRAMES = 256,
  BPM_MIN = 30,
  NCROPS = 4;
const NOTES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];
export const KEYS = [...NOTES.map((n) => n + ' major'), ...NOTES.map((n) => n + ' minor')];
export const MOODS = [
  'action',
  'adventure',
  'advertising',
  'background',
  'ballad',
  'calm',
  'children',
  'christmas',
  'commercial',
  'cool',
  'corporate',
  'dark',
  'deep',
  'documentary',
  'drama',
  'dramatic',
  'dream',
  'emotional',
  'energetic',
  'epic',
  'fast',
  'film',
  'fun',
  'funny',
  'game',
  'groovy',
  'happy',
  'heavy',
  'holiday',
  'hopeful',
  'inspiring',
  'love',
  'meditative',
  'melancholic',
  'melodic',
  'motivational',
  'movie',
  'nature',
  'party',
  'positive',
  'powerful',
  'relaxing',
  'retro',
  'romantic',
  'sad',
  'sexy',
  'slow',
  'soft',
  'soundscape',
  'space',
  'sport',
  'summer',
  'trailer',
  'travel',
  'upbeat',
  'uplifting',
];
export const GENRES = [
  'Blues',
  'Classical',
  'Country',
  'Easy Listening',
  'Electronic',
  'Experimental',
  'Folk',
  'Hip-Hop',
  'Instrumental',
  'International',
  'Jazz',
  'Old-Time / Historic',
  'Pop',
  'Rock',
  'Soul-RnB',
  'Spoken',
];

export interface MusicTagResult {
  bpm: number;
  key: string;
  keyIndex: number;
  keyConfidence: number;
  /** Best first; scores are z-scores, so above about 1 is a clear tag. */
  moods: { tag: string; score: number }[];
  genres: { genre: string; p: number }[];
}
type Tensor = { data: ArrayLike<number> };
type Outputs = Record<'tempo' | 'key' | 'mood' | 'genre', Tensor>;
type Ort = typeof import('onnxruntime-web/wasm');
type Session = import('onnxruntime-web/wasm').InferenceSession;

// The model and the onnxruntime-web runtime are downloaded on first use and checked against these hashes.
// The model URL names an exact Hub revision, so a new upload cannot break the hash check.
export const MODEL_URL =
  'https://huggingface.co/Lucasgitguy-co/LvW-MusicTag/resolve/78af4e832612d8f6258c7ebc123cbe93acf700cd/lvw-musictag.onnx';
export const MODEL_SHA256 = '2edac35f99d84fc55f4fad833c54af46132562cb472a8befd18107868e07907d';
export const WASM_URL =
  'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm';
export const WASM_SHA256 = '4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d';

/** Downloads url and refuses it unless its SHA-256 is sha256 (hex). */
export async function fetchVerified(url: string, sha256: string): Promise<ArrayBuffer> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const buf = await res.arrayBuffer();
  const hex = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', buf)), (b) =>
    b.toString(16).padStart(2, '0'),
  ).join('');
  if (hex !== sha256) throw new Error(`${url}: unexpected SHA-256 ${hex}`);
  return buf;
}

/**
 * A session on one thread (pages opened from file:// cannot use threads). Pass the runtime from
 * fetchVerified(WASM_URL, WASM_SHA256), or leave it out when the app ships onnxruntime-web's own .wasm.
 */
export async function createSession(
  ort: Ort,
  model: ArrayBuffer,
  wasm?: ArrayBuffer,
): Promise<Session> {
  ort.env.wasm.numThreads = 1;
  if (wasm) ort.env.wasm.wasmBinary = wasm;
  return ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ['wasm'] });
}

// 160 triangular filters, 24 per octave from 65.406 Hz, each at least +-1 FFT bin wide, weights summing to 1.
// Stored sparse: first bin and weights per filter.
const FB = ((): { first: number; w: Float32Array }[] => {
  const df = SR / NFFT,
    out: { first: number; w: Float32Array }[] = [];
  for (let j = 0; j < NBINS; j++) {
    const c = 65.406 * 2 ** (j / 24);
    const lo = Math.min(c * 2 ** (-1 / 24), c - df),
      hi = Math.max(c * 2 ** (1 / 24), c + df);
    const w: number[] = [];
    let first = -1,
      sum = 0;
    for (let k = 0; k <= NFFT / 2; k++) {
      const f = k * df,
        v = Math.max(0, Math.min((f - lo) / (c - lo), (hi - f) / (hi - c)));
      if (v > 0) {
        if (first < 0) first = k;
        w.push(v);
        sum += v;
      } else if (first >= 0) break;
    }
    out.push({ first, w: Float32Array.from(w, (v) => v / sum) });
  }
  return out;
})();
const WIN = Float32Array.from(
  { length: NFFT },
  (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / NFFT),
);

// In-place radix-2 complex FFT.
function fft(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const r = re[i]!,
        m = im[i]!;
      re[i] = re[j]!;
      re[j] = r;
      im[i] = im[j]!;
      im[j] = m;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len,
      wr = Math.cos(a),
      wi = Math.sin(a);
    for (let i = 0; i < n; i += len) {
      let cr = 1,
        ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const p = i + k,
          q = p + len / 2;
        const tr = re[q] * cr - im[q] * ci,
          ti = re[q] * ci + im[q] * cr;
        re[q] = re[p] - tr;
        im[q] = im[p] - ti;
        re[p] += tr;
        im[p] += ti;
        const nr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = nr;
      }
    }
  }
}

export const frameCount = (n: number): number => (n >= NFFT ? 1 + Math.floor((n - NFFT) / HOP) : 0);

// Frames [start, start+count) as log(1 + filterbank power), layout [bin][frame] (row-major [160, count]).
// Frames past the end of the audio stay 0, like the zero padding in evaluate.py.
export function spectrogram(pcm: Float32Array, start: number, count: number): Float32Array {
  const out = new Float32Array(NBINS * count),
    re = new Float64Array(NFFT),
    im = new Float64Array(NFFT);
  const total = frameCount(pcm.length);
  for (let t = 0; t < count && start + t < total; t++) {
    const o = (start + t) * HOP;
    for (let n = 0; n < NFFT; n++) {
      re[n] = pcm[o + n] * WIN[n];
      im[n] = 0;
    }
    fft(re, im);
    for (let j = 0; j < NBINS; j++) {
      const { first, w } = FB[j];
      let s = 0;
      for (let k = 0; k < w.length; k++) {
        const b = first + k;
        s += w[k] * (re[b] * re[b] + im[b] * im[b]);
      }
      out[j * count + t] = Math.log1p(s);
    }
  }
  return out;
}

// Same crops as evaluate.py: NCROPS windows spread over the middle 90% of the song.
export function cropStarts(total: number, k = NCROPS): number[] {
  const a = Math.floor(total * 0.05),
    b = Math.floor(total * 0.95) - NFRAMES;
  if (b <= a) return [Math.max(0, Math.floor((total - NFRAMES) / 2))];
  return Array.from({ length: k }, (_, i) => Math.floor(a + ((b - a) * i) / (k - 1)));
}

const softmax = (x: ArrayLike<number>, o: number, n: number): Float64Array => {
  let m = -Infinity,
    s = 0;
  for (let i = 0; i < n; i++) m = Math.max(m, x[o + i]);
  const p = new Float64Array(n);
  for (let i = 0; i < n; i++) s += p[i] = Math.exp(x[o + i] - m);
  return p.map((v) => v / s);
};

// Turns raw model outputs for n crops into one result per song.
export function decode(out: Outputs, n: number): MusicTagResult {
  const tp = new Float64Array(256),
    kp = new Float64Array(24),
    mood = new Float64Array(56),
    gen = new Float64Array(16);
  for (let c = 0; c < n; c++) {
    softmax(out.tempo.data, c * 256, 256).forEach((v, i) => {
      tp[i] += v / n;
    });
    softmax(out.key.data, c * 24, 24).forEach((v, i) => {
      kp[i] += v / n;
    });
    for (let i = 0; i < 56; i++) mood[i] += out.mood.data[c * 56 + i] / n;
    for (let i = 0; i < 16; i++) gen[i] += 1 / (1 + Math.exp(-out.genre.data[c * 16 + i])) / n;
  }
  let top = 0;
  tp.forEach((v, i) => {
    if (v > tp[top]) top = i;
  });
  let ws = 0,
    wi = 0; // weighted mean over +-2 bins, like model.bpm_of
  for (let i = Math.max(0, top - 2); i <= Math.min(255, top + 2); i++) {
    ws += tp[i];
    wi += tp[i] * i;
  }
  let k = 0;
  kp.forEach((v, i) => {
    if (v > kp[k]) k = i;
  });
  return {
    bpm: Math.round((BPM_MIN + wi / ws) * 10) / 10,
    key: KEYS[k],
    keyIndex: k,
    keyConfidence: kp[k],
    moods: MOODS.map((tag, i) => ({ tag, score: mood[i] })).sort((a, b) => b.score - a.score),
    genres: GENRES.map((genre, i) => ({ genre, p: gen[i] })).sort((a, b) => b.p - a.p),
  };
}

// pcm: mono Float32Array at 16 kHz. Returns {bpm, key, keyIndex, keyConfidence, moods, genres}.
export async function analyze(
  ort: Ort,
  session: Session,
  pcm: Float32Array,
): Promise<MusicTagResult> {
  const starts = cropStarts(frameCount(pcm.length));
  const x = new Float32Array(starts.length * NBINS * NFRAMES);
  starts.forEach((s, i) => x.set(spectrogram(pcm, s, NFRAMES), i * NBINS * NFRAMES));
  const out = await session.run({
    spec: new ort.Tensor('float32', x, [starts.length, 1, NBINS, NFRAMES]),
  });
  return decode(out as unknown as Outputs, starts.length);
}

// Browser only: any audio the browser can decode -> mono 16 kHz Float32Array.
export async function decodeToPCM(arrayBuffer: ArrayBuffer): Promise<Float32Array> {
  const ctx = new OfflineAudioContext(1, 1, 44100);
  const buf = await ctx.decodeAudioData(arrayBuffer);
  const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(buf.duration * SR)), SR);
  const src = off.createBufferSource();
  src.buffer = buf;
  src.connect(off.destination);
  src.start();
  return (await off.startRendering()).getChannelData(0);
}

// Beat times (seconds) for a constant tempo: a spectral-flux onset envelope at 100 fps, and the phase whose
// beat grid collects the most onset strength. Good enough to snap edits to; not a full beat tracker.
export function beatGrid(pcm: Float32Array, bpm: number): number[] {
  const n = 512,
    hop = 160,
    frames = pcm.length >= n ? 1 + Math.floor((pcm.length - n) / hop) : 0;
  const re = new Float64Array(n),
    im = new Float64Array(n),
    prev = new Float64Array(n / 2 + 1);
  const oe = new Float32Array(frames);
  for (let t = 0; t < frames; t++) {
    for (let i = 0; i < n; i++) {
      re[i] = pcm[t * hop + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n));
      im[i] = 0;
    }
    fft(re, im);
    let s = 0;
    for (let k = 1; k <= n / 2; k++) {
      const m = Math.log1p(100 * Math.hypot(re[k], im[k]));
      s += Math.max(0, m - prev[k]);
      prev[k] = m;
    }
    oe[t] = s;
  }
  const period = 6000 / bpm; // frames per beat at 100 fps
  let best = 0,
    phase = 0;
  for (let p = 0; p < period; p += 0.5) {
    let s = 0;
    for (let x = p; x < frames - 1; x += period) {
      const i = Math.floor(x),
        f = x - i;
      s += oe[i] * (1 - f) + oe[i + 1] * f;
    }
    if (s > best) {
      best = s;
      phase = p;
    }
  }
  const beats: number[] = [];
  for (let x = phase; x < frames; x += period) beats.push((x * hop + n / 2) / SR);
  return beats;
}
