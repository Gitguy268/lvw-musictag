"""Export a trained checkpoint.

python export.py <ckpt> <outdir>
  <outdir>/lvw-musictag.onnx       browser / onnxruntime (input spec [n,1,160,256])
  <outdir>/lvw-musictag.bin        Go port: JSON header line + little-endian float16 tensors, batchnorm folded
  <outdir>/model.safetensors       PyTorch weights
  <outdir>/lvw-musictag.fp16.onnx  same, float16 weights (float32 in/out)
  <outdir>/lvw-musictag.int8.onnx  same, static int8 QDQ, calibrated on FMA training crops
  <outdir>/openvino/               OpenVINO IR (fp16-compressed weights)
  <outdir>/lvw-musictag-mlx.safetensors + mlx_musictag.py   MLX (Apple silicon)
  <outdir>/lvw-musictag.gguf       ggml/GGUF weights container (same tensors as the Go port, float32).
                                   llama.cpp has no graph for this CNN: load it with mlx_musictag.load_gguf
                                   or your own ggml code.
  <outdir>/labels.json             key, mood and genre names in output order
  <outdir>/parity.json             each format against PyTorch on real FMA crops, and file sizes
"""
import glob, json, os, shutil, sys
import numpy as np, torch
from safetensors.torch import save_file
import tags
from model import MusicTag, bpm_of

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


def real_crops(n, skip=0):
    """Centre 10.24 s crop of FMA tracks (training data, CC BY / CC0) as [n, 1, 160, 256]."""
    fs = sorted(glob.glob('data/fma/spec/*.npy'))[skip:skip + n]
    out = []
    for f in fs:
        S = np.load(f, mmap_mode='r'); a = max(0, (S.shape[1] - 256) // 2)
        out.append(np.pad(np.asarray(S[:, a:a + 256], np.float32), ((0, 0), (0, max(0, 256 - S.shape[1] + a)))))
    return np.stack(out)[:, None]


def compare(ref, got, exact):
    """max abs diff per output, plus top-1 agreement (tempo, key, genre) and embedding cosine."""
    names = ['tempo', 'key', 'mood', 'genre', 'embedding']
    r = {f'{n}_max_abs': float(np.abs(a - b).max()) for n, a, b in zip(names, ref, got)}
    ba, bb = (bpm_of(torch.from_numpy(np.asarray(o[0], np.float32))).numpy() for o in (ref, got))
    r['bpm_within_4pct'] = float((np.abs(ba - bb) <= .04 * ba).mean())  # the tempo gate's own tolerance
    for n, j in (('key', 1), ('genre', 3)):
        r[f'{n}_top1_agree'] = float((ref[j].argmax(1) == got[j].argmax(1)).mean())
    e1, e2 = ref[4], got[4] / np.linalg.norm(got[4], axis=1, keepdims=True)
    r['embedding_cos_min'] = float((e1 * e2).sum(1).min())
    tol = 1e-3 if exact else None
    ok = all(r[f'{n}_max_abs'] < tol for n in names) if exact else \
        (r['key_top1_agree'] >= .9 and r['bpm_within_4pct'] >= .9 and r['embedding_cos_min'] > .97)
    r['ok'] = bool(ok)
    return r


def onnx_variants(out, x_cal):
    import onnx
    from onnxconverter_common import float16
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    src = f'{out}/lvw-musictag.onnx'
    # the converter leaves the text-matrix initializer fp32, so the mood MatMul stays fp32
    m16 = float16.convert_float_to_float16(onnx.load(src), keep_io_types=True, node_block_list=['/MatMul'])
    onnx.save(m16, f'{out}/lvw-musictag.fp16.onnx')

    class Cal(CalibrationDataReader):
        def __init__(self): self.it = iter([{'spec': x_cal[i:i + 8]} for i in range(0, len(x_cal), 8)])
        def get_next(self): return next(self.it, None)
    pre = f'{out}/.pre.onnx'
    quant_pre_process(src, pre)
    quantize_static(pre, f'{out}/lvw-musictag.int8.onnx', Cal(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    os.remove(pre)


def openvino_ir(out):
    import openvino as ov
    os.makedirs(f'{out}/openvino', exist_ok=True)
    ov.save_model(ov.convert_model(f'{out}/lvw-musictag.onnx'), f'{out}/openvino/lvw-musictag.xml', compress_to_fp16=True)


def run_openvino(out, x):
    import openvino as ov
    # FP16 arithmetic can overflow the embedding norm on Apple silicon. Keep FP16 weights.
    c = ov.Core().compile_model(f'{out}/openvino/lvw-musictag.xml', 'CPU', {'INFERENCE_PRECISION_HINT': 'f32'})
    r = c(x)
    return [r[c.output(n)] for n in ('tempo', 'key', 'mood', 'genre', 'embedding')]


def write_gguf(t, path, meta):
    import gguf
    w = gguf.GGUFWriter(path, 'lvw-musictag')
    w.add_name('LvW-MusicTag'); w.add_string('lvw-musictag.labels_json', json.dumps(meta))
    for k, v in t.items(): w.add_tensor(k, v.numpy().astype(np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


if __name__ == '__main__':
    ckpt, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    m = MusicTag().eval()
    m.load_state_dict(torch.load(ckpt, map_location='cpu'))
    x = torch.from_numpy(real_crops(16, skip=64))  # parity inputs; calibration uses the first 64 tracks
    torch.onnx.export(m, x[:4], f'{out}/lvw-musictag.onnx', input_names=['spec'],
                      output_names=['tempo', 'key', 'mood', 'genre', 'embedding'], dynamic_axes={'spec': {0: 'n'}},
                      opset_version=17, dynamo=False)
    with torch.no_grad(): ref = [o.numpy() for o in m(x)]
    meta = dict(keys=KEYS, moods=tags.MOODS, genres=tags.GENRES, bpm_min=30, bpm_bins=256, sample_rate=16000,
                n_fft=2048, hop=640, bins=160, frames=256, crops=4)
    json.dump(meta, open(f'{out}/labels.json', 'w'), indent=1)
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, f'{out}/model.safetensors')
    gt = go_tensors(m)
    write_bin(gt, f'{out}/lvw-musictag.bin')
    onnx_variants(out, real_crops(64))
    openvino_ir(out)
    save_file({k: v.contiguous() for k, v in gt.items()}, f'{out}/lvw-musictag-mlx.safetensors')
    shutil.copy('mlx_musictag.py', f'{out}/mlx_musictag.py')
    write_gguf(gt, f'{out}/lvw-musictag.gguf', meta)

    import onnxruntime as ort
    import mlx_musictag as M
    xn = x.numpy()
    sess = lambda f: ort.InferenceSession(f'{out}/{f}', providers=['CPUExecutionProvider']).run(None, {'spec': xn})
    rep = {'onnx_fp32': compare(ref, sess('lvw-musictag.onnx'), True),
           'onnx_fp16': compare(ref, sess('lvw-musictag.fp16.onnx'), False),
           'onnx_int8': compare(ref, sess('lvw-musictag.int8.onnx'), False),
           'openvino_fp16': compare(ref, run_openvino(out, xn), False),
           'mlx': compare(ref, M.forward(M.load(f'{out}/lvw-musictag-mlx.safetensors'), xn[:, 0]), True),
           'gguf_via_mlx': compare(ref, M.forward(M.load_gguf(f'{out}/lvw-musictag.gguf'), xn[:, 0]), True)}
    size = lambda p: sum(os.path.getsize(f) for f in glob.glob(p))
    rep['sizes_bytes'] = {f: size(f'{out}/{f}') for f in sorted(os.listdir(out)) if f != 'parity.json'}
    rep['sizes_bytes']['openvino'] = size(f'{out}/openvino/*')
    rep['ckpt'], rep['n_crops'] = ckpt, len(xn)
    rep['openvino_inference_precision_hint'] = 'f32'
    json.dump(rep, open(f'{out}/parity.json', 'w'), indent=1)
    for k, v in rep.items():
        if isinstance(v, dict) and 'ok' in v:
            print(k, 'OK' if v['ok'] else 'FAIL', {a: round(b, 6) for a, b in v.items() if a != 'ok'})
    print(rep['sizes_bytes'])
    assert rep['onnx_fp32']['ok'] and rep['mlx']['ok'] and rep['gguf_via_mlx']['ok'], 'exact formats must match'
    bad = [k for k, v in rep.items() if isinstance(v, dict) and v.get('ok') is False]
    if bad: print('WARNING: lossy formats outside tolerance:', bad, '(see parity.json)')
