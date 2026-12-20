"""Layer zero distillation pilot. Requires julietta 0.2.0, gguf, numpy."""
import argparse
import hashlib
import json
from pathlib import Path
from muse_weight_io import model_io

import gguf
import julietta as jt
import numpy as np


@model_io()
def fetch(root):
    import requests
    url = ("https://huggingface.co/joaoalvarenga/Muse-Glimmer-1.5-30B-GGUF-uncensored/"
           "resolve/6f336a8c48a080c430df90e3987da1d4f4e41495/"
           "Muse-Glimmer-1.5-30B-INT4-Q4_K-uncensored.gguf")
    root.mkdir(parents=True, exist_ok=True)
    for name, start, end in [('emb.bin', 13124000, 13124000+2048*3744),
                             ('test.bin', 13124000+2048*3744, 13124000+4096*3744),
                             ('layer.bin', 1542379936, 1798397344)]:
        with (root / name).open('xb') as f:
            for pos in range(start, end, 16 << 20):
                stop = min(end, pos + (16 << 20))
                headers = {'Range': f'bytes={pos}-{stop-1}'}
                with requests.get(url, headers=headers, timeout=60, stream=True) as r:
                    expected = f'bytes {pos}-{stop-1}/15686273440'
                    if r.status_code != 206 or r.headers.get('Content-Range') != expected:
                        raise ValueError('unexpected file range')
                    data = r.raw.read(stop-pos)
                    if len(data) != stop-pos:
                        raise ValueError('incomplete range')
                    f.write(data)


def read(root, name, digest):
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(name)
    return data


def q4(data, pos, n, k):
    width = k // 256 * 144
    raw = np.frombuffer(data, np.uint8, n*width, pos).reshape(n, width)
    out = np.empty((n, k), np.float32)
    for i in range(0, n, 256):
        out[i:i+256] = gguf.dequantize(raw[i:i+256], gguf.GGMLQuantizationType.Q4_K)
    return out


def gpu(x, grad=False):
    return jt.from_numpy(np.ascontiguousarray(x), 'cuda', grad)


@model_io()
def features(root, test=False, with_input=False):
    # Independent length-one inputs. The sole value has attention probability one.
    if test:
        emb = read(root, 'test.bin', '993b158a70130326a2d67f61532649335d47e034463c13c66028cbdd1c2e4212')
    else:
        emb = read(root, 'emb.bin', '77e770b39616853a2e32ddd18247e740cbd999105460b6343702b279cd89bc9e')
    data = read(root, 'layer.bin', 'e74cc6a84754330353863bea483a0dd749fd7789aaa9192f648a3423e5c4da4f')
    base = 1542379936

    def norm(x, offset, eps=1e-5):
        w = np.frombuffer(data, '<f4', 6656, offset-base)
        return x * (1 / np.sqrt(np.mean(x*x, axis=1, keepdims=True) + eps)) * w

    def project(x, offset, n, k=6656):
        return jt.linear(gpu(x), gpu(q4(data, offset-base, n, k)), None).cpu().numpy().copy()

    x = q4(emb, 0, 2048, 6656)
    x /= np.sqrt(np.mean(x*x, axis=1, keepdims=True) + 1e-5)
    h = norm(x, 1798289824)
    v = project(h, base, 256).reshape(2048, 2, 128)
    z = project(h, 1543338400, 4096)
    o = np.repeat(v, 16, axis=1).reshape(z.shape) / (1 + np.exp(-z))
    x += norm(project(o, 1558673824, 6656, 4096), 1798343072, 1e-8)
    h = norm(x, 1798316448)
    g = project(h, 1574009248, 19968)
    f = (g / (1 + np.exp(-g))) * project(h, 1648769440, 19968)
    down = q4(data, 1723529632-base, 6656, 19968)
    teacher = jt.linear(gpu(f), gpu(down), None).cpu().numpy().copy()
    if with_input:
        return h, f, down, teacher
    return f, down, teacher


@model_io()
def check(root, out):
    print(jt.__version__, jt.cuda_device_name(0), flush=True)
    w = np.load(out, allow_pickle=False, mmap_mode='r')
    keep = 59 * 256
    if w.shape != (6656, keep) or w.dtype != np.float32:
        raise ValueError('unexpected projection')
    f, down, y = features(root, test=True)
    for name, weights in [('before', down[:, :keep]), ('after', w)]:
        pred = jt.linear(gpu(f[:, :keep]), gpu(weights), None).cpu().numpy()
        rel = float(np.linalg.norm(pred-y) / np.linalg.norm(y))
        print(json.dumps(dict(stage=name, relative_l2=rel), allow_nan=False))


@model_io()
def train(root, out, steps):
    if out.exists():
        raise FileExistsError(out)
    print(jt.__version__, jt.cuda_device_name(0), flush=True)
    f, down, y = features(root)
    keep = 59 * 256
    rng = np.random.default_rng(42)
    train_ids, test_ids = np.split(rng.permutation(len(f)), [1536])
    w = gpu(down[:, :keep], True)
    opt = jt.AdamW([w], lr=0.0001, weight_decay=0)
    scale = float(np.mean(y[train_ids]**2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('invalid teacher')
    print('teacher mse', scale, flush=True)

    def evaluate(ids):
        with jt.no_grad():
            pred = jt.linear(gpu(f[ids, :keep]), w, None).cpu().numpy()
            return float(np.linalg.norm(pred-y[ids]) / np.linalg.norm(y[ids]))

    for i in range(steps+1):
        if i in (0, steps):
            metrics = dict(step=i, train=evaluate(train_ids), heldout=evaluate(test_ids))
            print(json.dumps(metrics, allow_nan=False), flush=True)
        if i == steps:
            break
        ids = rng.choice(train_ids, 256, replace=False)
        opt.zero_grad()
        diff = jt.linear(gpu(f[ids, :keep]), w, None) - gpu(y[ids])
        loss = (diff * diff).mean() / scale
        loss.backward()
        opt.step()
        del loss, diff
    with out.open('xb') as stream:
        np.save(stream, w.cpu().numpy(), allow_pickle=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=48)
    parser.add_argument('--fetch', action='store_true')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error('steps must be positive')
    if args.fetch:
        fetch(args.data)
    if args.check:
        check(args.data, args.output)
    else:
        train(args.data, args.output, args.steps)
