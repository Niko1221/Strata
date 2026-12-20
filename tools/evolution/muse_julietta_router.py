"""Train a four-way activation router and the layer-zero down projection in Julietta."""
import argparse
import os
import json
from pathlib import Path
from muse_weight_io import model_io

import julietta as jt
import numpy as np

from muse_julietta_layer0 import features, gpu
from muse_q4_experts import BLOCKS

WIDTHS = np.array(BLOCKS) * 256


def route(h, router, active):
    scores = h @ router.T
    if not np.isfinite(scores).all():
        raise ValueError("non-finite router")
    if os.getenv("STRATA_MUSE_ROUTER_MIX", "1") != "0":
        matrix = (255 / 256) * np.eye(4) + np.ones((4, 4)) / 1024
        scores = (scores @ matrix).astype(np.float32)
    order = np.argsort(-scores, axis=1, kind="stable")
    weights = np.zeros_like(scores)
    keep = order[:, :active]
    logits = np.take_along_axis(scores, keep, axis=1)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    np.put_along_axis(weights, keep, active * exp / exp.sum(axis=1, keepdims=True), axis=1)
    return weights


def learn_router(h, f, down, ids):
    # Regress log contributions on the pre-FFN state, before running any expert.
    terms = []
    for a, b in zip(np.cumsum(np.r_[0, WIDTHS]), np.cumsum(WIDTHS)):
        y = jt.linear(gpu(f[ids, a:b]), gpu(down[:, a:b]), None)
        terms.append(np.linalg.norm(y.cpu().numpy(), axis=1))
    costs = np.log(np.maximum(np.stack(terms, axis=1), 1.e-8))
    costs -= costs.mean(axis=1, keepdims=True)
    scale = float(np.sqrt(np.mean(h[ids]**2)))
    x = gpu(h[ids] / scale)
    target = gpu(costs)
    router = gpu(np.zeros((4, h.shape[1]), np.float32), True)
    opt = jt.AdamW([router], lr=0.0001, weight_decay=0)
    for _ in range(96):
        opt.zero_grad()
        diff = jt.linear(x, router, None) - target
        loss = (diff*diff).mean()
        loss.backward()
        opt.step()
    return router.cpu().numpy().copy() * (0.125 / scale)


def metrics(label, ids, masked, weight, y, gates):
    pred = jt.linear(gpu(masked[ids]), weight, None).cpu().numpy()
    error = float(np.linalg.norm(pred-y[ids]) / np.linalg.norm(y[ids]))
    print(json.dumps(dict(stage=label, n=len(ids), relative_l2=error,
                          usage=(gates[ids] > 0).sum(axis=0).tolist()), allow_nan=False), flush=True)


@model_io()
def run(root, checkpoint, active, steps, check, refine=None):
    print(jt.__version__, jt.cuda_device_name(0), flush=True)
    if checkpoint.exists() and not check:
        raise FileExistsError(checkpoint)
    h, f, down, y = features(root, test=check, with_input=True)
    rng = np.random.default_rng(42)
    if check:
        with np.load(checkpoint, allow_pickle=False) as saved:
            router, updated, active = saved['router'], saved['down'], int(saved['active'])
        test = np.arange(len(h))
    else:
        train, test = np.split(rng.permutation(len(f)), [1536])
        if refine:
            with np.load(refine, allow_pickle=False) as saved:
                if int(saved['active']) != active:
                    raise ValueError("expert count differs from checkpoint")
                router, down = saved['router'], saved['down']
                if router.shape != (4, h.shape[1]) or down.shape != (y.shape[1], f.shape[1]):
                    raise ValueError("wrong checkpoint dimensions")
                if not np.isfinite(router).all() or not np.isfinite(down).all():
                    raise ValueError("non-finite checkpoint")
        else:
            router = learn_router(h, f, down, train)
    gates = route(h, router, active)
    masked = f * np.repeat(gates, WIDTHS, axis=1)
    metrics("before", test, masked, gpu(down), y, gates)
    if check:
        metrics("after", test, masked, gpu(updated), y, gates)
        return
    w = gpu(down, True)
    opt = jt.AdamW([w], lr=0.00001 if refine else 0.0001, weight_decay=0)
    scale = float(np.mean(y[train]**2))
    for i in range(steps):
        ids = rng.choice(train, 256, replace=False)
        opt.zero_grad()
        pred = jt.linear(gpu(masked[ids]), w, None)
        target = gpu(y[ids])
        diff = pred - target
        loss = (diff*diff).mean() / scale
        if refine:
            # Distill the FFN channel distribution. Vocabulary KL is measured
            # separately by replaying matched prefixes through the full model.
            inv = gpu(np.broadcast_to(0.25 / np.maximum(
                np.sqrt(np.mean(y[ids]**2, axis=1, keepdims=True)), 1e-8), y[ids].shape).copy())
            teacher = jt.softmax(target * inv)
            student = jt.softmax(pred * inv)
            kl = (teacher * (jt.log(teacher + 1e-30) - jt.log(student + 1e-30))).mean() * y.shape[1]
            loss = loss + kl * 16.0
            if i in (0, steps - 1):
                print("batch channel KL", i, float(kl.cpu().numpy().item()), flush=True)
        loss.backward()
        opt.step()
        del loss, diff
    metrics("train", train, masked, w, y, gates)
    metrics("after", test, masked, w, y, gates)
    with checkpoint.open("xb") as stream:
        np.savez(stream, router=router, down=w.cpu().numpy(), active=active)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--active", type=int, choices=[1, 2, 3, 4], default=3)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--refine", type=Path, help="continue down projection training with FFN channel KL and MSE")
    args = ap.parse_args()
    if args.steps <= 0 or (args.check and args.refine):
        ap.error("positive steps required and --refine cannot be combined with --check")
    run(args.root, args.checkpoint, args.active, args.steps, args.check, args.refine)
