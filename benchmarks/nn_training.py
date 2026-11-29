"""Compare the three Arda 0.26.0 CPU training examples with NumPy."""

import argparse
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def regression_data(n, offset):
    x = ((np.arange(n, dtype=np.float64) + offset) / n * 2 - 1)[:, None]
    return x, 3*x - 2


def regression():
    x, y = regression_data(96, .5)
    test, truth = regression_data(32, .25)
    w, b = np.zeros((1, 1)), np.zeros(1)
    initial = np.mean(y*y)
    start = time.perf_counter()
    for _ in range(180):
        dw, db = np.zeros_like(w), np.zeros_like(b)
        for lo in range(0, 96, 31):
            xb, yb = x[lo:lo+31], y[lo:lo+31]
            residual = 2*(xb@w + b - yb)/len(y)
            dw += xb.T@residual
            db += residual.sum(axis=0)
        w -= .15*dw
        b -= .15*db
    seconds = time.perf_counter() - start
    loss = np.mean((test@w + b - truth)**2)
    return initial, loss, np.sqrt(loss), w[0, 0], b[0], seconds


def class_loss(logits, labels):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    norm = exp.sum(axis=1, keepdims=True)
    row = np.arange(len(labels))
    loss = np.mean(np.log(norm[:, 0])-shifted[row, labels])
    grad = exp/norm
    grad[row, labels] -= 1
    return loss, grad/len(labels)


def adam(params, grads, moments, step, decay=0):
    first, second = moments
    next_p, next_m, next_v = [], [], []
    for p, g, m, v in zip(params, grads, first, second):
        m = .9*m + (1-.9)*g
        v = .999*v + (1-.999)*g*g
        updated = p*(1-.03*decay) - .03*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        next_p.append(updated)
        next_m.append(m)
        next_v.append(v)
    return next_p, (next_m, next_v)


def empty_moments(params):
    return ([np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params])


def mlp_data(n, offset):
    i = np.arange(offset, offset+n)
    q = i % 4
    x = np.where(q < 2, -1, 1)*(i*11 % 19+5)/24
    y = np.where(q % 2 == 0, -1, 1)*(i*7 % 17+5)/22
    return np.column_stack((x, y)), ((q == 0) | (q == 3)).astype(np.int64)


def mlp():
    x, labels = mlp_data(64, 0)
    test, truth = mlp_data(32, 64)
    weights = (((np.arange(32)*17+7) % 23)-11)/13
    p = [weights[:16].reshape(2, 8), np.zeros(8),
         weights[16:].reshape(8, 2), np.zeros(2)]
    initial = class_loss(np.maximum(x@p[0]+p[1], 0)@p[2]+p[3], labels)[0]
    moments = empty_moments(p)
    start = time.perf_counter()
    for step in range(1, 181):
        h = x@p[0]+p[1]
        a = np.maximum(h, 0)
        _, d = class_loss(a@p[2]+p[3], labels)
        dh = (d@p[2].T)*(h > 0)
        g = [x.T@dh, dh.sum(axis=0), a.T@d, d.sum(axis=0)]
        p, moments = adam(p, g, moments, step, decay=.01)
    seconds = time.perf_counter() - start
    logits = np.maximum(test@p[0]+p[1], 0)@p[2]+p[3]
    return initial, class_loss(logits, truth)[0], np.mean(logits.argmax(axis=1) == truth), seconds


def sequence(example):
    polarity = 1 if example % 2 else -1
    x = [[0, 0, 0, 1]]
    for k in range(3):
        x.append([polarity*(.5+((example+3*k) % 7)/8),
                  ((example*3+k) % 9-4)/8, (k-1)/2, 0])
    return np.asarray(x), np.array([example % 2])


def normalize(x):
    d = x-x.mean(axis=-1, keepdims=True)
    inv = 1/np.sqrt(np.mean(d*d, axis=-1, keepdims=True)+1e-5)
    return d*inv, inv


def norm_backward(grad, normed, inv):
    return inv*(grad-grad.mean(axis=-1, keepdims=True)
                - normed*(grad*normed).mean(axis=-1, keepdims=True))


def encoder(x, p):
    q, k, v = (x@w for w in p[:3])
    logits = q@k.swapaxes(-1, -2)*.5
    e = np.exp(logits-logits.max(axis=-1, keepdims=True))
    a = e/e.sum(axis=-1, keepdims=True)
    av = a@v
    h, inv_h = normalize(x+av@p[3])
    pre = h@p[4]
    act = np.maximum(pre, 0)
    z, inv_z = normalize(h+act@p[5])
    return z[..., :1, :]@p[6], (q, k, v, a, av, h, inv_h, pre, act, z, inv_z)


def transformer_gradient(x, p, cached, d):
    q, k, v, a, av, h, inv_h, pre, act, z, inv_z = cached
    dz = np.zeros_like(z)
    dz[..., :1, :] = d@p[6].T
    df = norm_backward(dz, z, inv_z)
    dpre = (df@p[5].T)*(pre > 0)
    dh = norm_backward(df+dpre@p[4].T, h, inv_h)
    dav = dh@p[3].T
    da = dav@v.swapaxes(-1, -2)
    ds = .5*a*(da-(da*a).sum(axis=-1, keepdims=True))
    xt = x.swapaxes(-1, -2)
    grads = [xt@(ds@k), xt@(ds.swapaxes(-1, -2)@q), xt@(a.swapaxes(-1, -2)@dav),
             av.swapaxes(-1, -2)@dh, h.swapaxes(-1, -2)@dpre,
             act.swapaxes(-1, -2)@df, z[..., :1, :].swapaxes(-1, -2)@d]
    return [dw.sum(axis=0) for dw in grads] if x.ndim == 3 else grads


def transformer_setup():
    train = [sequence(i) for i in range(8)]
    held_out = [sequence(i) for i in range(8, 12)]
    shapes = [(4, 4)]*4 + [(4, 8), (8, 4), (4, 2)]
    p = [((((np.arange(m*n)+1)*13+seed*11) % 29-14)/40).reshape(m, n)
         for seed, (m, n) in enumerate(shapes, 1)]
    return train, held_out, p


def transformer():
    train, held_out, p = transformer_setup()
    initial = np.mean([class_loss(encoder(x, p)[0], y)[0] for x, y in train])
    moments = empty_moments(p)
    start = time.perf_counter()
    for step in range(1, 81):
        g = [np.zeros_like(w) for w in p]
        for x, y in train:
            logits, cached = encoder(x, p)
            grad = transformer_gradient(x, p, cached, class_loss(logits, y)[1])
            for dest, update in zip(g, grad):
                dest += update/len(train)
        p, moments = adam(p, g, moments, step)
    seconds = time.perf_counter() - start
    logits = [encoder(x, p)[0] for x, _ in held_out]
    labels = [y for _, y in held_out]
    return (initial, np.mean([class_loss(z, y)[0] for z, y in zip(logits, labels)]),
            np.mean([z.argmax(axis=1) == y for z, y in zip(logits, labels)]), seconds)


def transformer_batched():
    train, held_out, p = transformer_setup()
    x, labels = map(np.stack, zip(*train))
    test, truth = map(np.stack, zip(*held_out))
    labels, truth = labels.ravel(), truth.ravel()
    initial = class_loss(encoder(x, p)[0][:, 0], labels)[0]
    moments = empty_moments(p)
    start = time.perf_counter()
    for step in range(1, 81):
        logits, cache = encoder(x, p)
        grad = class_loss(logits[:, 0], labels)[1][:, None, :]
        g = transformer_gradient(x, p, cache, grad)
        p, moments = adam(p, g, moments, step)
    seconds = time.perf_counter()-start
    logits = encoder(test, p)[0][:, 0]
    return initial, class_loss(logits, truth)[0], np.mean(logits.argmax(axis=1) == truth), seconds


def run_arda(binary, model):
    result = subprocess.run([binary, ROOT / "examples" / f"nn_{model}.arda"],
                            check=True, capture_output=True, text=True, timeout=30)
    name, *data = result.stdout.split()
    if name != model:
        raise ValueError(f"unexpected output: {result.stdout}")
    return tuple(map(float, data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arda", type=Path, default=ROOT / "arda")
    parser.add_argument("--runs", type=int, default=7)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    binary = args.arda.resolve()
    for reference in (regression, mlp, transformer):
        model = reference.__name__
        native_samples, ref_samples = [], []
        batched_samples = []
        for i in range(args.runs+1):
            native, expected = run_arda(binary, model), reference()
            np.testing.assert_allclose(native[:-2], expected[:-1], atol=1e-12, rtol=1e-11)
            if model == "transformer":
                batched = transformer_batched()
                np.testing.assert_allclose(batched[:-1], expected[:-1], atol=1e-12, rtol=1e-11)
                if i:
                    batched_samples.append(batched[-1])
            if i:
                native_samples.append(native[-2])
                ref_samples.append(expected[-1])
        ms = [statistics.median(seq)*1e3 for seq in (native_samples, ref_samples)]
        print(f"{model:11s} initial={native[0]:.9g} held_out={native[1]:.9g} "
              f"metric={native[2]:.9g} arda_ms={ms[0]:.3f} numpy_ms={ms[1]:.3f} "
              f"tensor_peak_bytes={int(native[-1])} max_abs_delta={max(abs(a-b) for a,b in zip(native[:-2], expected[:-1])):.3g}")
        if model == "regression":
            print(f"  weight={native[3]:.15g} bias={native[4]:.15g}")
        if batched_samples:
            print(f"  numpy_batched_ms={1000*statistics.median(batched_samples):.3f}")


if __name__ == "__main__":
    main()
