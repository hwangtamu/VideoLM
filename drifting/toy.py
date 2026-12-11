"""Small 2D reproductions of drifting models, in plain numpy.

`drift` implements the drifting field of Deng et al. (2026), Alg. 2, on raw 2D points: a
softmax over -distance / tau across positives and negatives, normalised over both axes, then
V = W_pos @ y_pos - W_neg @ y_neg. `train` fits a small MLP generator f(eps) with the paper's
loss ||f(eps) - stopgrad(f(eps) + V)||^2 and records f on a fixed set of noise samples, so a
scene can replay how the generated distribution drifts during training.

Runs are cached in .cache/ (git-ignored), keyed by their settings.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

CACHE = Path(__file__).resolve().parent / ".cache"


# --------------------------------------------------------------------------
# Target distributions
# --------------------------------------------------------------------------
def sample_data(name: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if name == "spiral":                       # a swiss-roll style spiral, about [-2, 2]^2
        t = np.sqrt(rng.uniform(0.04, 1.0, n)) * 3.6 * np.pi
        r = t / (3.6 * np.pi) * 2.0
        pts = np.stack([r * np.cos(t), r * np.sin(t)], 1)
        return pts + rng.normal(0, 0.06, (n, 2))
    if name == "bimodal":                      # two equal blobs, as in the paper's Fig. 3
        side = rng.integers(0, 2, n) * 2 - 1
        return np.stack([1.6 * side, np.zeros(n)], 1) + rng.normal(0, 0.32, (n, 2))
    if name == "checker":                      # the dark squares of a 4 x 4 board on [-2, 2]^2
        cells = np.array([(i, j) for i in range(4) for j in range(4) if (i + j) % 2 == 0])
        return cells[rng.integers(0, len(cells), n)] + rng.uniform(0, 1, (n, 2)) - 2.0
    if name == "ring":                         # eight blobs on a circle
        k = rng.integers(0, 8, n)
        ang = k * np.pi / 4
        return 1.7 * np.stack([np.cos(ang), np.sin(ang)], 1) + rng.normal(0, 0.12, (n, 2))
    raise ValueError(name)


# --------------------------------------------------------------------------
# The drifting field
# --------------------------------------------------------------------------
def _softmax(z: np.ndarray, axis: int) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def drift(x, y_pos, y_neg, taus=(0.2,), exclude_self=True, both_axes=True, mode="full"):
    """Drifting field V(x) for 2D points (Alg. 2), summed over temperatures.

    mode="full": attraction minus repulsion (the paper). mode="attract": the mean-shift
    attraction V+ alone, which breaks anti-symmetry (Table 1, last row).
    """
    x, y_pos, y_neg = map(np.asarray, (x, y_pos, y_neg))
    dp = np.linalg.norm(x[:, None] - y_pos[None], axis=-1)
    V = np.zeros_like(x)
    if mode == "attract":
        for tau in taus:
            w = _softmax(-dp / tau, axis=1)
            V += w @ y_pos - x
        return V
    dn = np.linalg.norm(x[:, None] - y_neg[None], axis=-1)
    if exclude_self and y_neg is x:            # a generated sample is not its own negative
        dn = dn + np.eye(len(x)) * 1e6
    npos = len(y_pos)
    for tau in taus:
        logits = np.concatenate([-dp, -dn], axis=1) / tau
        a = _softmax(logits, axis=1)
        if both_axes:
            a = np.sqrt(a * _softmax(logits, axis=0))
        ap, an = a[:, :npos], a[:, npos:]
        wp = ap * an.sum(1, keepdims=True)
        wn = an * ap.sum(1, keepdims=True)
        V += wp @ y_pos - wn @ y_neg
    return V


def field_on_grid(grid, gen, data, taus=(0.2,)):
    """V at arbitrary query points (row-normalised only, since the queries are not a batch)."""
    return drift(grid, data, gen, taus=taus, exclude_self=False, both_axes=False)


# --------------------------------------------------------------------------
# A small MLP generator with manual backprop and Adam
# --------------------------------------------------------------------------
class MLP:
    """f(eps) = centre + spread * eps + g(eps): g is an MLP whose last layer starts near zero,
    so the generated distribution starts as a Gaussian blob at `centre`."""

    def __init__(self, sizes, rng, centre=(0.0, 0.0), spread=1.0, out_scale=0.02):
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.W[-1] *= out_scale
        self.centre, self.spread = np.array(centre, dtype=float), float(spread)
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, x):
        out, cache = self._mlp(x)
        return self.centre + self.spread * x + out, cache

    def _mlp(self, x):
        zs, hs = [], [x]
        h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            zs.append(z)
            if i < len(self.W) - 1:
                s = 1.0 / (1.0 + np.exp(-z))
                h = z * s                          # SiLU
            else:
                h = z
            hs.append(h)
        return h, (zs, hs)

    def backward(self, cache, g):
        zs, hs = cache
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            if i < len(self.W) - 1:
                s = 1.0 / (1.0 + np.exp(-zs[i]))
                g = g * (s + zs[i] * s * (1 - s))
            gW[i] = hs[i].T @ g
            gb[i] = g.sum(0)
            g = g @ self.W[i].T
        return gW + gb

    def adam(self, grads, lr, b1=0.9, b2=0.99, eps=1e-8):
        self.t += 1
        params = self.W + self.b
        for k, (p, g) in enumerate(zip(params, grads)):
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + eps)


def train(data="spiral", steps=2000, n=512, n_pos=512, taus=(0.05, 0.2, 0.6), lr=2e-3, width=128,
          mode="full", seed=0, centre=(0.0, 0.0), spread=1.0, n_show=600, n_snap=80, warmup=0):
    """Train f(eps) with the drifting loss. Returns dict(steps, snaps[k, n_show, 2], loss, eps, data)."""
    cfg = dict(data=data, steps=int(steps), n=int(n), n_pos=int(n_pos), taus=[float(t) for t in taus], lr=float(lr),
               width=int(width), mode=mode, seed=int(seed), centre=[float(c) for c in centre], spread=float(spread),
               n_show=int(n_show), n_snap=int(n_snap), warmup=int(warmup), v=5)
    key = hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    path = CACHE / f"run_{key}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    rng = np.random.default_rng(seed)
    net = MLP([2, width, width, width, 2], rng, centre=centre, spread=spread)
    eps_show = rng.standard_normal((n_show, 2))
    snap_at = np.unique(np.round(np.geomspace(1, steps + 1, n_snap)).astype(int) - 1)
    snaps, loss = [], []
    for step in range(steps + 1):
        if step in snap_at:
            snaps.append(net.forward(eps_show)[0])
        if step == steps:
            break
        eps = rng.standard_normal((n, 2))
        x, cache = net.forward(eps)
        y_pos = sample_data(data, n_pos, rng)
        V = drift(x, y_pos, x, taus=taus, mode=mode)
        loss.append(float(np.mean(np.sum(V ** 2, 1))))
        net.adam(net.backward(cache, -2.0 * V / n), lr * min(1.0, (step + 1) / max(warmup, 1)))
    fresh = net.forward(np.random.default_rng(seed + 2).standard_normal((n_show, 2)))[0]   # new noise, one pass
    out = dict(steps=snap_at, snaps=np.array(snaps), loss=np.array(loss), eps=eps_show, fresh=fresh,
               data=sample_data(data, 1500, np.random.default_rng(seed + 1)))
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def particles(data="bimodal", steps=300, n=300, n_pos=600, taus=(0.05, 0.2, 0.6), eta=1.0, mode="full",
              init=((0.0, 0.0), 0.3), seed=0):
    """Move samples directly by the drift, x <- x + eta V (an infinitely flexible generator)."""
    rng = np.random.default_rng(seed)
    x = np.array(init[0]) + init[1] * rng.standard_normal((n, 2))
    traj = [x.copy()]
    for _ in range(steps):
        y_pos = sample_data(data, n_pos, rng)
        x = x + eta * drift(x, y_pos, x, taus=taus, mode=mode)
        traj.append(x.copy())
    return np.array(traj)


# --------------------------------------------------------------------------
# The runs shown in the video
# --------------------------------------------------------------------------
RUNS = {
    "spiral": dict(data="spiral", steps=3000, spread=0.5, warmup=150, lr=1e-3),
    "collapsed": dict(data="bimodal", steps=1500, centre=(-1.6, 0.0), spread=0.15),
    "collapsed_attract": dict(data="bimodal", steps=1500, centre=(-1.6, 0.0), spread=0.15, mode="attract"),
    "far": dict(data="bimodal", steps=1500, centre=(0.0, 2.0), spread=0.15),
    "between": dict(data="bimodal", steps=1500, centre=(0.0, 0.0), spread=0.15),
}


def run(name: str) -> dict:
    return train(**RUNS[name])


if __name__ == "__main__":                     # precompute every run (a few minutes on 4 cores)
    from multiprocessing import Pool

    with Pool(4) as pool:
        pool.map(run, list(RUNS))
    print("cached:", sorted(p.name for p in CACHE.glob("run_*.npz")))
