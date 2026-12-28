#!/usr/bin/env python3
"""Trains the NheKey handwriting model with numpy only and writes hand.bin."""
import argparse, json, math, multiprocessing as mp, pathlib, struct, time
import numpy as np
import data

G, CH = 12, 5
SIZES = [CH * G * G, 320, 192]

def splat(f, c, u, v, w):
    x, y = u * (G - 1), v * (G - 1)
    i = np.clip(x.astype(int), 0, G - 2); j = np.clip(y.astype(int), 0, G - 2)
    a, t = x - i, y - j
    o = c * G * G + j * G + i
    for off, weight in ((0, (1 - a) * (1 - t)), (1, a * (1 - t)), (G, (1 - a) * t), (G + 1, a * t)):
        f += np.bincount(o + off, w * weight, CH * G * G)

def features(ink):
    """Keep identical to HandNet.features()."""
    every = np.concatenate(ink)
    lo, hi = every.min(0), every.max(0)
    size, mid = max(float((hi - lo).max()), 1e-3), (lo + hi) / 2
    U, V, C, W = [], [], [], []
    for s in ink:
        p = (s - mid) / size + .5
        d = p[1:] - p[:-1]
        length = np.hypot(d[:, 0], d[:, 1])
        keep = length > 0
        a0, d, length = p[:-1][keep], d[keep], length[keep]
        if len(length):
            a = np.mod(np.arctan2(d[:, 1], d[:, 0]) / math.pi * 4, 4)
            k = a.astype(int); frac = a - k
            n = np.ceil(length * 48).astype(int)
            seg = np.repeat(np.arange(len(n)), n)
            m = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + .5) / n[seg]
            q = a0[seg] + d[seg] * m[:, None]
            step = (length / n)[seg]
            for bins, weight in ((k, 1 - frac), (k + 1, frac)):
                U.append(q[:, 0]); V.append(q[:, 1]); C.append(bins[seg] % 4); W.append(step * weight[seg])
        ends = p[[0, -1]]
        U.append(ends[:, 0]); V.append(ends[:, 1]); C.append(np.full(2, 4)); W.append(np.full(2, .15))
    f = np.zeros(CH * G * G)
    splat(f, np.concatenate(C), np.concatenate(U), np.concatenate(V), np.concatenate(W))
    f = np.sqrt(np.maximum(f, 0))  # rounding can leave -1e-9
    return (f * math.sqrt(len(f)) / max(np.linalg.norm(f), 1e-6)).astype(np.float32)

def augment(glyph, rng, hard=1.0):
    """Turns one clean glyph into something closer to finger writing."""
    angle = rng.normal(0, .08 * hard)
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    shear = np.array([[1, rng.normal(0, .12 * hard)], [rng.normal(0, .06 * hard), 1]])
    m = (rot @ shear @ np.diag(np.exp(rng.normal(0, .15 * hard, 2)))).astype(np.float32)
    freq, phase = rng.uniform(2, 7, 2), rng.uniform(0, 2 * math.pi, 2)
    amp = rng.uniform(0, .035 * hard, 2)
    out = []
    for s in glyph:
        s = s + rng.normal(0, .022 * hard, 2) + (s - s.mean(0)) * rng.normal(0, .08 * hard)
        s = s + amp * np.sin(s[:, ::-1] * freq + phase)
        s = (s + rng.normal(0, .006 * hard, s.shape)) @ m.T
        out.append(s.astype(np.float32))
    joined = [out[0]]
    join = rng.uniform(0, .5 * hard)  # cursive writers join strokes
    for s in out[1:]:
        if rng.random() < join: joined[-1] = np.concatenate([joined[-1], s])
        else: joined.append(s)
    return joined

GLYPHS = None
def init(glyphs):
    global GLYPHS; GLYPHS = glyphs

def batch(job):
    ids, seed, hard = job
    rng = np.random.default_rng(seed)
    def sample(i):
        g = GLYPHS[i][rng.integers(len(GLYPHS[i]))]
        if isinstance(g, int): g = data.hangul(g, rng)
        return features(augment(g, rng, hard))
    return np.stack([sample(i) for i in ids]), ids

def forward(params, x):
    acts = [x]
    for n, (w, b) in enumerate(params):
        x = x @ w.T + b
        if n < len(params) - 1: x = np.maximum(x, 0)
        acts.append(x)
    return acts

def export(path, chars, masks, params):
    out = bytearray(struct.pack("<4sII", b"NHW2", len(params), len(chars)))
    out += np.array([ord(c) for c in chars], "<i4").tobytes()
    out += masks.tobytes() + bytes(-len(masks) % 4)
    for w, b in params:
        scale = np.maximum(np.abs(w).max(1), 1e-8) / 127
        out += struct.pack("<II", w.shape[1], w.shape[0])
        out += scale.astype("<f4").tobytes() + b.astype("<f4").tobytes()
        out += np.round(w / scale[:, None]).astype(np.int8).tobytes()
        out += bytes(-len(out) % 4)
    pathlib.Path(path).write_bytes(out)
    return len(out)

def quantised(params):
    result = []
    for w, b in params:
        scale = np.maximum(np.abs(w).max(1, keepdims=True), 1e-8) / 127
        result.append((np.round(w / scale) * scale, b))
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("graphics.txt"))
    ap.add_argument("--kanjivg", help="folder of KanjiVG .svg files")
    ap.add_argument("--out", default="hand.bin")
    ap.add_argument("--checkpoint", type=pathlib.Path, default=pathlib.Path("checkpoint.npz"))
    ap.add_argument("--top1", type=float, default=.90, help="stop when every language reaches this")
    ap.add_argument("--top5", type=float, default=.98)
    ap.add_argument("--minutes", type=float, default=300, help="save and exit after this long")
    ap.add_argument("--round", type=int, default=2000, help="steps between evaluations")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    started = time.time()
    chars, glyphs, masks = data.load(args.data, args.kanjivg, args.limit)
    classes = len(chars); rng = np.random.default_rng(1)
    codes = np.array([ord(c) for c in chars])
    sizes = SIZES + [classes]
    params = [[(rng.standard_normal((o, i)) * math.sqrt((2 if o != classes else .5) / i)).astype(np.float32),
               np.zeros(o, np.float32)] for i, o in zip(sizes, sizes[1:])]
    moments = [[[np.zeros_like(a), np.zeros_like(a)] for a in layer] for layer in params]
    state = {"step": 0, "lr": 2e-3, "best": 0.0, "stale": 0}

    def arrays():
        for n, layer in enumerate(params):
            for k in range(2):
                yield f"p{n}{k}", layer[k]
                yield f"m{n}{k}", moments[n][k][0]
                yield f"v{n}{k}", moments[n][k][1]

    if args.checkpoint.exists():
        with np.load(args.checkpoint) as saved:
            assert np.array_equal(saved["codes"], codes), "character set changed, delete the checkpoint"
            for name, array in arrays(): array[...] = saved[name]
            state = json.loads(str(saved["state"]))
        print("resume", state, flush=True)

    held = np.random.default_rng(7).choice(classes, min(4000, classes), replace=False)
    init(glyphs)
    test_x, test_y = batch((held, 999999, 1.0))

    def evaluate(p):
        """(score, target reached) on a fixed synthetic test set."""
        scores = forward(p, test_x)[-1]
        ones, fives, line = [], [], []
        # Each language only competes against its own characters, as in the app.
        for name, bit in (("zh", data.ZH), ("ja", data.JA), ("ko", data.KO)):
            own = (masks & bit) > 0
            rows = own[test_y]
            if not rows.any(): continue
            picked = scores[rows]; y = test_y[rows]
            rank = (picked[:, own] > picked[np.arange(len(y)), y][:, None]).sum(1)
            ones.append(np.mean(rank < 1)); fives.append(np.mean(rank < 5))
            line.append(f"{name} top1 {ones[-1]:.3f} top5 {fives[-1]:.3f}")
        print(f"step {state['step']} lr {state['lr']:.1e} |", " | ".join(line), "(synthetic)", flush=True)
        return float(np.mean(ones + fives)), min(ones) >= args.top1 and min(fives) >= args.top5

    def save():
        temp = args.checkpoint.with_suffix(".tmp.npz")
        np.savez(temp, codes=codes, state=json.dumps(state), **dict(arrays()))
        temp.replace(args.checkpoint)

    def jobs():
        step = state["step"]
        order_rng, order = np.random.default_rng(step + 5), np.empty(0, int)
        while True:
            while len(order) < args.batch: order = np.concatenate([order, order_rng.permutation(classes)])
            yield order[:args.batch], 1000 + step, min(1.0, .35 + step / 8000)
            order = order[args.batch:]; step += 1

    done = False
    with mp.Pool(initializer=init, initargs=(glyphs,)) as pool:
        stream = jobs()
        todo = [pool.apply_async(batch, (next(stream),)) for _ in range(4 * mp.cpu_count())]
        longest = 0.0
        while not done:
            begun = time.time()
            for _ in range(args.round):
                x, y = todo.pop(0).get()
                todo.append(pool.apply_async(batch, (next(stream),)))
                state["step"] += 1; t = state["step"]
                acts = forward(params, x)
                z = acts[-1]; z -= z.max(1, keepdims=True)
                g = np.exp(z); g /= g.sum(1, keepdims=True)
                g[np.arange(len(y)), y] -= 1; g /= len(y)
                lr = state["lr"] * min(1, t / 200)
                for n in range(len(params) - 1, -1, -1):
                    grads = [g.T @ acts[n] + 1e-5 * params[n][0], g.sum(0)]
                    if n: g = (g @ params[n][0]) * (acts[n] > 0)
                    for k in range(2):
                        m, v = moments[n][k]
                        m *= .9; m += .1 * grads[k]; v *= .99; v += .01 * grads[k] ** 2
                        params[n][k] -= lr * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .99 ** t)) + 1e-8)
            assert all(np.isfinite(a).all() for layer in params for a in layer), "training diverged"
            score, reached = evaluate(quantised(params))  # judge what the phone will run
            if score > state["best"] + .001:
                state["best"], state["stale"] = score, 0
                export(args.out, chars, masks, params)
            else:
                state["stale"] += 1
            # No progress: take smaller steps, and give up once they are tiny (after the easy warm-up).
            if state["stale"] >= 3 and state["step"] > 8000:
                state["lr"] /= 2; state["stale"] = 0
            done = reached or state["lr"] < 6e-5
            if reached: export(args.out, chars, masks, params)
            save()
            longest = max(longest, time.time() - begun)
            if not done and time.time() - started + longest * 1.2 > args.minutes * 60: break
    if done:
        print("target reached" if reached else "stopped improving below the target", flush=True)
        pathlib.Path("DONE").touch()

if __name__ == "__main__":
    main()
