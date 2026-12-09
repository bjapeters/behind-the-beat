"""Fine-tune the exported Groove Transfer decoder with its live score predictor."""
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
PATCH = ROOT / "Behind_the_Beat_Live"
DATA = ROOT / "training"
rng = np.random.default_rng(523)
start = time.monotonic()


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def read_grids(name):
    return np.load(DATA / name)["x"].reshape(-1, 32, 9, 4).astype("float32")


def unpack(path, shapes, offset=0):
    flat = np.fromfile(path, "<f4")
    arrays = []
    for shape in shapes:
        size = np.prod(shape)
        arrays.append(flat[offset:offset + size].reshape(shape))
        offset += size
    assert offset == flat.size
    return arrays


def cell(inputs, previous_c, kernel, bias):
    i, j, f, o = np.split(inputs @ kernel + bias, 4, axis=1)
    i, j, f, o = sigmoid(i), np.tanh(j), sigmoid(f + 1), sigmoid(o)
    c = f * previous_c + i * j
    return c, o * np.tanh(c), (inputs, previous_c, c, i, j, f, o)


def cell_backward(dh, dc, cache, kernel):
    inputs, previous_c, c, i, j, f, o = cache
    tanh_c = np.tanh(c)
    dc = dc + dh * o * (1 - tanh_c**2)
    gates = np.concatenate([
        dc * j * i * (1 - i), dc * i * (1 - j**2),
        dc * previous_c * f * (1 - f), dh * tanh_c * o * (1 - o),
    ], axis=1)
    return gates @ kernel.T, dc * f, gates


print("Encoding training and validation grooves with the graph encoder", flush=True)
train = read_grids("groove-eval/training.npz")
valid = read_grids("valid.npz")
corpus = np.concatenate([train, valid])
enc = list(np.load(DATA / "graph/encoder.npz").values())
hits, vel, late, early = corpus.transpose(3, 0, 1, 2)
encoder_input = np.concatenate([hits, vel, early - late, hits], axis=2)
def encode(x, cache=False):
    hidden, records = [], []
    for direction in range(2):
        c = h = np.zeros((len(x), 512), dtype=np.float32)
        history = []
        for step in (range(31,-1,-1) if direction else range(32)):
            c,h,record = cell(np.concatenate([x[:,step],h],axis=1), c, *enc[2*direction:2*direction+2])
            if cache:
                history.append(record)
        hidden.append(h)
        records.append(history)
    hidden = np.concatenate(hidden,axis=1)
    return hidden @ enc[4] + enc[5], (hidden,records)


def encoder_backward(dz, cache):
    hidden, records = cache
    dhidden = dz @ enc[4].T
    grads = []
    for direction,history in enumerate(records):
        dh = dhidden[:,512*direction:512*(direction+1)]
        dc = np.zeros_like(dh)
        inputs, gates = [], []
        for record in reversed(history):
            dx,dc,gate = cell_backward(dh,dc,record,enc[2*direction])
            dh = dx[:,36:]
            inputs.append(record[0])
            gates.append(gate)
        gates = np.concatenate(gates)
        grads.extend([np.concatenate(inputs).T @ gates,gates.sum(0)])
    return grads + [hidden.T @ dz,dz.sum(0)]


predictor = unpack(PATCH / "current.f32", [(161, 96), (96,), (96, 64), (64,), (64, 9), (9,)])
shapes = [(256, 1024), (1024,), (548, 1024), (1024,), (512, 1024), (1024,), (256, 27), (27,)]
original = unpack(PATCH / "graph.f32", shapes, 512)
weights = [w.copy() for w in original]


def conditions(pairs, amounts, training=False):
    ids, inverse = np.unique(pairs,return_inverse=True)
    vectors, cache = encode(encoder_input[ids],training)
    inverse = inverse.reshape(pairs.shape)
    a,b = vectors[inverse].transpose(1,0,2)
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-8)
    angle = np.arccos(np.clip(cos[:, None], -.99999, .99999))
    t = amounts[:, None]
    z = (np.sin((1 - t) * angle) * a + np.sin(t * angle) * b) / np.sin(angle)

    features = []
    for side in pairs.T:
        h, v, late, early = corpus[side].transpose(3, 0, 1, 2)
        features.extend(np.roll(h, -delta, axis=1) for delta in (-4, -1, 0, 1, 4))
        features.extend([v, early - late, np.broadcast_to(h.mean(1, keepdims=True), h.shape)])
    phase = np.eye(16, dtype=np.float32)[np.arange(32) % 16]
    features.extend([np.broadcast_to(phase, (len(t), 32, 16)), np.broadcast_to(t[:, None], (len(t), 32, 1))])
    x = np.concatenate(features, axis=2)
    for i in (0, 2):
        x = np.maximum(x @ predictor[i] + predictor[i + 1], 0)
    p = sigmoid(x @ predictor[4] + predictor[5])
    t = t[:, None]
    anchor_a, anchor_b = (1 - t)**4, t**4
    score = anchor_a * hits[pairs[:, 0]] + anchor_b * hits[pairs[:, 1]] + (1 - anchor_a - anchor_b) * p
    if training:
        def backward(dz):
            den = np.sin(angle)
            wa,wb = np.sin((1-amounts[:,None])*angle)/den,np.sin(amounts[:,None]*angle)/den
            t = amounts[:,None]
            da = ((1-t)*np.cos((1-t)*angle)-wa*np.cos(angle))/den
            db = (t*np.cos(t*angle)-wb*np.cos(angle))/den
            dc = -(dz*(da*a+db*b)).sum(1,keepdims=True)/den
            dc *= (abs(cos[:,None]) < .99999)
            na,nb = np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8),np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-8)
            total = np.zeros_like(vectors)
            np.add.at(total,inverse[:,0],wa*dz + dc*(b/(na*nb)-cos[:,None]*a/na**2))
            np.add.at(total,inverse[:,1],wb*dz + dc*(a/(na*nb)-cos[:,None]*b/nb**2))
            return encoder_backward(total,cache)
        return z,score,backward
    return z, score


def run(z, score, target, params, training=False):
    initial = np.tanh(z @ params[0] + params[1])
    c, h, k, g = np.split(initial, 4, axis=1)
    feedback = np.zeros((len(z), 27), dtype=np.float32)
    truth, velocity, late, early = target.transpose(3, 1, 0, 2)
    timing = early - late
    records = []
    loss = 0.
    matched = played = 0
    for step in range(32):
        row = np.concatenate([feedback, z, score[:, step], h], axis=1)
        c, h, cache1 = cell(row, c, *params[2:4])
        k, g, cache2 = cell(np.concatenate([h, g], axis=1), k, *params[4:6])
        logit, v, o = np.split(g @ params[6] + params[7], 3, axis=1)
        p, v, o = sigmoid(logit), sigmoid(v), np.tanh(o)
        decisions = (logit >= 0).astype(np.float32)
        feedback = np.concatenate([decisions, v, o], axis=1)
        expected = truth[step]
        dv, do = v - velocity[step], o - timing[step]
        loss += (np.logaddexp(0, logit) - expected * logit).sum() / truth.size
        loss += (expected * (dv**2 + do**2)).sum() / max(truth.sum(), 1)
        matched += (expected * decisions).sum()
        played += decisions.sum()
        if training:
            direct = np.concatenate([p - expected, 2 * expected * dv * v * (1-v) * truth.size / max(truth.sum(), 1),
                                     2 * expected * do * (1-o**2) * truth.size / max(truth.sum(), 1)], axis=1) / truth.size
            soft = sigmoid(2 * logit)
            derivative = np.concatenate([2 * soft * (1-soft), v * (1-v), 1-o**2], axis=1)
            records.append((cache1, cache2, g, direct, derivative))
    f1 = 2 * matched / max(played + truth.sum(), 1)
    if not training:
        return float(loss), float(f1)

    dc = dh = dk = dg = np.zeros_like(c)
    dfeedback = np.zeros_like(feedback)
    series = []
    dz = np.zeros_like(z)
    for cache1, cache2, state2, direct, derivative in reversed(records):
        dout = direct + dfeedback * derivative
        dg = dg + dout @ params[6].T
        dx2, dk, gates2 = cell_backward(dg, dk, cache2, params[4])
        dg = dx2[:, 256:]
        dx1, dc, gates1 = cell_backward(dh + dx2[:, :256], dc, cache1, params[2])
        dz += dx1[:,27:283]
        dfeedback, dh = dx1[:, :27], dx1[:, -256:]
        series.append((cache1[0], gates1, cache2[0], gates2, state2, dout))
    gradients = []
    dinit = np.concatenate([dc, dh, dk, dg], axis=1) * (1-initial**2)
    gradients.extend([z.T @ dinit, dinit.sum(axis=0)])
    for x, dy in zip(*[iter(map(np.concatenate, zip(*series)))] * 2):
        gradients.extend([x.T @ dy, dy.sum(axis=0)])
    return loss, gradients, dz + dinit @ params[0].T


routes = [r for r in json.loads((DATA / "paths.json").read_text()) if r["graph"]]
vp = np.load(DATA / "plan.npz")["vp"] + len(train)
validation_rows = [(a, b, t, groove) for (a, b), route in zip(vp, json.loads((DATA / "validation_graph.json").read_text()))
                   for _, t, groove in route]
endpoint_rows = [(a, b, t, groove) for a, b in vp for t, groove in ((0, a), (1, b))]


def prepare(rows):
    x = np.asarray(rows)
    return (*conditions(x[:, :2].astype(int), x[:, 2].astype(np.float32)), corpus[x[:, 3].astype(int)])





def validate(params):
    return (*run(*prepare(validation_rows), params), *run(*prepare(endpoint_rows), params))


def export():
    with (PATCH / "joint_score.f32").open("wb") as fp:
        refs = np.zeros((2,32,36),dtype=np.float32)
        for side,source in enumerate(json.loads((PATCH/"sources.json").read_text())):
            for step,drum,_,velocity,offset in source["rows"]:
                refs[side,step,[drum,9+drum,18+drum,27+drum]] = [1,velocity/127,-8*offset,1]
        encode(refs)[0].astype("<f4").tofile(fp)
        np.savez(ROOT/"joint_encoder.npz",*enc)
        for w in weights:
            w.astype("<f4").tofile(fp)


def log(message):
    print(f"{time.monotonic()-start:.1f}s | {message}", flush=True)


baseline = validate(original)
log(f"Baseline on {len(vp)} held-out endpoint pairs, {len(validation_rows)} interior landmarks: "
    f"interior loss/F1 {baseline[0]:.4f}/{baseline[1]:.4f}, endpoint {baseline[2]:.4f}/{baseline[3]:.4f}")
best = float("inf")
first = [np.zeros_like(w) for w in weights + enc]
second = [np.zeros_like(w) for w in weights + enc]
for step in range(1, 241):
    batch = []
    for index in rng.integers(len(routes), size=24):
        route = routes[index]
        a, b = route["pair"]
        t, groove = route["graph"][rng.integers(len(route["graph"]))]
        if rng.random() < .25:
            t, groove = ((0., a) if rng.random() < .5 else (1., b))
        if rng.random() < .5:
            a, b, t = b, a, 1 - t
        batch.append((a, b, t, groove))
    rows = np.asarray(batch)
    z,score,back = conditions(rows[:,:2].astype(int),rows[:,2].astype(np.float32),True)
    loss, grads, dz = run(z,score,corpus[rows[:,3].astype(int)],weights,training=True)
    grads.extend(back(dz))
    scale = min(1., 1. / max(1e-8, np.sqrt(sum((g*g).sum() for g in grads))))
    for w, g, m, v in zip(weights + enc, grads, first, second):
        g *= scale
        m *= .9
        m += .1 * g
        v *= .999
        v += .001 * g**2
        w -= 2e-5 * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
    if step % 20 == 0:
        metrics = validate(weights)
        log(f"{step}/240 | train {loss:.4f} | held-out interior {metrics[0]:.4f}/{metrics[1]:.4f} | "
            f"endpoint {metrics[2]:.4f}/{metrics[3]:.4f} | ETA {(time.monotonic()-start)*(240-step)/step:.0f}s")
        objective = metrics[0] + .5 * metrics[2]
        if objective < best:
            best = objective
            export()
            (ROOT / "joint_metrics.json").write_text(json.dumps({"step": step, "baseline": baseline, "candidate": metrics}, indent=2))
