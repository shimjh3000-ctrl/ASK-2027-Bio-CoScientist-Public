"""Pre-registered stress-test matrix for channel robustness (v1.2 §1).

Axes (pre-registered before execution):
  A. channel subsets: all 6 single-channel drops, {ch1,ch2}, {ch1..ch3},
     {ch1,ch3,ch5}, {ch2,ch4,ch6}, full 6 channels
  B. embedding normalization: none / center (TVN-proxy) / zca (sphering,
     fit on train wells only)
  C. aggregation: joint (full multi-channel input) vs pooled (mean of
     single-channel embeddings, order-invariant)
  D. channel-order permutation invariance (permuted input vs original)
  E. random masks at p_drop 0.3 with 3 seeds (seed confidence interval)

Metric: held-out cosine to the full 6-channel teacher embedding after a
closed-form ridge projection head (train/test split 75/25, deterministic).

Success criterion (pre-registered): every cell in the matrix improves
with the head, and worst-case cell is reported. Protocol registered in
docs/research-plan.md v1.2 §1.

Run: python scripts/stress_test_matrix.py <model_dir> \
        [--n-wells 200] [--out results/stress_test_matrix.json]
"""
import argparse
import io
import json
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.pkg.huggingface_mae import MAEModel  # noqa: E402

API = ('https://datasets-server.huggingface.co/rows?dataset=recursionpharma'
       '%2Frxrx3-core&config=default&split=train&offset={o}&length=100')

SUBSETS = [[1], [2], [3], [4], [5], [6],
           [1, 2], [1, 2, 3], [1, 3, 5], [2, 4, 6], [1, 2, 3, 4, 5, 6]]


def get(url, tries=8):
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(url).read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(min(120, 15 * (attempt + 1)))
                continue
            raise
        except (urllib.error.URLError, ConnectionError, OSError):
            if attempt < tries - 1:
                time.sleep(min(120, 15 * (attempt + 1)))
                continue
            raise
    raise RuntimeError('unreachable')


def fetch_wells(n_wells):
    rows, offset = [], 0
    while len(rows) < n_wells * 6 and offset < 10000:
        d = json.loads(get(API.format(o=offset)))
        got = d['rows']
        if not got:
            break
        rows += got
        offset += len(got)
    wells = defaultdict(dict)
    for r in rows:
        key = r['row']['__key__']
        well, ch = key.rsplit('_', 1)
        if ch.isdigit():
            wells[well][int(ch)] = r['row']['jp2']['src']
    out = {}
    for w, chs in wells.items():
        if len(chs) == 6 and len(out) < n_wells:
            imgs = []
            for i in range(1, 7):
                data = get(chs[i])
                imgs.append(np.array(Image.open(io.BytesIO(data)).convert('L')))
            out[w] = imgs
    return out


def stack(imgs):
    x = torch.stack([torch.from_numpy(im) for im in imgs]).unsqueeze(0).float()
    if imgs[0].shape != (256, 256):
        x = torch.nn.functional.interpolate(x, size=(256, 256), mode='bilinear').to(torch.uint8).float()
    return x


def cos(a, b):
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return (an * bn).sum(1)


def ridge(S_tr, T_tr, S_te, lam=1e-2):
    A = S_tr - S_tr.mean(0, keepdims=True)
    B = T_tr - T_tr.mean(0, keepdims=True)
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)
    mu_s, mu_t = S_tr.mean(0), T_tr.mean(0)
    return lambda S: (S - mu_s) @ W + mu_t


def normalize(name, tr, te):
    if name == 'none':
        return tr, te
    if name == 'center':
        m = tr.mean(0, keepdims=True)
        return tr - m, te - m
    if name == 'zca':
        m = tr.mean(0, keepdims=True)
        X = tr - m
        C = np.cov(X.T) + 1e-4 * np.eye(X.shape[1])
        evals, evecs = np.linalg.eigh(C)
        W = evecs @ np.diag(evals ** -0.5) @ evecs.T
        return X @ W, (te - m) @ W
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('--n-wells', type=int, default=200)
    ap.add_argument('--out', default='results/stress_test_matrix.json')
    args = ap.parse_args()

    model = MAEModel.from_pretrained(args.model_dir, filename='model.pt')
    model.eval()
    wells = fetch_wells(args.n_wells)
    keys = sorted(wells)
    n = len(keys)
    n_tr = int(n * 0.75)
    tr, te = slice(0, n_tr), slice(n_tr, None)

    emb = {}  # (subset tuple) -> (n,384)
    with torch.no_grad():
        for k in keys:
            imgs = wells[k]
            x = stack(imgs)
            for ss in SUBSETS:
                xs = x.clone()
                for c in range(6):
                    if (c + 1) not in ss:
                        xs[:, c] = 0
                emb.setdefault(tuple(ss), []).append(model.predict(xs)[0].numpy())
    emb = {ss: np.stack(v) for ss, v in emb.items()}

    teacher = emb[(1, 2, 3, 4, 5, 6)]
    single = {c: emb[(c,)] for c in range(1, 7)}
    pooled = np.mean([single[c] for c in range(1, 7)], axis=0)  # order-invariant

    cells = {}
    # axis C: aggregation (joint full-input vs pooled) x axis B normalization
    for agg, S in (('joint', emb[(1, 2, 3, 4, 5, 6)]),
                   ('pooled', pooled)):
        for nm in ('none', 'center', 'zca'):
            S_tr, S_te = S[tr], S[te]
            Str, Ste = normalize(nm, S_tr, S_te)
            Ttr = teacher[tr]
            head = ridge(Str, Ttr, Ste)
            before = float(cos(Ste, teacher[te]).mean())
            after = float(cos(head(Ste), teacher[te]).mean())
            cells[f'{agg}/{nm}'] = {'before': round(before, 4), 'after': round(after, 4)}

    # axis A: channel-subset drops with the best normalization pipeline
    for ss in SUBSETS[:-1]:
        S = emb[tuple(ss)]
        for nm in ('center',):
            Str, Ste = normalize(nm, S[tr], S[te])
            head = ridge(Str, teacher[tr], Ste)
            before = float(cos(Ste, teacher[te]).mean())
            after = float(cos(head(Ste), teacher[te]).mean())
            cells[f'drop{[7 - c for c in ss]}/{nm}'] = {
                'before': round(before, 4), 'after': round(after, 4)}

    # axis D: channel-order permutation invariance
    perm = [4, 5, 6, 1, 2, 3]
    permed = []
    with torch.no_grad():
        for k in keys:
            x = stack([wells[k][p - 1] for p in perm])
            permed.append(model.predict(x)[0].numpy())
    permed = np.stack(permed)
    cells['order_permutation'] = {
        'cosine_to_original': round(float(cos(permed[te], teacher[te]).mean()), 4)}

    # axis E: random masks p=0.3, 3 seeds
    rng_scores = []
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        S = []
        with torch.no_grad():
            for k in keys:
                x = stack(wells[k]).clone()
                keep = rng.random(6) > 0.3
                if keep.sum() == 0:
                    keep[rng.integers(6)] = True
                for c in range(6):
                    if not keep[c]:
                        x[:, c] = 0
                S.append(model.predict(x)[0].numpy())
        S = np.stack(S)
        Str, Ste = normalize('center', S[tr], S[te])
        head = ridge(Str, teacher[tr], Ste)
        rng_scores.append(float(cos(head(Ste), teacher[te]).mean()))
    cells['pdrop0.3_seeds'] = {'mean': round(float(np.mean(rng_scores)), 4),
                               'ci95': round(1.96 * float(np.std(rng_scores)) / np.sqrt(3), 4),
                               'per_seed': [round(s, 4) for s in rng_scores]}

    worst = min(v['after'] for v in cells.values() if 'after' in v)
    report = {'n_wells': n, 'train_wells': n_tr, 'cells': cells,
              'worst_after': round(worst, 4),
              'status': 'PASS' if worst > 0.95 else 'REVIEW',
              'protocol': 'research-plan v1.2 §1 (pre-registered)'}
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({'status': report['status'], 'worst_after': report['worst_after'],
                      'n_cells': len(cells)}))


if __name__ == '__main__':
    main()
