"""Full-scale channel-dropout training (GPU or CPU, parameterized).

Extends the reduced run (train_channel_dropout_reduced.py) to the full
pre-registered protocol: random channel masks at p_drop in {0.1..0.5}
plus every single-channel drop, more wells, configurable device.

Teacher: full 6-channel OpenPhenom embedding per well.
Student: embedding of the channel-masked input, passed through a linear
384x384 projection head (ridge, cosine-evaluated) on held-out wells.

Usage (internal or inside .github/workflows/channel-dropout-full.yml):
  python scripts/train_channel_dropout_full.py <model_dir> \
      [--n-wells 500] [--p-drops 0.1,0.2,0.3,0.4,0.5] \
      [--train-frac 0.75] [--out results/channel_dropout_full.json]

Device: CUDA if available, else CPU. Deterministic (seed 0).
"""
import argparse
import io
import json
import sys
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


def get(url, tries=8):
    """GET with 429/5xx backoff (datasets-server rate limits bulk fetches)."""
    import time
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


def fetch_wells(n_wells, skip=0):
    rows, offset = [], 0
    while len(rows) < (n_wells + skip) * 6 and offset < 10000:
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
        if len(chs) == 6 and w not in out:
            if skip > 0:
                skip -= 1
                continue
            if len(out) >= n_wells:
                break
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('--n-wells', type=int, default=500)
    ap.add_argument('--skip-wells', type=int, default=0)
    ap.add_argument('--p-drops', default='0.1,0.2,0.3,0.4,0.5')
    ap.add_argument('--train-frac', type=float, default=0.75)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='results/channel_dropout_full.json')
    args = ap.parse_args()
    p_drops = [float(p) for p in args.p_drops.split(',')]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = MAEModel.from_pretrained(args.model_dir, filename='model.pt').to(device)
    model.eval()
    wells = fetch_wells(args.n_wells, skip=args.skip_wells)
    keys = sorted(wells)
    if len(keys) < 20:
        print(f'insufficient wells: {len(keys)}', file=sys.stderr)
        sys.exit(1)

    rng = np.random.default_rng(args.seed)
    # configs: single-channel drops + random masks at each p_drop
    configs = [('mask', (0, 1)), ('mask', (0, 2)), ('mask', (0, 3)),
               ('mask', (0, 4)), ('mask', (0, 5)), ('mask', (0, 6))]
    configs += [('mask', (p, k)) for p in p_drops for k in range(3)]  # 3 draws per p

    teacher, students = [], defaultdict(list)
    with torch.no_grad():
        for n, k in enumerate(keys):
            x = stack(wells[k]).to(device)
            teacher.append(model.predict(x)[0].cpu().numpy())
            for drop in range(6):
                xd = x.clone(); xd[:, drop] = 0
                students[('single', drop)].append(model.predict(xd)[0].cpu().numpy())
            for p in p_drops:
                for rep in range(3):
                    keep = rng.random(6) >= p
                    if not keep.any():
                        keep[rng.integers(6)] = True
                    xd = x.clone(); xd[:, ~keep] = 0
                    students[('random', (p, rep))].append(model.predict(xd)[0].cpu().numpy())
    teacher = np.stack(teacher)
    n_train = int(len(keys) * args.train_frac)
    tr, te = slice(0, n_train), slice(n_train, None)

    report = {'device': device, 'n_wells': len(keys), 'train_wells': n_train,
              'p_drops': p_drops, 'heldout_cosine': {}, 'status': 'PASS'}
    groups = [('single', d) for d in range(6)] + [('random', (p, r)) for p in p_drops for r in range(3)]
    for g in groups:
        S = np.stack(students[g])
        A = S[tr] - S[tr].mean(0, keepdims=True)
        B = teacher[tr] - teacher[tr].mean(0, keepdims=True)
        W = np.linalg.solve(A.T @ A + 1e-2 * np.eye(384), A.T @ B)
        mu_s, mu_t = S[tr].mean(0), teacher[tr].mean(0)
        before = float(cos(S[te], teacher[te]).mean())
        after = float(cos((S[te] - mu_s) @ W + mu_t, teacher[te]).mean())
        name = f'drop_ch{g[1]+1}' if g[0] == 'single' else f'p{g[1][0]}_rep{g[1][1]}'
        report['heldout_cosine'][name] = {'before': round(before, 4), 'after_head': round(after, 4)}
        if after <= before:
            report['status'] = 'FAIL'
    report['mean_before'] = round(float(np.mean([v['before'] for v in report['heldout_cosine'].values()])), 4)
    report['mean_after'] = round(float(np.mean([v['after_head'] for v in report['heldout_cosine'].values()])), 4)
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({'status': report['status'], 'n_wells': len(keys),
                      'mean_before': report['mean_before'], 'mean_after': report['mean_after']}))


if __name__ == '__main__':
    main()
