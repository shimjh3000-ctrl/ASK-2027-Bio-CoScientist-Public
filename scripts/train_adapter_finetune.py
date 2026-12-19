"""Pre-registered low-rank adapter fine-tuning protocol (v1.2 §2).

Expansion path beyond the closed-form linear head: a rank-r bottleneck
adapter (384 -> r -> 384, cosine loss, Adam, few epochs) trained on
channel-dropped student embeddings to recover the full 6-channel teacher.
This script validates the protocol at reduced scale; at full scale it is
the identical command with a larger --n-wells (GPU auto-detected).

Success criterion (pre-registered): adapter matches or exceeds the
closed-form ridge head on held-out recovery for every single-channel drop.

Run: python scripts/train_adapter_finetune.py <model_dir> \
        [--n-wells 100] [--rank 16] [--epochs 50] \
        [--out results/adapter_finetune.json]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('--n-wells', type=int, default=100)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--out', default='results/adapter_finetune.json')
    args = ap.parse_args()
    torch.manual_seed(0)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = MAEModel.from_pretrained(args.model_dir, filename='model.pt').to(device)
    model.eval()
    wells = fetch_wells(args.n_wells)
    keys = sorted(wells)
    n = len(keys)
    n_tr = int(n * 0.75)
    tr, te = slice(0, n_tr), slice(n_tr, None)

    teacher, students = [], defaultdict(list)
    with torch.no_grad():
        for k in keys:
            x = stack(wells[k]).to(device)
            teacher.append(model.predict(x)[0].cpu().numpy())
            for drop in range(6):
                xd = x.clone()
                xd[:, drop] = 0
                students[drop].append(model.predict(xd)[0].cpu().numpy())
    teacher = np.stack(teacher)

    def tn(a):
        return torch.tensor(a, dtype=torch.float32, device=device)

    report = {'device': device, 'n_wells': n, 'rank': args.rank,
              'epochs': args.epochs, 'heldout_cosine': {}, 'status': 'PASS'}
    for drop in range(6):
        S = np.stack(students[drop])
        A, B = S[tr] - S[tr].mean(0, keepdims=True), teacher[tr] - teacher[tr].mean(0, keepdims=True)
        lam = 1e-2
        W = np.linalg.solve(A.T @ A + lam * np.eye(384), A.T @ B)
        mu_s, mu_t = S[tr].mean(0), teacher[tr].mean(0)
        after_ridge = ((S[te] - mu_s) @ W + mu_t)

        # low-rank adapter
        ad = torch.nn.Sequential(torch.nn.Linear(384, args.rank),
                                 torch.nn.GELU(),
                                 torch.nn.Linear(args.rank, 384)).to(device)
        opt = torch.optim.Adam(ad.parameters(), lr=1e-3)
        S_tr, T_tr = tn(S[tr]), tn(teacher[tr])

        def unit(v):
            return v / (v.norm(dim=1, keepdim=True) + 1e-8)

        for _ in range(args.epochs):
            opt.zero_grad()
            loss = (1 - (unit(ad(S_tr)) * unit(T_tr)).sum(1)).mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            adapted = ad(tn(S[te])).cpu().numpy()

        def cos(a, b):
            an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
            bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
            return float((an * bn).sum(1).mean())

        report['heldout_cosine'][f'drop_ch{drop+1}'] = {
            'after_ridge': round(cos(after_ridge, teacher[te]), 4),
            'after_adapter': round(cos(adapted, teacher[te]), 4),
        }
        if report['heldout_cosine'][f'drop_ch{drop+1}']['after_adapter'] < \
           report['heldout_cosine'][f'drop_ch{drop+1}']['after_ridge']:
            report['status'] = 'FAIL'
    report['mean_adapter'] = round(float(np.mean(
        [v['after_adapter'] for v in report['heldout_cosine'].values()])), 4)
    report['mean_ridge'] = round(float(np.mean(
        [v['after_ridge'] for v in report['heldout_cosine'].values()])), 4)
    report['protocol'] = 'research-plan v1.2 §2 (pre-registered)'
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({'status': report['status'], 'mean_ridge': report['mean_ridge'],
                      'mean_adapter': report['mean_adapter']}))


if __name__ == '__main__':
    main()
