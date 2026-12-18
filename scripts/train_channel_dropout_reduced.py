"""Reduced-scale channel-dropout training on REAL RxRx3-core images (CPU).

GPU-independent execution of the pre-registered channel-dropout protocol
(scripts/train_channel_dropout.py) at reduced scale:

- downloads ~24 wells (6 channels each) via the datasets-server rows API
- teacher: full 6-channel OpenPhenom embedding per well
- student inputs: each of the 6 single-channel-dropped variants per well
- trains a linear 384x384 projection head on cosine loss
  (18 wells train / 6 wells held-out)
- reports held-out cosine recovery per dropped channel, before vs after

Success proxy (pre-registered for the reduced run): held-out mean cosine
after the head is higher than before for every dropped channel.

Run: python scripts/train_channel_dropout_reduced.py <model_dir> [out_json]
"""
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
N_WELLS = 24
TRAIN_WELLS = 18


def fetch_wells():
    rows = []
    for off in (0, 100):
        d = json.load(urllib.request.urlopen(API.format(o=off)))
        rows += d['rows']
        if len(rows) >= N_WELLS * 6:
            break
    wells = defaultdict(dict)
    for r in rows:
        key = r['row']['__key__']
        well, ch = key.rsplit('_', 1)
        if ch.isdigit():
            wells[well][int(ch)] = r['row']['jp2']['src']
    wells = {w: c for w, c in wells.items() if len(c) == 6}
    out = {}
    for w, chs in list(wells.items())[:N_WELLS]:
        imgs = []
        for i in range(1, 7):
            data = urllib.request.urlopen(chs[i]).read()
            imgs.append(np.array(Image.open(io.BytesIO(data)).convert('L')))
        out[w] = imgs
    return out


def stack(imgs):
    x = torch.stack([torch.from_numpy(im) for im in imgs]).unsqueeze(0).float()
    if imgs[0].shape != (256, 256):
        x = torch.nn.functional.interpolate(x, size=(256, 256), mode='bilinear').to(torch.uint8).float()
    return x


def main(model_dir='.', out_json='results/channel_dropout_reduced.json'):
    model = MAEModel.from_pretrained(model_dir, filename='model.pt')
    model.eval()
    wells = fetch_wells()
    keys = sorted(wells)
    teacher, students = [], defaultdict(list)  # students[drop_ch] -> list
    with torch.no_grad():
        for k in keys:
            imgs = wells[k]
            x = stack(imgs)
            teacher.append(model.predict(x)[0].numpy())
            for drop in range(6):
                xd = x.clone()
                xd[:, drop] = 0
                students[drop].append(model.predict(xd)[0].numpy())
    teacher = np.stack(teacher)  # (N,384)

    def cos(a, b):
        an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
        bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
        return (an * bn).sum(1)

    tr, te = slice(0, TRAIN_WELLS), slice(TRAIN_WELLS, None)
    report = {'n_wells': len(keys), 'train_wells': TRAIN_WELLS, 'channels': 6,
              'heldout_cosine': {}, 'status': 'PASS'}
    for drop in range(6):
        S = np.stack(students[drop])  # (N,384)
        # closed-form ridge regression on train wells, cosine-aligned
        A = S[tr] - S[tr].mean(0, keepdims=True)
        B = teacher[tr] - teacher[tr].mean(0, keepdims=True)
        lam = 1e-2
        W = np.linalg.solve(A.T @ A + lam * np.eye(384), A.T @ B)
        mu_s, mu_t = S[tr].mean(0), teacher[tr].mean(0)
        before = float(cos(S[te], teacher[te]).mean())
        after = float(cos((S[te] - mu_s) @ W + mu_t, teacher[te]).mean())
        report['heldout_cosine'][f'drop_ch{drop+1}'] = {
            'before': round(before, 4), 'after_head': round(after, 4),
        }
        if after <= before:
            report['status'] = 'FAIL'
    report['mean_before'] = round(float(np.mean([v['before'] for v in report['heldout_cosine'].values()])), 4)
    report['mean_after'] = round(float(np.mean([v['after_head'] for v in report['heldout_cosine'].values()])), 4)
    Path(out_json).parent.mkdir(exist_ok=True)
    Path(out_json).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
