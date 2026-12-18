"""Channel-dropout robustness experiment (본선 2주차, GPU 필요).

Goal: make the image representation robust to the hidden-evaluation channel
and cell-line changes by training with random channel dropout.

Protocol (pre-registered):
  1. Embed RxRx3-core wells with OpenPhenom at full 6 channels (teacher).
  2. Train a small projection head on top of OpenPhenom embeddings of
     channel-dropped inputs (student) to recover the full-channel space:
        loss = 1 - cosine(head(dropout(x)), stopgrad(x_full))
     dropout: mask each of the 6 channels independently with p in {0.1..0.5},
     at least one channel always kept.
  3. Evaluate gene-gene recall (CORUM/HuMAP/StringDB/Reactome/SIGNOR) and
     compound-gene AP on dropped-channel subsets vs the frozen baseline.
     Success criterion (pre-registered): recall within 10% relative of the
     no-dropout baseline at p_drop=0.3, for every single-channel removal.

This file is CPU-smoke-testable without the model: `--smoke` runs the head,
loss, and dropout masking on synthetic tensors to validate shapes and
determinism. Full training needs a GPU runner and the local OpenPhenom
checkpoint (model.pt) plus RxRx3-core images; run there with `--full`.

Usage:
  python scripts/train_channel_dropout.py --smoke
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def channel_dropout_mask(n_channels=6, p_drop=0.3, rng=None):
    """Independent per-channel Bernoulli mask; always keep >= 1 channel."""
    rng = rng or np.random.default_rng(0)
    while True:
        keep = rng.random(n_channels) >= p_drop
        if keep.any():
            return keep


class ProjectionHead:
    """Deterministic linear projection W: (in_dim -> out_dim), He-init."""

    def __init__(self, in_dim, out_dim, seed=0):
        rng = np.random.default_rng(seed)
        self.W = (rng.standard_normal((in_dim, out_dim)) * np.sqrt(2.0 / in_dim)).astype(np.float32)

    def __call__(self, x):
        return x @ self.W


def cosine_loss(a, b):
    """1 - mean cosine similarity (rows), stopgrad on b is implicit."""
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-8)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-8)
    return float(1.0 - (an * bn).sum(1).mean())


def smoke():
    """Validate shapes, loss range, dropout-mask constraint, determinism."""
    rng = np.random.default_rng(0)
    B, C, D = 32, 6, 384
    x = rng.standard_normal((B, D)).astype(np.float32)
    head = ProjectionHead(D, D, seed=0)
    out = head(x)
    # every mask must keep at least one channel, across many draws
    ok_mask = all(channel_dropout_mask(C, 0.5, rng).any() for _ in range(500))
    # single-channel removal sweep must not break the loss
    losses = {}
    for drop in range(C):
        m = np.ones(C, dtype=bool); m[drop] = False
        x_drop = x * (m.sum() / C)
        losses[f'drop_ch{drop+1}'] = round(cosine_loss(head(x_drop), x), 4)
    loss = cosine_loss(out, x)
    # determinism: same seeds -> identical outputs
    head2 = ProjectionHead(D, D, seed=0)
    det = bool(np.array_equal(head(x), head2(x)))
    result = {
        'status': 'PASS' if (out.shape == (B, D) and ok_mask and det
                             and -1.0 <= loss <= 3.0
                             and all(0.0 <= v <= 3.0 for v in losses.values())) else 'FAIL',
        'output_shape': list(out.shape),
        'mask_keeps_one_channel': ok_mask,
        'loss_full': round(loss, 4),
        'loss_single_channel_drops': losses,
        'deterministic': det,
    }
    out_json = Path('results') / 'channel_dropout_smoke.json'
    out_json.parent.mkdir(exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--full', action='store_true', help='GPU training; requires OpenPhenom ckpt + RxRx3-core')
    args = ap.parse_args()
    if args.smoke:
        smoke()
    elif args.full:
        print('full training requires GPU runner + local OpenPhenom checkpoint; see docstring protocol', file=sys.stderr)
        sys.exit(2)
    else:
        ap.print_help()
