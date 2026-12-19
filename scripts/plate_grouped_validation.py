"""Pre-registered plate-grouped validation (plan §6 metric item).

Quantifies performance overestimation from plate leakage: compares
compound-gene AP when compound/gene profiles are built from the same
plates used for scoring (flat) versus from training plates only, with
held-out plates used for scoring (plate-grouped, 5-fold).

Pipeline: frozen OpenPhenom embeddings + best aggregation from the
hierarchical-aggregation ablation (plate mean centering + compound-side
dose hierarchy; gene side flat mean).

Metric: AP of EFAAR compound-gene interactions vs seeded random
negatives, mean over folds. Overestimation = flat AP - grouped AP.

Run: python scripts/plate_grouped_validation.py \
        --emb <emb.parquet> --meta <meta.csv> \
        --annot <compound_gene_interactions.csv> \
        [--out results/plate_grouped_validation.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def ap_at_k(scores_pos, scores_neg):
    y = np.concatenate([np.ones(len(scores_pos)), np.zeros(len(scores_neg))])
    s = np.concatenate([scores_pos, scores_neg])
    order = np.argsort(-s)
    y = y[order]
    cum = np.cumsum(y)
    prec = cum / (np.arange(len(y)) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def build_profiles(Z, df, rows, dose_hierarchy=True):
    """Profiles from `rows` (indices); returns (C, c_idx, G, g_idx)."""
    comp_p, names_c = {}, []
    for t, idx in df.loc[rows].groupby('treatment').indices.items():
        if df['perturbation_type'].iloc[idx[0]] != 'COMPOUND':
            continue
        v = Z[idx]
        if dose_hierarchy:
            conc = pd.to_numeric(df['concentration'], errors='coerce').values[idx]
            ok = ~np.isnan(conc)
            dm = [v[ok & (conc == c)].mean(0) for c in np.unique(conc[ok])]
            prof = np.median(np.stack(dm), 0) if dm else v.mean(0)
        else:
            prof = v.mean(0)
        comp_p[str(t)] = prof
    gene_p = {}
    for g, idx in df.loc[rows].groupby('gene').indices.items():
        if df['perturbation_type'].iloc[idx[0]] != 'CRISPR':
            continue
        gene_p[str(g)] = Z[idx].mean(0)
    C = np.stack(list(comp_p.values())) if comp_p else np.zeros((0, Z.shape[1]))
    G = np.stack(list(gene_p.values())) if gene_p else np.zeros((0, Z.shape[1]))
    return C, {k: i for i, k in enumerate(comp_p)}, G, {k: i for i, k in enumerate(gene_p)}


def score_pairs(C, ci, G, gi, pairs, rng, n_neg_per_pos=5):
    if not pairs:
        return None
    known = [(c, g) for c, g in pairs if c in ci and g in gi]
    if not known:
        return None
    Pc = np.stack([C[ci[c]] for c, _ in known])
    Pg = np.stack([G[gi[g]] for _, g in known])
    pos = (l2n(Pc) * l2n(Pg)).sum(1)
    nc = rng.choice(len(C), size=len(known) * n_neg_per_pos)
    ng = rng.choice(len(G), size=len(known) * n_neg_per_pos)
    neg = (l2n(C[nc]) * l2n(G[ng])).sum(1)
    return ap_at_k(pos, neg)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument('--emb', required=True)
    ap_.add_argument('--meta', required=True)
    ap_.add_argument('--annot', required=True)
    ap_.add_argument('--out', default='results/plate_grouped_validation.json')
    args = ap_.parse_args()

    emb = pd.read_parquet(args.emb)
    meta = pd.read_csv(args.meta, low_memory=False)
    df = meta.merge(emb, on='well_id', how='inner')
    feats = [c for c in df.columns if c.startswith('feature_')]
    X = df[feats].to_numpy(dtype=np.float32)
    plates = (df['plate'].astype(str) + '_' + df['experiment_name'].astype(str)).values
    unique_plates = np.unique(plates)
    print(f'wells={len(df)} plates={len(unique_plates)}')

    # plate mean centering (best from aggregation ablation)
    Z = X.copy()
    for p in unique_plates:
        idx = np.where(plates == p)[0]
        Z[idx] -= Z[idx].mean(0, keepdims=True)

    annot = pd.read_csv(args.annot)
    pos_pairs = sorted(set((str(t), str(g)) for t, g in
                            zip(annot['treatment'], annot['gene_symbol'])))

    rng = np.random.default_rng(0)
    # flat baseline: profiles from ALL plates
    C, ci, G, gi = build_profiles(Z, df, np.arange(len(df)))
    flat_ap = score_pairs(C, ci, G, gi, pos_pairs, rng)
    flat_seeds = [score_pairs(C, ci, G, gi, pos_pairs, np.random.default_rng(s)) for s in (1, 2)]

    # plate-grouped: 5-fold over plates
    fold_aps = []
    order = rng.permutation(len(unique_plates))
    folds = np.array_split(order, 5)
    for fi, fold in enumerate(folds):
        test_plates = set(unique_plates[fold])
        is_test = np.array([p in test_plates for p in plates])
        train_rows = np.where(~is_test)[0]
        test_rows = np.where(is_test)[0]
        # profiles from TRAIN plates; scoring wells from TEST plates
        Ct, cti, Gt, gti = build_profiles(Z, df, train_rows)
        # test-side profiles (per well-group on test plates) for scoring
        Cs, csi, Gs, gsi = build_profiles(Z, df, test_rows)
        # score: test-side compound profile vs train-side gene profile and vice versa
        pairs = [(c, g) for c, g in pos_pairs if (c in csi and g in gti) or (c in cti and g in gsi)]
        if not pairs:
            continue
        scores, negs = [], []
        for c, g in pairs:
            if c in csi and g in gti:
                scores.append(l2n(Cs[csi[c]].reshape(1, -1))[0] @ l2n(Gt[gti[g]].reshape(1, -1))[0])
            else:
                scores.append(l2n(Ct[cti[c]].reshape(1, -1))[0] @ l2n(Gs[gsi[g]].reshape(1, -1))[0])
        rngf = np.random.default_rng(100 + fi)
        neg = []
        for _ in range(len(scores) * 5):
            a, b = rngf.integers(len(Cs)), rngf.integers(len(Gt))
            neg.append(l2n(Cs[a].reshape(1, -1))[0] @ l2n(Gt[b].reshape(1, -1))[0])
        fold_aps.append(ap_at_k(np.array(scores), np.array(neg)))

    grouped_ap = float(np.mean(fold_aps))
    report = {
        'n_wells': int(len(df)), 'n_plates': int(len(unique_plates)),
        'n_pairs': len(pos_pairs),
        'flat_ap': round(flat_ap, 4),
        'flat_ap_seeds': [round(s, 4) for s in flat_seeds],
        'plate_grouped_ap': round(grouped_ap, 4),
        'plate_grouped_per_fold': [round(a, 4) for a in fold_aps],
        'overestimation': round(flat_ap - grouped_ap, 4),
        'overestimation_pct': round(100 * (flat_ap - grouped_ap) / flat_ap, 1),
        'protocol': 'plate-grouped validation (pre-registered 2026-12-19)',
    }
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
