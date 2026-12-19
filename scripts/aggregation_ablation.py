"""Pre-registered hierarchical-aggregation ablation (plan week-2 item).

Compares aggregation strategies for compound-gene recovery on frozen
OpenPhenom embeddings (no model training, image pipeline unchanged):

  axis 1 plate correction: none / per-plate mean centering (TVN-proxy)
  axis 2 compound side  : flat well mean / dose-level mean then
                          median across doses (dose hierarchy)
  axis 3 gene side     : flat well mean / plate-level mean then
                          median across plates (plate hierarchy)

Metric: average precision (AP) for ranking known compound-gene
interactions (EFAAR compound_gene_interactions.csv, restricted to
treatments/genes present in the embedding) above seeded random
negative pairs (5 negatives per positive, 3 seeds, mean AP reported).

Protocol registered in docs/research-plan.md (2026-12-19, week-2 item).

Run: python scripts/aggregation_ablation.py \
        --emb <emb.parquet> --meta <meta.csv> \
        --annot <compound_gene_interactions.csv> \
        [--out results/aggregation_ablation.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def cos(a, b):
    return l2n(a) @ l2n(b).T


def ap_at_k(scores_pos, scores_neg):
    """AP for ranking positives above negatives (all pairs weighted equal)."""
    y = np.concatenate([np.ones(len(scores_pos)), np.zeros(len(scores_neg))])
    s = np.concatenate([scores_pos, scores_neg])
    order = np.argsort(-s)
    y = y[order]
    cum = np.cumsum(y)
    prec = cum / (np.arange(len(y)) + 1)
    return float((prec * y).sum() / max(y.sum(), 1))


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument('--emb', required=True)
    ap_.add_argument('--meta', required=True)
    ap_.add_argument('--annot', required=True)
    ap_.add_argument('--out', default='results/aggregation_ablation.json')
    args = ap_.parse_args()

    emb = pd.read_parquet(args.emb)
    meta = pd.read_csv(args.meta, low_memory=False)
    df = meta.merge(emb, on='well_id', how='inner')
    feats = [c for c in df.columns if c.startswith('feature_')]
    X = df[feats].to_numpy(dtype=np.float32)
    print(f'wells={len(df)} dims={len(feats)}')

    # axis 1: plate centering
    variants = {}
    for plate_mode in ('none', 'center'):
        Z = X.copy()
        if plate_mode == 'center':
            plates = (df['plate'].astype(str) + '_' + df['experiment_name'].astype(str)).values
            for p in np.unique(plates):
                idx = np.where(plates == p)[0]
                Z[idx] -= Z[idx].mean(0, keepdims=True)
        comp = df['treatment'].astype(str).values
        gene = df['gene'].astype(str).values
        conc = pd.to_numeric(df['concentration'], errors='coerce').values

        for c_agg in ('flat', 'dose'):
            comp_profiles = []
            names_c = []
            for t, idx in df.groupby('treatment').indices.items():
                if df['perturbation_type'].iloc[idx[0]] != 'COMPOUND':
                    continue
                v = Z[idx]
                if c_agg == 'flat':
                    prof = v.mean(0)
                else:
                    cs = conc[idx]
                    ok = ~np.isnan(cs)
                    dose_means = []
                    for c in np.unique(cs[ok]):
                        dose_means.append(v[ok & (cs == c)].mean(0))
                    prof = np.median(np.stack(dose_means), 0) if dose_means else v.mean(0)
                comp_profiles.append(prof)
                names_c.append(str(t))
            C = np.stack(comp_profiles)
            c_idx = {n: i for i, n in enumerate(names_c)}

            for g_agg in ('flat', 'plate'):
                gene_profiles = []
                names_g = []
                pl = (df['plate'].astype(str) + '_' + df['experiment_name'].astype(str)).values
                for g, idx in df.groupby('gene').indices.items():
                    if df['perturbation_type'].iloc[idx[0]] != 'CRISPR':
                        continue
                    v = Z[idx]
                    if g_agg == 'flat':
                        prof = v.mean(0)
                    else:
                        pl_of = pl[idx]
                        plate_means = []
                        for p in np.unique(pl_of):
                            plate_means.append(v[pl_of == p].mean(0))
                        prof = np.median(np.stack(plate_means), 0) if plate_means else v.mean(0)
                    gene_profiles.append(prof)
                    names_g.append(str(g))
                G = np.stack(gene_profiles)
                g_idx = {n: i for i, n in enumerate(names_g)}
                variants[(plate_mode, c_agg, g_agg)] = (C, c_idx, G, g_idx)

    annot = pd.read_csv(args.annot)
    pos_pairs = [(str(t), str(g)) for t, g in zip(annot['treatment'], annot['gene_symbol'])]
    results = {}
    rng_master = np.random.default_rng(0)
    for key, (C, c_idx, G, g_idx) in variants.items():
        known = [(c, g) for c, g in pos_pairs if c in c_idx and g in g_idx]
        known = sorted(set(known))
        if not known:
            continue
        Pc = np.stack([C[c_idx[c]] for c, _ in known])
        Pg = np.stack([G[g_idx[g]] for _, g in known])
        pos_scores = (l2n(Pc) * l2n(Pg)).sum(1)
        aps = []
        for seed in range(3):
            rng = np.random.default_rng(seed)
            neg_c = rng.choice(len(C), size=len(known) * 5)
            neg_g = rng.choice(len(G), size=len(known) * 5)
            Nc, Ng = C[neg_c], G[neg_g]
            neg_scores = (l2n(Nc) * l2n(Ng)).sum(1)
            aps.append(ap_at_k(pos_scores, neg_scores))
        results['/'.join(key)] = {
            'n_pairs': len(known),
            'AP_mean': round(float(np.mean(aps)), 4),
            'AP_per_seed': [round(a, 4) for a in aps],
        }
    best = max(results, key=lambda k: results[k]['AP_mean'])
    report = {'n_wells': int(len(df)), 'results': results,
              'best': best,
              'protocol': 'hierarchical aggregation ablation (pre-registered 2026-12-19)'}
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
