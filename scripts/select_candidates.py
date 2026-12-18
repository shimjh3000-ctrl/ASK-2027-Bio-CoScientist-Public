"""Novel compound-gene candidate selection from image embeddings only.

Compliance: uses ONLY image-derived embeddings and plate/experiment metadata.
Known-relation annotations are used EXCLUSIVELY to exclude already-known pairs
after ranking -- never as a training or inference signal.

Pipeline (mirrors the upstream RxRx3-core OpenPhenom benchmark preprocessing):
1. merge public OpenPhenom embeddings with metadata
2. control-PCA + per-experiment control center-scale (same aligner family)
3. aggregate wells -> perturbation x concentration mean embeddings
4. gene (CRISPR) mean embedding across guides/concentrations
5. cosine(compound@concentration, gene) per concentration
6. rank by mean similarity with dose-consistency requirement
7. exclude known pairs (benchmark annotations) and control rows
8. emit top-N novel candidate pairs as evidence-backed candidates

Run: python select_candidates.py <emb.parquet> <meta.csv> <annotations_dir> [N]
"""
import sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

TOP_N = int(sys.argv[4]) if len(sys.argv) > 4 else 10
emb_path, meta_path, ann_dir = sys.argv[1:4]

meta = pd.read_csv(meta_path, low_memory=False)
emb = pd.read_parquet(emb_path)
df = meta.merge(emb, on='well_id')
df['perturbation'] = df['treatment'].apply(lambda x: x if '_control' in str(x) else str(x).split('_')[0])
fcols = [c for c in df.columns if c.startswith('feature_')]
X = df[fcols].to_numpy(dtype=np.float32)

# control-PCA + per-experiment center-scale on EMPTY_control wells
ctrl = (df['perturbation'] == 'EMPTY_control').to_numpy()
pca = PCA().fit(X[ctrl])
Xp = pca.transform(X)
for b in df['experiment_name'].unique():
    ind = (df['experiment_name'] == b).to_numpy()
    cind = ind & ctrl
    Xp[ind] = StandardScaler().fit(Xp[cind]).transform(Xp[ind])
df[fcols] = Xp

# perturbation x concentration aggregation (guide-level first, like dose/guide hierarchy)
agg = df.groupby(['perturbation_type', 'perturbation', 'concentration'], dropna=False)[fcols].mean().reset_index()

genes = agg[agg.perturbation_type == 'CRISPR']
compounds = agg[(agg.perturbation_type == 'COMPOUND') & (~agg.perturbation.str.contains('_control'))]

# gene embedding: mean across concentrations (NaN) -> per-gene vector
gene_emb = genes.groupby('perturbation')[fcols].mean()
comp_by_conc = compounds.set_index(['perturbation', 'concentration'])[fcols]

known = pd.read_csv(f'{ann_dir}/compound_gene_interactions.csv')
known_pairs = set(zip(known.treatment, known.gene_symbol))
# extend with any casing variants present in data
def canon(s): return str(s).upper()
known_pairs = {(canon(a), canon(b)) for a, b in known_pairs}

gene_mat = gene_emb.to_numpy(dtype=np.float32)
gene_ids = gene_emb.index.to_numpy()
results = []
comp_list = sorted(comp_by_conc.index.get_level_values(0).unique())
for comp in comp_list:
    sub = comp_by_conc.loc[comp]
    sims = cosine_similarity(sub.to_numpy(dtype=np.float32), gene_mat)  # (n_conc, n_genes)
    mean_sim = sims.mean(axis=0)
    dose_consist = (sims > 0).sum(axis=0) / sims.shape[0]
    # concentration-weighted max-concentration similarity
    try:
        maxrow = sub.index.get_loc(max(s for s in sub.index if s == s))
        max_sim = sims[maxrow]
    except Exception:
        max_sim = sims[-1]
    for j, g in enumerate(gene_ids):
        if (canon(comp), canon(g)) in known_pairs:
            continue
        results.append({'compound': comp, 'gene': g, 'mean_cosine': float(mean_sim[j]),
                        'dose_consistency': float(dose_consist[j]),
                        'max_conc_cosine': float(max_sim[j]),
                        'n_concentrations': int(sims.shape[0])})

r = pd.DataFrame(results)
r = r[(r.dose_consistency >= 0.75) & (r.n_concentrations >= 4)]  # dose-robust candidates only
r = r.sort_values('mean_cosine', ascending=False).head(TOP_N)
r['rank'] = range(1, len(r) + 1)
r.to_csv('candidates_top10.csv', index=False)
print(r.to_string(index=False))
