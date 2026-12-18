"""Generate evidence CSVs for verify_candidates_v2.py (deterministic).

Rebuilds the same image-only scoring matrix used to rank candidates
(gen_null.py logic, seed 0), then writes the three v2 evidence files.
Usage:
  python scripts/gen_verify_v2_data.py <emb.parquet> <meta.csv> \
      <annotations_dir> <candidates_top10.csv>
"""
import warnings
import numpy as np
import pandas as pd
import sys
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings('ignore')

emb_path, meta_path, ann_dir, top10_path = sys.argv[1:5]
OUT = Path(__file__).resolve().parents[1] / 'results' / 'candidates' / 'verify_v2'
OUT.mkdir(parents=True, exist_ok=True)
N_NULL = 2000

meta = pd.read_csv(meta_path, low_memory=False)
emb = pd.read_parquet(emb_path)
df = meta.merge(emb, on='well_id')
df['perturbation'] = df['treatment'].apply(lambda x: x if '_control' in str(x) else str(x).split('_')[0])
fcols = [c for c in df.columns if c.startswith('feature_')]
X = df[fcols].to_numpy(dtype=np.float32)
ctrl = (df['perturbation'] == 'EMPTY_control').to_numpy()
pca = PCA().fit(X[ctrl])
Xp = pca.transform(X)
for b in df['experiment_name'].unique():
    ind = (df['experiment_name'] == b).to_numpy()
    Xp[ind] = StandardScaler().fit(Xp[ind & ctrl]).transform(Xp[ind])
df[fcols] = Xp
agg = df.groupby(['perturbation_type', 'perturbation', 'concentration'], dropna=False)[fcols].mean().reset_index()
genes = agg[agg.perturbation_type == 'CRISPR']
compounds = agg[(agg.perturbation_type == 'COMPOUND') & (~agg.perturbation.str.contains('_control'))]
gene_emb = genes.groupby('perturbation')[fcols].mean()
gene_mat = gene_emb.to_numpy(dtype=np.float32)
gene_ids = gene_emb.index.to_numpy()
comp = compounds.set_index(['perturbation', 'concentration'])[fcols]
comp_list = sorted(comp.index.get_level_values(0).unique())
M = np.vstack([cosine_similarity(comp.loc[c].to_numpy(dtype=np.float32), gene_mat).mean(axis=0) for c in comp_list])

top10 = pd.read_csv(top10_path)
known = pd.read_csv(f'{ann_dir}/compound_gene_interactions.csv')
canon = lambda s: str(s).upper()
known_pairs = {(canon(a), canon(b)) for a, b in zip(known.treatment, known.gene_symbol)}
selected = {(r.compound, r.gene) for r in top10.itertuples()}
gi = {g: j for j, g in enumerate(gene_ids)}
ci = {c: i for i, c in enumerate(comp_list)}

# replicate the exact null sample from gen_null.py (seed 0)
rng = np.random.default_rng(0)
rows = []
nc, ng = M.shape
seen = set()
while len(rows) < N_NULL:
    i, j = rng.integers(nc), rng.integers(ng)
    cp, gp = comp_list[i], gene_ids[j]
    if (canon(cp), canon(gp)) in known_pairs or (cp, gp) in selected or (cp, gp) in seen:
        continue
    seen.add((cp, gp))
    rows.append({'compound': cp, 'gene': gp, 'i': i, 'j': j, 'value': float(M[i, j])})
null = pd.DataFrame(rows)
null.drop(columns=['i', 'j']).to_csv(OUT / 'null_pairs_identified.csv', index=False)
nv = null.value.to_numpy()
p99 = round(float(np.quantile(nv, 0.99)), 6)

cand = [(r.compound, r.gene, float(r.mean_cosine)) for r in top10.itertuples()]

# (a) p99 margin
rows_a = [{'condition': 'cand', 'group': f'c{k}', 'value': round(v, 6), 'uncertainty': 0, 'unit': 'cosine', 'kind': 'observed'} for k, (_, _, v) in enumerate(cand)]
rows_a += [{'condition': 'p99', 'group': f'c{k}', 'value': p99, 'uncertainty': 0, 'unit': 'cosine', 'kind': 'observed'} for k in range(len(cand))]
pd.DataFrame(rows_a).to_csv(OUT / 'p99_margin.csv', index=False)

# (b) rank-based empirical p (one-added)
emp_p = (1 + (nv[None, :] >= np.array([v for _, _, v in cand])[:, None]).sum(1)) / (1 + len(nv))
rows_b = [{'condition': 'emp_p', 'group': f'c{k}', 'value': round(float(p), 8), 'uncertainty': 0, 'unit': 'p', 'kind': 'observed'} for k, p in enumerate(emp_p)]
rows_b += [{'condition': 'zero', 'group': f'c{k}', 'value': 0, 'uncertainty': 0, 'unit': 'p', 'kind': 'observed'} for k in range(len(cand))]
pd.DataFrame(rows_b).to_csv(OUT / 'rank_based.csv', index=False)

# (c) hub correction: two-way centering (compound & gene means removed)
grand = M.mean()
R = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + grand
null_res = R[null.i.to_numpy(), null.j.to_numpy()]
p99r = round(float(np.quantile(null_res, 0.99)), 6)
cand_res = np.array([R[ci[c], gi[g]] for c, g, _ in cand])
rows_c = [{'condition': 'cand_res', 'group': f'c{k}', 'value': round(float(v), 6), 'uncertainty': 0, 'unit': 'resid_cosine', 'kind': 'observed'} for k, v in enumerate(cand_res)]
rows_c += [{'condition': 'p99_res', 'group': f'c{k}', 'value': p99r, 'uncertainty': 0, 'unit': 'resid_cosine', 'kind': 'observed'} for k in range(len(cand))]
pd.DataFrame(rows_c).to_csv(OUT / 'hub_corrected.csv', index=False)

print('null mean %.4f p99 %.4f | cand-p99 min %.4f | emp_p max %.6f | resid p99 %.4f cand_res min %.4f'
      % (nv.mean(), p99, (np.array([v for _, _, v in cand]) - p99).min(), emp_p.max(), p99r, cand_res.min()))
