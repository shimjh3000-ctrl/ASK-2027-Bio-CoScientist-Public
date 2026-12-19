import pandas as pd, numpy as np, json
meta = pd.read_csv('/home/user/workspace/cand/meta.csv', low_memory=False)
emb = pd.read_parquet('/home/user/workspace/cand/emb.parquet')
df = meta.merge(emb, on='well_id', how='inner')
feats = [c for c in df.columns if c.startswith('feature_')]
X = df[feats].to_numpy(np.float32)
plates = (df.plate.astype(str)+'_'+df.experiment_name.astype(str)).values
Z = X.copy()
for p in np.unique(plates):
    idx = np.where(plates==p)[0]
    Z[idx] -= Z[idx].mean(0,keepdims=True)
df['_i'] = range(len(df))
def l2(v): return v/(np.linalg.norm(v)+1e-8)
pairs = [('Gemcitabine hydrochloride','COPB2','Card5'),
         ('AMN 082 dihydrochloride','MDM2','Card8'),
         ('AMN 082 dihydrochloride','COPB2','Card9')]
report = {}
for comp, gene, card in pairs:
    c = df[df.treatment.astype(str)==comp]
    g = df[df.gene.astype(str)==gene]
    gprof = Z[g._i.values].mean(0)
    # dose response
    conc = pd.to_numeric(c.concentration, errors='coerce')
    dose_scores = {}
    for d in sorted(conc.dropna().unique()):
        idx = c._i.values[~conc.isna().values & (conc.values==d)]
        dose_scores[float(d)] = round(float(l2(Z[idx].mean(0)) @ l2(gprof)),4)
    # high-dose (top 3 concs) mean score
    top3 = sorted(dose_scores)[-3:]
    hi = np.mean([dose_scores[d] for d in top3])
    lo = np.mean([dose_scores[d] for d in sorted(dose_scores)[:3]])
    # per-guide consistency
    guides = {}
    for guide, idx in c if False else []:
        pass
    per_guide = {}
    for guide in g.treatment.astype(str).unique():
        idx = g[g.treatment.astype(str)==guide]._i.values
        if len(idx) >= 2:
            # compound high-dose profile vs this guide profile
            hi_idx = c._i.values[np.isin(conc.values, top3)]
            cprof = Z[hi_idx].mean(0)
            per_guide[guide] = round(float(l2(cprof) @ l2(Z[idx].mean(0))),4)
    report[card] = {'compound': comp, 'gene': gene,
        'n_compound_wells': int(len(c)), 'n_gene_wells': int(len(g)),
        'dose_scores': dose_scores,
        'high3_mean': round(float(hi),4), 'low3_mean': round(float(lo),4),
        'dose_monotonic_gain': round(float(hi-lo),4),
        'per_guide_cosine': per_guide,
        'guide_range': [round(min(per_guide.values()),4), round(max(per_guide.values()),4)] if per_guide else None}
print(json.dumps(report, indent=1))
json.dump(report, open('/tmp/novel_pairs.json','w'), indent=1)
