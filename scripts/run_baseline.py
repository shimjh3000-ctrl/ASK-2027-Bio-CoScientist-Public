import hashlib
import json
import os
import random
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np

n_seeds = int(os.environ.get('MAX_SEEDS', '1'))
ALIGNER = os.environ.get('ALIGNER', 'control_pca')
full = n_seeds >= 100
out = Path('results')
out.mkdir(exist_ok=True)
manifest = {'status': 'running', 'seeds': n_seeds, 'full_reproduction': full,
            'upstream_commit': '2935f21f84898fc26e2a9a40bdaee685c8e63fb6',
            'scvi_stubbed': True,
            'aligner': ALIGNER,
            'started_unix': time.time()}

# The upstream efaar_benchmarking.efaar module imports scvi.model.SCVI at module
# top level. This notebook path (public OpenPhenom embeddings) never calls SCVI,
# and scvi-tools pulls a full CUDA toolchain that exceeds runner disk. Stub it.
scvi = types.ModuleType('scvi')
scvi_model = types.ModuleType('scvi.model')
scvi_model.SCVI = None
scvi.model = scvi_model
sys.modules.setdefault('scvi', scvi)
sys.modules.setdefault('scvi.model', scvi_model)

# Ablation switch for the embedding aligner (upstream default: control-PCA
# center-scale). 'tvn' swaps in upstream typical-variation normalization so the
# two aligners can be compared on the same evaluation. Applied before the
# notebook cells run; the notebook itself is executed unmodified.
if ALIGNER in ('tvn', 'none'):
    import efaar_benchmarking.efaar as _ef
    if ALIGNER == 'tvn':
        _ef.pca_centerscale_on_controls = _ef.tvn_on_controls
    else:
        from sklearn.preprocessing import StandardScaler

        def _plain(embeddings, metadata, pert_col, control_key, batch_col=None):
            import numpy as _np
            return StandardScaler().fit_transform(_np.asarray(embeddings))
        _ef.pca_centerscale_on_controls = _plain

ns = {'__name__': '__main__', 'display': lambda *args, **kwargs: None}
random.seed(0)
np.random.seed(0)
try:
    nb = json.loads(Path('upstream/RxRx3-core_benchmarks/rxrx3_core_benchmarks_openphenom.ipynb').read_text())
    for i, cell in enumerate(nb['cells'][:14]):
        if cell['cell_type'] != 'code':
            continue
        code = ''.join(cell['source'])
        if 'for seed in range(100):' in code:
            code = code.replace('for seed in range(100):', f'for seed in range({n_seeds}):')
        manifest['last_cell'] = i
        exec(compile(code, f'upstream_cell_{i}', 'exec'), ns)
    ns['bmdb_metrics'].to_csv(out / 'gene_gene_recall.csv', index=False)
    ns['compound_results'].to_csv(out / 'compound_gene_seed0.csv', index=False)
    manifest['status'] = 'succeeded_full_reproduction' if full else 'succeeded_one_seed_only'
except Exception:
    manifest['status'] = 'failed'
    manifest['traceback'] = traceback.format_exc()
    raise
finally:
    manifest['elapsed_seconds'] = time.time() - manifest['started_unix']
    manifest['data_sha256'] = {}
    for p in Path('data').glob('*'):
        if p.is_file():
            h = hashlib.sha256()
            with p.open('rb') as f:
                for block in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(block)
            manifest['data_sha256'][p.name] = h.hexdigest()
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
