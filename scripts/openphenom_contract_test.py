"""OpenPhenom-S/16 input/output contract test (CPU, offline).

Verifies that the public pretrained model emits a FIXED-LENGTH embedding
(384-d) for variable channel counts (1/3/5/6) and that inference is
deterministic. Weights are downloaded once from
huggingface.co/recursionpharma/OpenPhenom and loaded from local disk.

Run: python scripts/openphenom_contract_test.py <path_to_model_dir>
Model dir must contain huggingface_mae.py and its sibling modules
(loss, normalizer, mae_modules, mae_utils, masking, vit), config.json,
and the weights file (the HF release is a torch zip archive despite the
.safetensors name; copy it to model.pt and pass filename='model.pt').
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.pkg.huggingface_mae import MAEModel  # noqa: E402


def main(model_dir='.'):
    model = MAEModel.from_pretrained(model_dir, filename='model.pt')
    model.eval()
    weights = Path(model_dir) / 'model.safetensors'
    res = {'model_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(), 'tests': {}}
    torch.manual_seed(0)
    for C in [6, 5, 3, 1]:
        x = torch.randint(0, 255, (2, C, 256, 256), dtype=torch.uint8)
        t0 = time.time()
        with torch.no_grad():
            e = model.predict(x)
        res['tests'][f'C={C}'] = {'shape': list(e.shape), 'seconds': round(time.time() - t0, 2)}
    x = torch.randint(0, 255, (1, 6, 256, 256), dtype=torch.uint8)
    with torch.no_grad():
        a, b = model.predict(x), model.predict(x)
    res['deterministic'] = bool(torch.equal(a, b))
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '.')
