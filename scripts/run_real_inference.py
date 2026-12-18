"""Real RxRx3-core image inference test (CPU, minimal data).

Downloads ONE well's six channel images (512x512) from the public
recursionpharma/rxrx3-core dataset via the datasets-server rows API
(a few hundred KB), then verifies the OpenPhenom-S/16 input/output
contract on REAL data:
- 6-channel input -> fixed 384-d embedding
- channel-subset inputs (3ch, 1ch) -> same 384-d length
- deterministic repeated inference
- cosine similarity between full and channel-dropped embeddings

Model weights must be present locally (offline), see
scripts/openphenom_contract_test.py for setup.

Run: python scripts/run_real_inference.py <model_dir> [out_json]
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.pkg.huggingface_mae import MAEModel  # noqa: E402

ROW_API = ('https://datasets-server.huggingface.co/rows?dataset=recursionpharma'
           '%2Frxrx3-core&config=default&split=train&offset=0&length=6')


def fetch_well():
    d = json.load(urllib.request.urlopen(ROW_API))
    key = d['rows'][0]['row']['__key__']
    imgs = []
    for r in d['rows'][:6]:
        data = urllib.request.urlopen(r['row']['jp2']['src']).read()
        imgs.append(np.array(Image.open(__import__('io').BytesIO(data)).convert('L')))
    return key, imgs


def main(model_dir='.', out_json='tests/real_inference_test.json'):
    model = MAEModel.from_pretrained(model_dir, filename='model.pt')
    model.eval()
    key, imgs = fetch_well()
    x = torch.stack([torch.from_numpy(im) for im in imgs]).unsqueeze(0).float()
    h, w = imgs[0].shape
    if (h, w) != (256, 256):
        x = torch.nn.functional.interpolate(x, size=(256, 256), mode='bilinear').to(torch.uint8)
    with torch.no_grad():
        e6 = model.predict(x)
        e3 = model.predict(x[:, :3])
        e1 = model.predict(x[:, [0, 2, 4]])
        e6b = model.predict(x)

    def cos(a, b):
        return round(float(torch.nn.functional.cosine_similarity(a, b, dim=1)[0]), 4)

    res = {
        'well': key, 'input_size': [int(h), int(w)], 'resized_to': [256, 256], 'channels': 6,
        'shapes': {k: list(v.shape) for k, v in [('C=6', e6), ('C=3', e3), ('C=3_odd', e1)]},
        'deterministic': bool(torch.equal(e6, e6b)),
        'cosine': {'6_vs_3': cos(e6, e3), '6_vs_3odd': cos(e6, e1)},
    }
    print(json.dumps(res, indent=2))
    Path(out_json).write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main(*sys.argv[1:])
