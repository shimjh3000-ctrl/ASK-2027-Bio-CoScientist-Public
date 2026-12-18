"""Reusable provenance utilities ported from the fgv-repro pattern.

Generic pieces only (experiment-agnostic):
- run manifest creation with status, elapsed time, and traceback capture
- SHA-256 hashing of data files
- environment freeze snapshot

The experiment-specific runner logic of fgv-repro (GSM8K/llama.cpp) is
intentionally NOT ported; only the auditable-run pattern is reused.
"""
import hashlib
import json
import subprocess
import time
import traceback
from contextlib import contextmanager
from pathlib import Path


def sha256_file(path: Path, block: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def environment_freeze() -> dict:
    out = subprocess.run(['python', '-m', 'pip', 'freeze'], capture_output=True, text=True)
    return {'pip_freeze': out.stdout.strip().splitlines()}


@contextmanager
def audited_run(out_dir='results', extra=None):
    """Context manager that records an auditable run manifest.

    Usage:
        with audited_run('results', extra={'seeds': 100}) as manifest:
            ... do work ...
            manifest['status'] = 'succeeded'

    On exception the traceback is recorded and the exception re-raised.
    The manifest is always written, including data hashes of ./data files.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {'status': 'running', 'started_unix': time.time()}
    if extra:
        manifest.update(extra)
    try:
        yield manifest
        manifest.setdefault('status', 'succeeded')
    except Exception:
        manifest['status'] = 'failed'
        manifest['traceback'] = traceback.format_exc()
        raise
    finally:
        manifest['elapsed_seconds'] = time.time() - manifest['started_unix']
        data_dir = Path('data')
        if data_dir.is_dir():
            manifest['data_sha256'] = {p.name: sha256_file(p) for p in data_dir.glob('*') if p.is_file()}
        try:
            manifest['environment'] = environment_freeze()
        except Exception:
            pass
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
