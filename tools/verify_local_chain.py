"""Check the byte integrity and parent linkage of locally generated weights."""
import argparse
import hashlib
import json
from pathlib import Path

STAGES = ('CE', 'FCAP', 'GRU', 'R_ATTN', 'DeepSets')

def verify(manifest):
    manifest = Path(manifest).resolve()
    entries = json.loads(manifest.read_text())['stages']
    if tuple(e['stage'] for e in entries) != STAGES:
        raise ValueError('Unexpected stage order')
    parent = None
    seen = set()
    for entry in entries:
        path = (manifest.parent / entry['path']).resolve()
        if not path.is_relative_to(manifest.parent) or path in seen:
            raise ValueError('Invalid checkpoint path')
        seen.add(path)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        actual = digest.hexdigest()
        if actual != entry['sha256'] or entry['parent_sha256'] != parent:
            raise ValueError(f'Checkpoint integrity or parent mismatch: {entry["stage"]}')
        parent = actual
    return True

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    verify(parser.parse_args().manifest)
    print('Local checkpoint chain verified')
