"""Restore byte-identical legacy source paths from canonical tracked files."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    rows = json.loads((ROOT / 'tools/duplicate_layout.json').read_text())
    missing = []
    for row in rows:
        canonical, alias = (ROOT / row[key] for key in ('canonical', 'alias'))
        if canonical.is_symlink() or not canonical.is_file() or digest(canonical) != row['sha256']:
            raise ValueError(f'Canonical source changed: {canonical}')
        if alias.is_symlink() or (alias.exists() and (not alias.is_file() or digest(alias) != row['sha256'])):
            raise ValueError(f'Legacy source changed: {alias}')
        if not alias.exists():
            missing.append((canonical, alias))
    if args.apply:
        for canonical, alias in missing:
            alias.parent.mkdir(parents=True, exist_ok=True)
            with alias.open('xb') as output:
                output.write(canonical.read_bytes())
    print(f'{len(rows)} source aliases verified; {len(missing)} '+('restored' if args.apply else 'require restoration'))

if __name__ == '__main__':
    main()
