"""Check the public feature dictionary and retained evaluation configuration."""
import csv,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
c=json.loads((root/'configs/benchmark.json').read_text())
rows=list(csv.DictReader((root/'docs/FEATURE_DICTIONARY.csv').open()))
for view,n in [('current',445),('history',137)]:
 r=[x for x in rows if x['view']==view]
 assert len(r)==n and len({x['feature'] for x in r})==n
 assert [int(x['zero_based_index']) for x in r]==list(range(n))
assert (c['evaluation_start'],c['evaluation_end'],c['months'])==('2025-05','2026-05',13)
print('Feature dictionary and benchmark configuration PASS')
