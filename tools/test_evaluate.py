import tempfile, subprocess,sys,json
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory() as d:
 d=Path(d); r=pd.DataFrame([(g,str(m),str(z),z%17) for g,m in zip(range(40,53),pd.period_range('2025-05','2026-05',freq='M')) for z in range(484)],columns=['graph_index','period_month','zone_id','observed']); q=r[['graph_index','zone_id','observed']].rename(columns={'observed':'prediction'}); r.to_csv(d/'r.csv',index=False); q.to_csv(d/'q.csv',index=False)
 cmd=[sys.executable,str(root/'tools/evaluate_h1.py'),'--reference',str(d/'r.csv'),'--predictions',str(d/'q.csv'),'--output',str(d/'out.json')]; subprocess.run(cmd,check=True); x=json.loads((d/'out.json').read_text()); assert x['mae']==0 and abs(x['spearman']-1)<1e-10 and abs(x['ndcg_at_100']-1)<1e-10
 q.iloc[:-1].to_csv(d/'q.csv',index=False); cmd[-1]=str(d/'bad.json'); assert subprocess.run(cmd,capture_output=True).returncode!=0 and not (d/'bad.json').exists()
print('Synthetic 13-month evaluation and missing-row rejection PASS')
