"""Score newly generated predictions on the retained 13-month H1 window."""
import argparse,json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmark'))
from h1_tournament.metrics import score_model
from h1_tournament.constants import TEMPORAL,N_TRACTS

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--reference',type=Path,required=True)
 p.add_argument('--predictions',type=Path,required=True)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--kind',choices=['count','rank'],default='count')
 a=p.parse_args()
 r=pd.read_csv(a.reference,dtype={'zone_id':str}); q=pd.read_csv(a.predictions,dtype={'zone_id':str})
 keys=['graph_index','zone_id']; expected=list(TEMPORAL['validation'])
 if sorted(r.graph_index.unique())!=expected or not (r.groupby('graph_index').size()==N_TRACTS).all(): raise ValueError('Expected 13 months of 484 tracts')
 if r.zone_id.nunique()!=N_TRACTS or r.duplicated(keys).any(): raise ValueError('Invalid tract identities')
 for g,m in zip(expected,pd.period_range('2025-05','2026-05',freq='M').astype(str)):
  if set(r.loc[r.graph_index==g,'period_month'])!={m}: raise ValueError('Month identity mismatch')
 if set(map(tuple,r[keys].values))!=set(map(tuple,q[keys].values)): raise ValueError('Prediction keys must match reference exactly')
 import numpy as np
 if not np.isfinite(r.observed).all() or (r.observed<0).any(): raise ValueError('Invalid observed counts')
 result=score_model(r,q,a.kind)
 with a.output.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
if __name__=='__main__': main()
