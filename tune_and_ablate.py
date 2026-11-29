"""Eight REAL tuning experiments on chronological validation data; optional W&B sync."""
from pathlib import Path
import argparse, time
import pandas as pd,numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
ROOT=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--wandb',action='store_true');p.add_argument('--fast',action='store_true');args=p.parse_args()
 d=pd.read_csv(ROOT/'data/processed/cardiq_training.csv.gz')
 ms=np.sort(d.month.unique());tr_end=ms[max(1,int(len(ms)*.65))-1];va_end=ms[max(2,int(len(ms)*.80))-1]
 tr=d[d.month<=tr_end];va=d[(d.month>tr_end)&(d.month<=va_end)]
 tr=tr.sample(min(20000,len(tr)),random_state=42)
 # Document the validation subsample for faster experimentation.
 va=va.sample(min(12000,len(va)),random_state=42)
 base=['spend','transactions','avg_ticket','spend_lag_1','spend_lag_2','spend_lag_3','tx_lag_1','tx_lag_2','tx_lag_3','spend_3m_avg','month_num','credit_limit']
 macro=[c for c in d if c.startswith('macro_') and d[c].notna().mean()>.65]
 try:
  import wandb
  if not args.wandb:wandb=None
 except ImportError:wandb=None
 rows=[]
 for feature_set,fs in [('behavior_only',base),('behavior_plus_macro',base+macro)]:
  for lr,leaf in [(.05,15),(.05,31),(.10,15),(.10,31)]:
   t=time.time()
   pipe=Pipeline([('impute',SimpleImputer(strategy='median')),('model',HistGradientBoostingRegressor(max_iter=130,learning_rate=lr,max_leaf_nodes=leaf,random_state=42))])
   pipe.fit(tr[fs],tr.target_next_month_spend)
   mae=mean_absolute_error(va.target_next_month_spend,np.maximum(0,pipe.predict(va[fs])))
   row={'feature_set':feature_set,'learning_rate':lr,'max_leaf_nodes':leaf,'n_estimators':130,'validation_mae':round(float(mae),3),'training_rows':len(tr),'validation_rows':len(va),'elapsed_seconds':round(time.time()-t,2),'validation_end':str(va_end)}
   rows.append(row);print(row,flush=True)
   if wandb:
    run=wandb.init(project='CardIQ-Final',name=f'HistGB-{feature_set}-{lr}-{leaf}',config=row,reinit=True)
    wandb.log({'validation_mae':mae});run.finish()
 out=ROOT/'results/tuning_experiments.csv'
 pd.DataFrame(rows).sort_values('validation_mae').to_csv(out,index=False)
 print('Saved',out)
if __name__=='__main__':main()
