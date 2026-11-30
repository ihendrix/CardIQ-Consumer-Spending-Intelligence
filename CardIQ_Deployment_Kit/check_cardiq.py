"""Read-only CardIQ release verification. Usage: python check_cardiq.py"""
from pathlib import Path
import json, sys
import pandas as pd

ROOT=Path(__file__).resolve().parent
checks=[]
def check(label, ok, reason=''):
    checks.append((label,bool(ok),reason))
    print(('PASS' if ok else 'MISSING'),label,reason)

check('App entrypoint', (ROOT/'app.py').exists())
check('Dependency specification', (ROOT/'requirements.txt').exists())
check('Processed forecast data', (ROOT/'data/processed/cardiq_training.csv.gz').exists())
check('Independent churn data', (ROOT/'data/processed/bankchurners_clean.csv').exists())
check('Model metadata', (ROOT/'models/metadata.joblib').exists())
path=ROOT/'results/model_scores.csv'
if path.exists():
    d=pd.read_csv(path)
    good=d[d.status.eq('evaluated')].copy()
    check('At least five evaluated regressors',len(good)>=5,f'{len(good)} evaluated')
    dnn=good.model.astype(str).str.contains('MLP|Neural|DNN',case=False,regex=True).any()
    check('Deep neural network evaluated',dnn)
    foundation=good.model.astype(str).str.contains('TabPFN',case=False).any()
    check('TabPFN foundation regressor evaluated',foundation,'do not count NOT EVALUATED rows')
    check('Metrics exist for all evaluated models',good[['val_mae','test_mae','test_rmse','test_r2']].notna().all().all())
    print('MODEL RESULTS')
    print(d[['model','status','test_mae','test_r2']].to_string(index=False))
else:
    check('Regression benchmark scores',False)
tuning=ROOT/'results/tuning_experiments.csv'
check('Eight tuning configurations',tuning.exists() and len(pd.read_csv(tuning))>=8)
check('SHAP explanations',(ROOT/'results/shap_importance.csv').exists())
check('Churn benchmark',(ROOT/'results/churn_scores.csv').exists())
wandb=ROOT/'results/wandb_project_url.txt'
check('W&B public project link',wandb.exists() and wandb.read_text().strip().startswith('https://wandb.ai/'), 'W&B run existence still requires browser verification')
print('\nSummary:',sum(x[1] for x in checks),'/',len(checks),'local checks passed.')
sys.exit(0 if all(x[1] for x in checks) else 1)
