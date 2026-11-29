"""Evaluation artifacts from held-out months; includes naive baseline, residuals, permutation/SHAP."""
from pathlib import Path
import pandas as pd,numpy as np,joblib,json
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.inspection import permutation_importance
ROOT=Path(__file__).resolve().parent
P=ROOT/'results';P.mkdir(exist_ok=True)
d=pd.read_csv(ROOT/'data/processed/cardiq_training.csv.gz')
meta=joblib.load(ROOT/'models/metadata.joblib')
months=np.sort(d.month.unique());v_end=meta['val_end'];test=d[d.month>v_end].copy()
feat=meta['features'];name=meta['model_names'].index('XGBoost')+1
pipe=joblib.load(ROOT/'models'/f'model_{name}.joblib')
rng=np.random.default_rng(42)
sample=test.sample(n=min(3000,len(test)),random_state=42)
y=sample.target_next_month_spend.to_numpy();p=np.maximum(0,pipe.predict(sample[feat]));naive=sample.spend.to_numpy()
rows=[{'model':'XGBoost','mae':mean_absolute_error(y,p),'rmse':np.sqrt(mean_squared_error(y,p)),'r2':r2_score(y,p),'evaluation_rows':len(sample)}, {'model':'Last month spend (naive)','mae':mean_absolute_error(y,naive),'rmse':np.sqrt(mean_squared_error(y,naive)),'r2':r2_score(y,naive),'evaluation_rows':len(sample)}]
pd.DataFrame(rows).to_csv(P/'naive_comparison_test_sample.csv',index=False)
res=sample[['month','spend','transactions','credit_limit','target_next_month_spend']].copy()
res['prediction']=p;res['error']=p-y;res['absolute_error']=np.abs(p-y)
res.to_csv(P/'heldout_predictions_sample.csv',index=False)
pi=permutation_importance(pipe,sample[feat],y,n_repeats=3,random_state=42,scoring='neg_mean_absolute_error',n_jobs=1)
pd.DataFrame({'feature':feat,'mae_increase_when_shuffled':pi.importances_mean,'std':pi.importances_std}).sort_values('mae_increase_when_shuffled',ascending=False).to_csv(P/'permutation_importance.csv',index=False)
try:
 import shap
 x=sample[feat].iloc[:150]
 ximp=pipe.named_steps['impute'].transform(x)
 exp=shap.TreeExplainer(pipe.named_steps['model'])
 vals=exp.shap_values(ximp)
 out=pd.DataFrame({'feature':feat,'mean_abs_shap':np.abs(vals).mean(axis=0)}).sort_values('mean_abs_shap',ascending=False)
 out.to_csv(P/'shap_importance.csv',index=False)
 print('SHAP computed',len(x))
except Exception as exc:
 (P/'shap_error.txt').write_text(repr(exc));print('SHAP failed',str(exc))
print(pd.DataFrame(rows).to_string(index=False));print('Permutation importance', (P/'permutation_importance.csv'))
