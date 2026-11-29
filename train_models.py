"""Five-model temporal benchmark + optional independent churn task."""
from pathlib import Path
import json, warnings, argparse, time
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor,RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,roc_auc_score,accuracy_score
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fast',action='store_true',help='Quick prototype with capped training rows')
    p.add_argument('--tabpfn',action='store_true',help='Attempt real TabPFN regression (may download model weights)')
    p.add_argument('--wandb',action='store_true',help='Log actual experiments if W&B credentials configured')
    args=p.parse_args()
    src=ROOT/'data/processed/cardiq_training.csv.gz'
    if not src.exists():raise SystemExit('Run prepare_data.py with Kaggle CSVs first.')
    d=pd.read_csv(src,low_memory=False)
    d=d.dropna(subset=['target_next_month_spend','month'])
    d=d.sort_values('month')
    # Card IDs are identifiers, not features. Numeric-only feature selection prevents spurious joins.
    fixed=['spend','transactions','avg_ticket','spend_lag_1','spend_lag_2','spend_lag_3','tx_lag_1','tx_lag_2','tx_lag_3','spend_3m_avg','month_num']
    features=[f for f in fixed if f in d]+[c for c in d.columns if c.startswith('macro_') and pd.api.types.is_numeric_dtype(d[c]) and d[c].notna().mean()>.1]
    if not features:raise ValueError('No numeric features')
    # Last 20% of unique months reserved as never-tuned final test period.
    periods=np.sort(d.month.unique());n=len(periods)
    if n<10:raise ValueError('Need >=10 distinct months for temporal evaluation')
    cutoff1=periods[max(1,int(n*.65))-1];cutoff2=periods[max(2,int(n*.80))-1]
    train=d[d.month<=cutoff1]; val=d[(d.month>cutoff1)&(d.month<=cutoff2)];test=d[d.month>cutoff2]
    if min(len(train),len(val),len(test))<3:raise ValueError('Insufficient train/validation/test rows')
    if args.fast and len(train)>25000: train=train.sample(25000,random_state=42)
    Xtr=train[features];ytr=train.target_next_month_spend
    Xval=val[features];yval=val.target_next_month_spend
    Xt=test[features];yt=test.target_next_month_spend
    models={
        'Ridge Regression':Ridge(alpha=10),
        'Random Forest':RandomForestRegressor(n_estimators=100 if args.fast else 200,max_depth=14,n_jobs=-1,random_state=42),
        'Hist Gradient Boosting':HistGradientBoostingRegressor(max_iter=120 if args.fast else 250,max_leaf_nodes=25,random_state=42),
        'Deep MLP (3 hidden layers)':TransformedTargetRegressor(regressor=MLPRegressor(hidden_layer_sizes=(128,64,32),early_stopping=True,max_iter=150 if args.fast else 240,random_state=42),transformer=StandardScaler()),
    }
    # Replaces booster name with XGBoost if installed; still 4 standard + foundation = 5.
    try:
        from xgboost import XGBRegressor
        models['XGBoost']=XGBRegressor(n_estimators=120 if args.fast else 300,max_depth=5,learning_rate=.05,subsample=.85,colsample_bytree=.9,n_jobs=4,random_state=42)
    except ImportError:pass
    # train 4/5 ordinary and foundation. Hist gradient is a valuable sixth if XGBoost installed.
    (ROOT/'models').mkdir(exist_ok=True);(ROOT/'results').mkdir(exist_ok=True)
    outputs=[];fitted={}
    try:
        import wandb
        if not args.wandb:wandb=None
    except ImportError:wandb=None
    for name,model in models.items():
        t=time.time()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pipe=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler() if isinstance(model,(Ridge,MLPRegressor,TransformedTargetRegressor)) else 'passthrough'),('model',model)])
            pipe.fit(Xtr,ytr)
        predv=np.maximum(0,pipe.predict(Xval));pred=np.maximum(0,pipe.predict(Xt))
        entry={'model':name,'status':'evaluated','val_mae':mean_absolute_error(yval,predv),'test_mae':mean_absolute_error(yt,pred),'test_rmse':np.sqrt(mean_squared_error(yt,pred)),'test_r2':r2_score(yt,pred),'seconds':round(time.time()-t,1),'training_rows':len(train),'validation_rows':len(val),'test_rows':len(test)}
        outputs.append(entry);fitted[name]=pipe
        joblib.dump(pipe,ROOT/'models'/('model_'+str(len(fitted))+'.joblib'))
        if wandb:
            run=wandb.init(project='CardIQ-Final',name=name,reinit=True,config={'features':features,'fast':args.fast,'split':'chronological'})
            wandb.log({k:float(v) for k,v in entry.items() if isinstance(v,(float,np.floating))});run.finish()
        print(name,entry)
    if args.tabpfn:
        try:
            from tabpfn import TabPFNRegressor
            # Foundation model uses smaller data intentionally; cannot imply identical fit budgets.
            small=train.sample(n=min(1000,len(train)),random_state=42)
            imp=SimpleImputer(strategy='median')
            model=TabPFNRegressor(device='cpu')
            model.fit(imp.fit_transform(small[features]),small.target_next_month_spend)
            pv=np.maximum(0,model.predict(imp.transform(Xval)));pt=np.maximum(0,model.predict(imp.transform(Xt)))
            outputs.append({'model':'TabPFN Regressor','status':'evaluated','val_mae':mean_absolute_error(yval,pv),'test_mae':mean_absolute_error(yt,pt),'test_rmse':np.sqrt(mean_squared_error(yt,pt)),'test_r2':r2_score(yt,pt),'training_rows':len(small),'seconds':None})
            joblib.dump({'imputer':imp,'model':model},ROOT/'models'/'tabpfn.joblib')
        except Exception as exc:
            outputs.append({'model':'TabPFN Regressor','status':'NOT EVALUATED: '+str(exc)[:180]})
            print('TabPFN unavailable:',exc)
    else:
        outputs.append({'model':'TabPFN Regressor','status':'NOT EVALUATED: rerun with --tabpfn'})
    res=pd.DataFrame(outputs);res.to_csv(ROOT/'results/model_scores.csv',index=False)
    joblib.dump({'features':features,'train_end':str(cutoff1),'val_end':str(cutoff2),'test_end':str(periods[-1]),'model_names':list(fitted)},ROOT/'models'/'metadata.joblib')
    champion=min([v for v in outputs if v['status']=='evaluated'],key=lambda q:q['val_mae'])
    (ROOT/'results'/'model_summary.json').write_text(json.dumps({'selected_by_validation_mae':champion['model'],'selected_test_mae':float(champion['test_mae']),'features':features,'split':{'train_end':str(cutoff1),'val_end':str(cutoff2),'test_end':str(periods[-1])},'data_note':'Historical synthetic IBM cohort; time-aware heldout evaluation'},indent=2))
    print('Best by validation MAE:',champion['model'])
    # Second ML track: churn from distinct BankChurners population; classification, no fake joins.
    bc=ROOT/'data/processed/bankchurners_clean.csv'
    if bc.exists():
        b=pd.read_csv(bc)
        if 'attrition_flag' in b:
            target=b.attrition_flag.astype(str).str.lower().str.contains('attrited').astype(int)
            fs=[x for x in ['customer_age','months_on_book','total_relationship_count','months_inactive_12_mon','contacts_count_12_mon','credit_limit','total_revolving_bal','avg_open_to_buy','total_trans_amt','total_trans_ct','avg_utilization_ratio'] if x in b]
            if fs and target.nunique()==2:
                a,bx,c,cy=train_test_split(b[fs],target,test_size=.25,random_state=42,stratify=target)
                clf=Pipeline([('impute',SimpleImputer(strategy='median')),('model',RandomForestClassifier(n_estimators=150,min_samples_leaf=8,random_state=42,n_jobs=-1))]);clf.fit(a,c)
                pred=clf.predict_proba(bx)[:,1]
                pd.DataFrame([{'model':'Random Forest Churn (separate dataset)','roc_auc':roc_auc_score(cy,pred),'accuracy':accuracy_score(cy,pred>=.5),'n_test':len(cy)}]).to_csv(ROOT/'results/churn_scores.csv',index=False)
                joblib.dump({'pipeline':clf,'features':fs},ROOT/'models'/'churn.joblib')
                print('Churn classification saved')
if __name__=='__main__':main()
