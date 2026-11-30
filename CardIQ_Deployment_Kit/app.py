"""CardIQ — financial analytics final. Run: streamlit run app.py"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='CardIQ | Portfolio Intelligence',page_icon='💳',layout='wide')
st.markdown('''<style>.block-container{padding-top:1.6rem;max-width:1320px}h1,h2{letter-spacing:-.03em}.stApp{background-color:var(--background-color)}</style>''',unsafe_allow_html=True)
st.title('CardIQ | Consumer Spending & Portfolio Intelligence')
st.caption('DATA SCIENCE FINAL • REAL KAGGLE DATA • FINANCIAL SERVICES CASE STUDY')
DATA=ROOT/'data/processed/cardiq_training.csv.gz';MODEL=ROOT/'models/metadata.joblib';SCORES=ROOT/'results/model_scores.csv'
@st.cache_data(show_spinner=False)
def csv(path):return pd.read_csv(path,low_memory=False)
@st.cache_resource(show_spinner=False)
def load_model(idx):return joblib.load(ROOT/'models'/f'model_{idx}.joblib')
@st.cache_data(show_spinner=False)
def audit():
 p=ROOT/'data/processed/data_audit.json'
 return json.loads(p.read_text()) if p.exists() else {}
NAV=['01 • Executive overview','02 • Dataset & EDA','03 • Spending prediction','04 • Model evaluation','05 • Explainable AI','06 • Experiment tracking','07 • Churn & economics','08 • Conclusions']
page=st.sidebar.radio('NAVIGATION',NAV)
st.sidebar.divider()
st.sidebar.caption('Three-source architecture')
st.sidebar.markdown("""**IBM credit transactions**  
Forecast next-month spending.  
**US economic indicators**  
Two-month lagged predictors.  
**BankChurners**  
Independent retention model.""")
st.sidebar.warning('BankChurners customers are NOT mapped to IBM customers. IBM data are synthetic and historical.')
if not DATA.exists():
 st.error('Processed real data not found. Run `python prepare_data.py` using the three Kaggle ZIPs.');st.stop()
df=csv(str(DATA));df.month=df.month.astype(str)
monthly=df.groupby('month',as_index=False).agg(
 total_spend=('spend','sum'),
 panel_cards=('spend','size'),
 spending_cards=('spend',lambda x: int((x > 0).sum())),
 mean_spend=('spend','mean')
)
monthly['avg_per_spending_card']=monthly['total_spend']/monthly['spending_cards'].replace(0,np.nan)
monthly['month_date']=pd.to_datetime(monthly['month']+'-01')
score=csv(str(SCORES)) if SCORES.exists() else pd.DataFrame()
evaluated=score[score.status.eq('evaluated')].copy() if len(score) else pd.DataFrame()
metadata=joblib.load(MODEL) if MODEL.exists() else None
summary_path=ROOT/'results/model_summary.json'
summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}

if page.startswith('01'):
 st.header('Executive briefing: the business decision')
 st.markdown('**Case:** A credit-card issuer wants early signals of changes in spending behavior. CardIQ forecasts each card’s next-month purchases, identifies influential predictors, and compares portfolio behavior across historical economic conditions.')
 # Two rows of KPIs keep labels readable on laptop and projector screens.
 a,b=st.columns(2)
 a.metric('Prepared card-month observations',f'{len(df):,}',help='All records in the prepared panel; not the number of records used for fitting each model.')
 b.metric('Unique IBM customers',f'{df.customer_id.nunique():,}')
 c,d=st.columns(2)
 c.metric('Credit cards',f"{df[['customer_id','card_id']].drop_duplicates().shape[0]:,}")
 d.metric('Best holdout MAE',f'${summary["selected_test_mae"]:,.0f}' if summary else 'Not evaluated',help='Mean absolute error on held-out future months; lower is better.')
 st.subheader('Portfolio spending and cohort size')
 st.caption('These are historical SYNTHETIC IBM transactions. Total spending rises when more cards enter the dataset; the total is not an organic-growth or revenue estimate.')
 view=st.radio('Spending perspective',[
  'Average spending per card in the panel',
  'Average spending per card with purchases',
  'Total observed card spending'
 ],horizontal=False,key='portfolio_view')
 view_columns={
  'Average spending per card in the panel':('mean_spend','USD per panel card-month'),
  'Average spending per card with purchases':('avg_per_spending_card','USD per purchasing card'),
  'Total observed card spending':('total_spend','Total USD')
 }
 series,ylabel=view_columns[view]
 fig,ax=plt.subplots(figsize=(11,3.8))
 ax.plot(monthly.month_date,monthly[series],color='#2563eb',linewidth=2)
 ax.set(ylabel=ylabel,xlabel='Historical month')
 ax.grid(axis='y',alpha=.2)
 fig.tight_layout();st.pyplot(fig,use_container_width=True);plt.close(fig)
 st.subheader('How the observed card population changes')
 counts=monthly.set_index('month_date')[['panel_cards','spending_cards']].rename(columns={
  'panel_cards':'Cards in prepared panel',
  'spending_cards':'Cards with purchases'
 })
 st.line_chart(counts,x_label='Historical month',y_label='Number of cards')
 st.caption('The panel includes filled zero-purchase months between observed activity for a card. “Cards with purchases” counts positive-spending months only. Neither count represents all eligible cards in a bank portfolio.')
 with st.expander('How to interpret this chart in an interview'):
  st.markdown('''Total spending equals the sum of purchases for all observed card-months. If the number of cards changes, the total changes even when spending behavior per card remains stable. Comparing spending per panel card-month and per purchasing card reveals that composition effect. Neither series establishes causal consumer spending growth, because entry, exit, cohort selection and synthetic generation influence the observed population.''')
 left,right=st.columns(2)
 with left:
  st.markdown('**Who uses this?** Portfolio analysts, risk teams, card-product managers, and consulting teams.')
  st.markdown('**Decision workflow:** Forecast → interpret → segment → validate → pilot; no automated customer actions.')
 with right:
  st.markdown('**Three analytical pillars**')
  st.markdown("""1. Card-level spending regression (five measured models).  
2. Separate attrition classification (BankChurners).  
3. Economic-driver ablation / stress scenarios.""")
 st.info('IBM is a simulated historical population, not a live TransUnion or bank portfolio. The app demonstrates methodology rather than production claims.')
elif page.startswith('02'):
 st.header('Data audit & exploratory data analysis')
 st.markdown('**Unit of analysis:** one credit-card × feature month. **Target:** purchases during the next month. Refunds are excluded, and zero-purchase months between a card’s first and last observed activities are filled.')
 a,b=st.columns([1,1])
 with a:
  st.subheader('Historical average spending')
  st.line_chart(monthly.set_index('month')['mean_spend'])
 with b:
  fig,ax=plt.subplots(figsize=(6,3));v=df.spend.clip(upper=df.spend.quantile(.99));ax.hist(v,bins=32,color='#2563eb',alpha=.8);ax.set(xlabel='Monthly purchases (USD), capped at 99th percentile',ylabel='Observations');st.pyplot(fig);plt.close(fig)
 st.subheader('Monthly seasonality')
 season=df.groupby('month_num')['spend'].mean().reindex(range(1,13));st.bar_chart(season)
 a= audit()
 if a:
  with st.expander('Provenance, missingness and preprocessing audit',expanded=False):
   st.json(a)
   st.dataframe(pd.DataFrame({'feature':df.columns,'missing_rate':df.isna().mean().values}).sort_values('missing_rate',ascending=False),hide_index=True)
 st.subheader('Real processed records');st.dataframe(df.head(35),use_container_width=True,hide_index=True)
 st.download_button('Download IBM forecasting CSV (processed)',data=DATA.read_bytes(),file_name='cardiq_training.csv.gz',mime='application/gzip')
elif page.startswith('03'):
 st.header('Interactive model-driven spending forecast')
 if not metadata:st.warning('Run model training to enable predictions.');st.stop()
 names=metadata['model_names'];n=st.selectbox('Prediction model',names,index=names.index('XGBoost') if 'XGBoost' in names else 0)
 st.caption('All available models below have been fit on historical training months only. Toggle to compare model outputs on the same inputs.')
 features=metadata['features'];defaults=df[features].median(numeric_only=True)
 columns=st.columns(3);user={}
 for i,f in enumerate(features):
  v=float(defaults[f]) if pd.notna(defaults[f]) else 0.0
  user[f]=columns[i%3].number_input(f.replace('_',' ').title(),value=round(v,2),format='%.2f',key='pred_'+f)
 if st.button('Generate next-month forecast',type='primary'):
  x=pd.DataFrame([user])[features]
  results=[]
  for i,name in enumerate(names,1):
   pred=float(np.maximum(0,load_model(i).predict(x))[0]);results.append({'Model':name,'Predicted spending (USD)':round(pred,2)})
  st.dataframe(pd.DataFrame(results).set_index('Model'),use_container_width=True)
  chosen=results[names.index(n)]['Predicted spending (USD)']
  st.metric('Selected next-month spending forecast',f'${chosen:,.2f}')
  st.warning('Scenario changes show learned correlations, not causal estimates. Forecasts are not personalized credit or eligibility decisions.')
elif page.startswith('04'):
 st.header('Five-model regression benchmark')
 if evaluated.empty:st.error('No real test results found.');st.stop()
 cols=st.columns(3)
 best=evaluated.sort_values('val_mae').iloc[0]
 cols[0].metric('Best by validation MAE',str(best['model']))
 cols[1].metric('Champion test MAE',f'${best.test_mae:,.2f}')
 cols[2].metric('Champion test R²',f'{best.test_r2:.3f}')
 display=evaluated[['model','training_rows','validation_rows','test_rows','val_mae','test_mae','test_rmse','test_r2']].sort_values('val_mae')
 st.dataframe(display.style.format({'val_mae':'${:,.2f}','test_mae':'${:,.2f}','test_rmse':'${:,.2f}','test_r2':'{:.3f}'}),use_container_width=True,hide_index=True)
 st.subheader('Untouched holdout MAE; lower is better');st.bar_chart(evaluated.set_index('model')['test_mae'])
 st.caption(f'Temporal split: train through {metadata["train_end"]}; validation through {metadata["val_end"]}; later months are held-out test through {metadata["test_end"]}. Standard models fit a seeded 25,000-row historical training subsample. Champion chosen using validation MAE.')
 ex=ROOT/'results/heldout_predictions_sample.csv'
 if ex.exists():
  r=csv(str(ex));a,b=st.columns(2)
  with a:
   st.subheader('Prediction vs observed')
   fig,ax=plt.subplots(figsize=(5,4));ax.scatter(r.target_next_month_spend,r.prediction,alpha=.16,s=8);mx=max(r.target_next_month_spend.max(),r.prediction.max());ax.plot([0,mx],[0,mx],linestyle='--',color='gray');ax.set(xlabel='Observed next-month spend ($)',ylabel='Predicted spend ($)');st.pyplot(fig);plt.close(fig)
  with b:
   st.subheader('Residual distribution')
   fig,ax=plt.subplots(figsize=(5,4));ax.hist(r.error.clip(lower=r.error.quantile(.01),upper=r.error.quantile(.99)),bins=40);ax.set(xlabel='Predicted minus observed ($)',ylabel='Card-month observations');st.pyplot(fig);plt.close(fig)
  baseline=ROOT/'results/naive_comparison_test_sample.csv'
  if baseline.exists():st.subheader('Naive spending baseline vs ML (common 3,000-row test sample)');st.dataframe(csv(str(baseline)),hide_index=True)
 notdone=score[~score.status.eq('evaluated')] if len(score) else pd.DataFrame()
 if len(notdone):st.warning('Foundation model: '+str(notdone.iloc[0]['status'])+'. TabPFN is a rubric requirement; run the optional pathway in an internet-enabled environment.')
elif page.startswith('05'):
 st.header('Explainable AI: what drives predictions?')
 st.markdown('**SHAP** attributes the model prediction among input features. **Permutation importance** measures how much held-out MAE rises when each feature is shuffled. Neither establishes a causal effect.')
 path=ROOT/'results/shap_importance.csv'
 if path.exists():
  imp=csv(str(path)).head(13)
  st.subheader('XGBoost SHAP: mean absolute contribution (150 sampled test card-months)')
  st.bar_chart(imp.set_index('feature')['mean_abs_shap'])
 else:st.info('Generate SHAP from `python evaluate_diagnostics.py`.')
 pi=ROOT/'results/permutation_importance.csv'
 if pi.exists():
  imp=csv(str(pi)).head(12);st.subheader('Held-out permutation importance');st.bar_chart(imp.set_index('feature')['mae_increase_when_shuffled'])
 st.caption('Be cautious interpreting correlated lag features: SHAP and permutation rankings can change with model specification and sample selection.')
elif page.startswith('06'):
 st.header('Hyperparameter tuning & experiment tracking')
 tp=ROOT/'results/tuning_experiments.csv'
 if tp.exists():
  runs=csv(str(tp));st.metric('Actual tuning configurations evaluated',len(runs));st.dataframe(runs,hide_index=True,use_container_width=True)
  st.subheader('Validation MAE across feature sets');st.bar_chart(runs.groupby('feature_set').validation_mae.min())
  if len(runs.feature_set.unique())>1:
   delta=runs.groupby('feature_set').validation_mae.min()
   st.caption(f'Best validation MAE (behavior-only): ${delta["behavior_only"]:,.2f}; (behavior + macro): ${delta["behavior_plus_macro"]:,.2f}. These are separate tuning runs on a shared validation sample, not causal evidence.')
 st.markdown('**Eight local tuning configurations** were evaluated. An authenticated W&B project link is displayed below when supplied; compare its run metrics with this table.')
 wandb_link=ROOT/'results/wandb_project_url.txt'
 if wandb_link.exists():
  project_url=wandb_link.read_text().strip()
  if project_url.startswith('https://wandb.ai/'):
   st.link_button('View CardIQ W&B experiment runs',project_url)
 else:
  st.info('After logging actual runs, add `results/wandb_project_url.txt` with your public W&B project URL so reviewers can open the experiment dashboard. Do not put an API key in this file or GitHub.')
 st.markdown('[Weights & Biases home](https://wandb.ai/)')
 st.code('python train_models.py --fast --wandb\npython tune_and_ablate.py --fast --wandb',language='bash')
elif page.startswith('07'):
 st.header('Threefold intelligence: spending + churn + economic conditions')
 st.subheader('Pillar 2 — Independent customer-retention classification')
 cp=ROOT/'results/churn_scores.csv'
 if cp.exists():
  st.dataframe(csv(str(cp)),hide_index=True)
  st.caption('Separate BankChurners population and random stratified classification holdout. This metric is NOT a spending forecast, nor a prospective churn intervention result.')
  churn_path=ROOT/'models/churn.joblib'
  if churn_path.exists():
   ch=joblib.load(churn_path);bc=csv(str(ROOT/'data/processed/bankchurners_clean.csv'))
   with st.expander('Try the independent attrition-risk model'):
    cols=st.columns(3);inputs={}
    for i,f in enumerate(ch['features']):
     inputs[f]=cols[i%3].number_input(f.replace('_',' ').title(),value=float(bc[f].median()),key='ch_'+f)
    if st.button('Predict attrition probability'):
     prob=float(ch['pipeline'].predict_proba(pd.DataFrame([inputs])[ch['features']])[:,1][0]);st.metric('Estimated attrition probability',f'{prob:.1%}')
     st.warning('Educational risk score from an independent historical dataset; do not make real credit decisions with it.')
 st.subheader('Pillar 3 — Macroeconomic context and ablation')
 macro=[c for c in df.columns if c.startswith('macro_')]
 if macro:
  field=st.selectbox('Economic indicator (two-month lag)',macro)
  tmp=df.groupby('month')[field].mean().dropna();st.line_chart(tmp)
 st.info('Economic features are lagged two months as a conservative data-availability heuristic. This does not substitute for checking each indicator’s historical publication date.')
elif page.startswith('08'):
 st.header('Consultant-style executive recommendations')
 st.markdown('''**1. Build a monitoring workflow.** Track unexpected spending changes by card cohorts, and compare alerts against transparent historical baselines.\n\n**2. Prefer evidence-based model selection.** Select models by chronological validation performance, report an untouched future holdout, and benchmark against last month’s spending.\n\n**3. Interpret, do not overclaim.** Use SHAP to explain a forecast and identify follow-up questions; do not infer that changing a correlated factor will cause a spending increase.\n\n**4. Investigate retention separately.** The BankChurners sample offers a distinct case study. No cross-dataset individual matching or real-world churn reduction has been demonstrated.\n\n**5. Production roadmap.** Add rolling-origin backtests, drift monitoring, calibrated forecast intervals, economic release calendars, protected-class fairness analysis, and independent validation on real bank data.''')
 if summary:st.success(f'Empirical result: {summary["selected_by_validation_mae"]} was selected on validation MAE; its future-month test MAE is ${summary["selected_test_mae"]:,.2f}.')
 foundation_rows=score[score['model'].astype(str).str.contains('TabPFN',case=False,na=False)] if len(score) else pd.DataFrame()
 if not foundation_rows.empty and (foundation_rows['status']=='evaluated').any():
  st.success('TabPFN foundation-model benchmark recorded in results/model_scores.csv. Check the different training sample size before comparing results.')
 else:
  st.warning('Remaining rubric check: TabPFN must have a successful evaluated row in results/model_scores.csv; do not claim this is complete until verified.')
 wandb_link=ROOT/'results/wandb_project_url.txt'
 if wandb_link.exists() and wandb_link.read_text().strip().startswith('https://wandb.ai/'):
  st.markdown('**Weights & Biases:** [View authenticated experiment history]('+wandb_link.read_text().strip()+')')
 else:
  st.info('Add the public W&B project URL in results/wandb_project_url.txt to link your completed runs.')
 st.markdown('**Interview talking point:** "I built a credit-card portfolio forecasting system from transaction-level synthetic data, engineered time-aware card-month features, benchmarked five regression models, explained the best model with SHAP, and added independently evaluated churn and macroeconomic analyses."')
