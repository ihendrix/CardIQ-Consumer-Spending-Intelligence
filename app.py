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
st.title('Consumer Spending & Portfolio Intelligence')
st.caption('DATA SCIENCE FINAL • KAGGLE DATA (SYNTHETIC IBM TRANSACTIONS) • FINANCIAL SERVICES CASE STUDY')
DATA=ROOT/'data/processed/cardiq_training.csv.gz';MODEL=ROOT/'models/metadata.joblib';SCORES=ROOT/'results/model_scores.csv'
@st.cache_data(show_spinner=False)
def csv(path):return pd.read_csv(path,low_memory=False)
@st.cache_resource(show_spinner=False)
def load_model(idx):return joblib.load(ROOT/'models'/f'model_{idx}.joblib')
@st.cache_data(show_spinner=False)
def audit():
 p=ROOT/'data/processed/data_audit.json'
 return json.loads(p.read_text()) if p.exists() else {}
# The correlation view uses the same prepared card-month panel as the EDA.
# Keep identifiers, dates and the independent BankChurners dataset out of it.
def render_spending_correlations(panel, model_metadata):
 """Show observed spending-feature relationships without retraining any models."""
 target='target_next_month_spend'
 behavior=[
  'spend','spend_3m_avg','spend_lag_1','spend_lag_2','spend_lag_3',
  'transactions','tx_lag_1','tx_lag_2','tx_lag_3','avg_ticket','credit_limit'
 ]
 macro=[
  'macro_unemployment_rate','macro_cpi','macro_fed_funds',
  'macro_credit_delinquency','macro_consumer_credit','macro_personal_saving_rate'
 ]
 labels={
  target:'Next-month spend',
  'spend':'Current-month spend',
  'spend_3m_avg':'3-month avg spend',
  'spend_lag_1':'Spend, 1 mo. ago',
  'spend_lag_2':'Spend, 2 mo. ago',
  'spend_lag_3':'Spend, 3 mo. ago',
  'transactions':'Current transactions',
  'tx_lag_1':'Transactions, 1 mo. ago',
  'tx_lag_2':'Transactions, 2 mo. ago',
  'tx_lag_3':'Transactions, 3 mo. ago',
  'avg_ticket':'Avg transaction amount',
  'credit_limit':'Credit limit',
  'month_num':'Calendar month',
  'macro_unemployment_rate':'Unemployment (lagged)',
  'macro_cpi':'CPI (lagged)',
  'macro_fed_funds':'Fed funds (lagged)',
  'macro_credit_delinquency':'Credit delinquency (lagged)',
  'macro_consumer_credit':'Consumer credit (lagged)',
  'macro_personal_saving_rate':'Personal saving rate (lagged)'
 }
 st.subheader('Spending correlation matrix')
 st.markdown('How do spending history, transaction frequency, credit limits and economic conditions relate to **next-month purchases**? Each cell shows the strength and direction of the association between two variables.')
 if target not in panel:
  st.info('The next-month spending target is unavailable in this data file.')
  return
 # Explicit allowlist prevents numeric IDs and arbitrary encoded categories
 # from entering the correlation matrix.
 allowed=behavior+macro+['month_num']
 all_features=list(model_metadata.get('features',allowed)) if model_metadata else allowed
 groups={
  'Spending & transaction behavior':behavior,
  'Lagged economic indicators':macro,
  'All forecasting predictors':[c for c in all_features if c in allowed]
 }
 left,right=st.columns([2,1])
 with left:
  group=st.selectbox('Variables',list(groups),key='corr_variables')
 with right:
  method=st.selectbox('Correlation method',['Pearson','Spearman'],key='corr_method',
   help='Pearson measures linear association; Spearman measures monotonic association using ranks.')
 selected=[target]+[c for c in dict.fromkeys(groups[group]) if c in panel and c!=target]
 if len(selected)<2:
  st.info('Not enough relevant variables are available to compute this matrix.')
  return
 values=panel[selected].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
 correlation=values.corr(method=method.lower(),min_periods=3)
 names=[labels.get(c,c.replace('_',' ').title()) for c in correlation.columns]
 n=len(names)
 fig,ax=plt.subplots(figsize=(max(8.5,2.4+n*.66),max(5.8,1.8+n*.56)))
 cmap=plt.get_cmap('RdBu').copy()
 cmap.set_bad('#d1d5db')
 image=ax.imshow(np.ma.masked_invalid(correlation.to_numpy()),vmin=-1,vmax=1,cmap=cmap,aspect='equal')
 ax.set_xticks(np.arange(n),labels=names,rotation=47,ha='right',rotation_mode='anchor')
 ax.set_yticks(np.arange(n),labels=names)
 ax.tick_params(axis='both',which='major',labelsize=9,length=0)
 ax.set_xticks(np.arange(-.5,n,1),minor=True)
 ax.set_yticks(np.arange(-.5,n,1),minor=True)
 ax.grid(which='minor',color='white',linewidth=.65)
 ax.tick_params(which='minor',bottom=False,left=False)
 for spine in ax.spines.values():spine.set_visible(False)
 for i in range(n):
  for j in range(n):
   value=correlation.iat[i,j]
   ax.text(j,i,f'{value:.2f}' if np.isfinite(value) else 'N/A',
    ha='center',va='center',fontsize=8 if n>14 else 9,
    color='white' if np.isfinite(value) and abs(value)>=.65 else '#111827',
    fontweight='semibold' if i==0 or j==0 else 'normal')
 bar=fig.colorbar(image,ax=ax,fraction=.036,pad=.035,ticks=[-1,-.5,0,.5,1])
 bar.set_label(f'{method} correlation')
 ax.set_title(f'{method} correlation • card-month observations',loc='left',pad=18,fontweight='bold')
 fig.tight_layout()
 st.pyplot(fig,use_container_width=True)
 plt.close(fig)
 st.caption(f'Descriptive analysis of {len(values):,} prepared card-months. Blue = positive association; red = negative association; near-white = weak association; gray = undefined. Each coefficient uses paired, nonmissing observations. The full panel is shown for EDA only, not for model selection.')
 if group!='Spending & transaction behavior':
  st.caption('Lagged macroeconomic values repeat across cards within a month. These are pooled card-month associations, not independent economic observations or causal estimates.')
 ranks=correlation[target].drop(labels=[target]).dropna()
 if not ranks.empty:
  ranked=ranks.reindex(ranks.abs().sort_values(ascending=False).index)
  strongest=ranked.index[0]
  st.markdown(f'**Strongest association with next-month spending in this view:** {labels.get(strongest,strongest)} ({ranked.iloc[0]:+.3f}).')
  with st.expander('View all correlations with next-month spending'):
   ranking=pd.DataFrame({
    'Feature':[labels.get(c,c) for c in ranked.index],
    f'{method} correlation':ranked.to_numpy(),
    'Paired observations':[int((values[target].notna() & values[c].notna()).sum()) for c in ranked.index]
   })
   st.dataframe(ranking.round({f'{method} correlation':3}),hide_index=True,use_container_width=True)
   st.download_button('Download correlation matrix (CSV)',
    data=correlation.rename(index=labels,columns=labels).to_csv().encode('utf-8'),
    file_name='cardiq_'+method.lower()+'_correlation_matrix.csv',mime='text/csv',key='corr_download')
 st.info('Correlation is not causation or model importance. Spending history and its lagged averages can be strongly correlated with each other. These are synthetic historical IBM data, not evidence about real bank customers.')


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
 with st.expander('Why this problem matters',expanded=True):
  st.markdown('''Card issuers earn much of their revenue from purchase volume (interchange fees on every swipe) and from balances that customers carry from month to month. A sustained drop in spending can be an early sign that a customer is cutting back, moving spending to a competitor, or facing financial strain. Spotting that shift a month early gives risk and product teams time to review credit limits or adjust outreach, before losses or attrition appear in quarterly results.''')
  st.markdown('''The model answers one narrow question: given a card's recent history and the economic backdrop, what will it spend next month? To avoid using information from the future, the model is trained on the earliest years, tuned on a middle period, and scored on the latest months it has never seen. Mean absolute error (MAE) is the average dollar miss per card-month. An MAE of $547 means a typical forecast lands about $547 away from what the card actually spent.''')
 with st.expander('About the dataset',expanded=True):
  st.markdown(f'''**Source:** IBM synthetic credit-card transactions from Kaggle, aggregated into card-months. Two other sources are used: US macroeconomic indicators (as lagged predictors) and the BankChurners customer dataset (used only for the separate churn analysis).
**Time span:** {monthly.month.min()} to {monthly.month.max()}, monthly.
**Unit of analysis:** one credit card in one month. Each row holds that card's total purchases, its transaction count, its credit limit, and lagged spend and transaction counts from the previous one to three months.
**Target:** purchases during the next month. Refunds are excluded, and zero-purchase months between a card's first and last activity are filled so each timeline is continuous.
**Limits:** the IBM data are simulated, so the patterns reflect how the generator was designed, not how real consumers behave.''')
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
  st.caption('Average spending per card falls by roughly three-quarters from its early-1990s peak. Part of that drop can come from the panel itself: new cards joining with lower spending pull the average down even when existing cards do not change their habits. Read the trend as a population story, not a customer-by-customer one.')
 with b:
  fig,ax=plt.subplots(figsize=(6,3));v=df.spend.clip(upper=df.spend.quantile(.99));ax.hist(v,bins=32,color='#2563eb',alpha=.8);ax.set(xlabel='Monthly purchases (USD), capped at 99th percentile',ylabel='Observations');st.pyplot(fig);plt.close(fig)
  st.caption('Most card-months are small: the bulk falls under about $2,000, with a long tail of large months. Spending is right-skewed, so a few big months pull averages up, which is one reason to judge forecasts by MAE and not by average spend alone. The tall bar at the right edge holds every value above the 99th percentile, so it reflects capping, not a spending spike.')
 st.subheader('Monthly seasonality: February dips, December does not spike')
 season=df.groupby('month_num')['spend'].mean().reindex(range(1,13));st.bar_chart(season)
 st.caption('February runs roughly 7% below a typical month, and the other months sit within a few percent of each other. Real card spending usually climbs in November and December with holiday purchases. This synthetic series shows almost none of that lift, so do not use it to estimate holiday effects.')
 render_spending_correlations(df,metadata)
 a= audit()
 if a:
  with st.expander('Provenance, missingness and preprocessing audit',expanded=False):
   st.json(a)
   st.dataframe(pd.DataFrame({'feature':df.columns,'missing_rate':df.isna().mean().values}).sort_values('missing_rate',ascending=False),hide_index=True)
 st.subheader('Processed records (synthetic IBM transactions)');st.dataframe(df.head(35),use_container_width=True,hide_index=True)
 st.download_button('Download IBM forecasting CSV (pre-processed)',data=DATA.read_bytes(),file_name='cardiq_training.csv.gz',mime='application/gzip')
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
 with st.expander('How to read these metrics'):
  st.markdown('''**MAE** (mean absolute error) is the average dollar miss per card-month; lower is better. **RMSE** penalizes large misses more heavily, so an RMSE well above the MAE means a few big errors dominate. **R²** is the share of the variation in next-month spending that the model explains: an R² of 0.83 means about 83% of the spread is captured, and 0 means no better than predicting the average. The test months come after the validation months, so the holdout result shows how the model handles months it never trained on.''')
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
 st.markdown('''**Background:** SHAP borrows an idea from cooperative game theory. Think of a card's prediction as a payout shared among a team of inputs. SHAP estimates each input's share by averaging its contribution over every order in which the inputs could be added. The bars show the average size of each feature's contribution across 150 sampled cards, ignoring direction. Permutation importance is simpler: shuffle one column and see how much the error rises.''')
 st.markdown('''**What it suggests:** the three-month average of spending dominates, far ahead of the single-month figure. In plain terms, the model mostly predicts that a card keeps its recent habit. That is useful, but it means the model adds the most value when behavior is steady. Spend, its three-month average and its lags carry overlapping information, so credit gets split among them, and a feature that duplicates another can look unimportant when shuffled. Read the ranking as "what the model leans on," not "what causes spending." Macro indicators contribute little on their own. The test period ends in January 2020, just before the pandemic, so these results say little about how the model would handle a sudden shock.''')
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
  st.caption('The learning rate sets how strongly each new tree corrects the ones before it, and max leaf nodes sets how detailed each tree can be. The best and worst runs differ by only about $5 of validation MAE, which may well be noise on this sample, so tuning changed little here. Every run uses 130 trees.')
  st.subheader('Validation MAE across feature sets');st.bar_chart(runs.groupby('feature_set').validation_mae.min())
  if len(runs.feature_set.unique())>1:
   delta=runs.groupby('feature_set').validation_mae.min()
   st.caption(f'Best validation MAE (behavior-only): ${delta["behavior_only"]:,.2f}; (behavior + macro): ${delta["behavior_plus_macro"]:,.2f}. These are separate tuning runs on a shared validation sample, not causal evidence.')
 st.markdown('**Weights & Biases integration** is implemented as an optional CLI flag (`--wandb`), but these local files are not proof that runs were uploaded to a W&B account.')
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
  st.caption('Background: attrition means a customer closes the account or stops using the card. Churners are the minority in this dataset, so accuracy can look high even for a weak model. Always predicting "stays" already scores roughly 84%. ROC AUC, which measures how well the model ranks likely churners above everyone else, is the more informative number here.')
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
  st.caption('Economic indicators usually move slowly and with a lag. If you select the unemployment rate, look at the peak near 10% around 2009 and 2010, which matches the recession after the 2008 financial crisis. Two series moving together shows correlation only. A lagged indicator does not prove that the economy caused a spending change.')
 st.info('Economic features are lagged two months as a conservative data-availability heuristic. This does not substitute for checking each indicator’s historical publication date.')
elif page.startswith('08'):
 st.header('Consultant-style executive recommendations')
 st.markdown('''**1. Build a monitoring workflow.** Track unexpected spending changes by card cohorts, and compare alerts against transparent historical baselines.\n\n**2. Prefer evidence-based model selection.** Select models by chronological validation performance, report an untouched future holdout, and benchmark against last month’s spending.\n\n**3. Interpret, do not overclaim.** Use SHAP to explain a forecast and identify follow-up questions; do not infer that changing a correlated factor will cause a spending increase.\n\n**4. Investigate retention separately.** The BankChurners sample offers a distinct case study. No cross-dataset individual matching or real-world churn reduction has been demonstrated.\n\n**5. Production roadmap.** Add rolling-origin backtests, drift monitoring, calibrated forecast intervals, economic release calendars, protected-class fairness analysis, and independent validation on real bank data.''')
 if summary:st.success(f'Empirical result: {summary["selected_by_validation_mae"]} was selected on validation MAE; its future-month test MAE is ${summary["selected_test_mae"]:,.2f}.')
 st.warning('Open rubric gap: TabPFN foundation-model evaluation and authenticated W&B project history require package download / account access. Do not claim those are complete.')
 st.markdown('**Interview talking point:** "I built a credit-card portfolio forecasting system from transaction-level synthetic data, engineered time-aware card-month features, benchmarked five regression models, explained the best model with SHAP, and added independently evaluated churn and macroeconomic analyses."')
 st.subheader('Conclusion')
 st.markdown('''**Answer to the business question.** A card-level forecast built from recent spending and lagged economic indicators predicts next-month spending better than repeating last month's figure. On the common test sample, its average error is about $546, against about $676 for the naive baseline.
**What it cannot tell us.** The data are synthetic, so the results describe the generator, not real customers. The test period ends in January 2020, before any shock like the pandemic. The model has not been run on live accounts, and its results show association, not cause.
**Next steps.** Add a three-month-average baseline, rolling backtests, and calibrated forecast intervals. Add drift monitoring, then validate on a real bank's data before any operational use.''')

