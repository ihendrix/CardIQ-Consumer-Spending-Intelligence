"""CardIQ: build audit-friendly card-month forecasting data from supplied Kaggle ZIPs.
Use transactions -> monthly card panels; macro values lagged two months for publication safety.
BankChurners is NOT customer-merged, because its customers are unrelated.
"""
from pathlib import Path
import zipfile, re, json, time
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'/'processed'
ZIP_IBM=ROOT.parent/'archive (2).zip'
ZIP_BC=ROOT.parent/'archive (1).zip'
ZIP_MACRO=ROOT.parent/'archive.zip'
MACRO_FILES={
 'unemployment_rate':'Unemployment Rate.csv',
 'cpi':'Consumer Price Index for All Urban Consumers All Items in U.S. City Average.csv',
 'fed_funds':'Federal Funds Effective Rate.csv',
 'credit_delinquency':'Delinquency Rate on Credit Card Loans All Commercial Banks.csv',
 'consumer_credit':'Consumer Loans Credit Cards and Other Revolving Plans All Commercial Banks.csv',
 'personal_saving_rate':'Personal Saving Rate.csv'
}
def money(s):
 return pd.to_numeric(s.astype('string').str.replace('$','',regex=False).str.replace(',','',regex=False),errors='coerce')
def make_macro():
 columns=[]
 with zipfile.ZipFile(ZIP_MACRO) as z:
  for label,filename in MACRO_FILES.items():
   if filename not in z.namelist():
    print('macro missing',filename);continue
   with z.open(filename) as f:d=pd.read_csv(f,on_bad_lines='skip')
   dates=pd.to_datetime(d.iloc[:,0],errors='coerce')
   value=pd.to_numeric(d.iloc[:,1],errors='coerce')
   s=pd.Series(value.to_numpy(),index=dates).dropna()
   s=s[~s.index.isna()].sort_index().resample('MS').mean().rename('macro_'+label)
   # observed data from month t-2, not t, to reduce look-ahead risk
   s=s.shift(2)
   columns.append(s)
 if not columns:return pd.DataFrame(columns=['month'])
 x=pd.concat(columns,axis=1).reset_index();x=x.rename(columns={x.columns[0]:'month'})
 x['month']=x['month'].dt.strftime('%Y-%m')
 return x

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 for p in (ZIP_IBM,ZIP_BC,ZIP_MACRO):
  if not p.exists():raise FileNotFoundError(f'Missing uploaded ZIP: {p}')
 started=time.time()
 with zipfile.ZipFile(ZIP_IBM) as z:
  with z.open('sd254_cards.csv') as f:cards=pd.read_csv(f)
  cards=cards.rename(columns={'User':'customer_id','CARD INDEX':'card_id','Credit Limit':'credit_limit','Card Type':'card_type'})
  cards['credit_limit']=money(cards.credit_limit)
  cards=cards[['customer_id','card_id','credit_limit','card_type']]
  # Credit-card portfolio, not debit cards; removes debit-card records.
  eligible=set(zip(cards.loc[cards.card_type.eq('Credit'),'customer_id'],cards.loc[cards.card_type.eq('Credit'),'card_id']))
  print('Credit cards',len(eligible),flush=True)
  aggregates=[]; processed=0
  with z.open('credit_card_transactions-ibm_v2.csv') as handle:
   for chunk in pd.read_csv(handle,chunksize=500000,usecols=['User','Card','Year','Month','Amount','MCC'],low_memory=False):
    processed+=len(chunk)
    # join on composite User + Card; source uses card index per user
    key=pd.MultiIndex.from_frame(chunk[['User','Card']]);sel=key.isin(eligible)
    d=chunk.loc[sel].copy()
    if len(d):
     d['amount']=money(d['Amount']);d=d[d.amount>0]
     d=d[d.Year.between(1990,2020)&d.Month.between(1,12)]
     d['month']=d.Year.astype('int16').astype(str)+'-'+d.Month.astype('int16').astype(str).str.zfill(2)
     a=d.groupby(['User','Card','month'],as_index=False).agg(spend=('amount','sum'),transactions=('amount','size'))
     aggregates.append(a)
    if processed%5000000<500000:print('transactions scanned',f'{processed:,}',flush=True)
 d=pd.concat(aggregates,ignore_index=True)
 d=d.groupby(['User','Card','month'],as_index=False).agg(spend=('spend','sum'),transactions=('transactions','sum'))
 d=d.rename(columns={'User':'customer_id','Card':'card_id'})
 del aggregates
 # create full monthly histories between observed first and last transaction for each card
 panels=[]
 for (uid,cid),group in d.groupby(['customer_id','card_id'],sort=False):
  period=pd.PeriodIndex(group.month,freq='M')
  idx=pd.period_range(period.min(),period.max(),freq='M')
  g=group.set_index(period)[['spend','transactions']].reindex(idx,fill_value=0)
  g['customer_id']=uid;g['card_id']=cid;g['month']=idx.astype(str)
  panels.append(g.reset_index(drop=True))
 panel=pd.concat(panels,ignore_index=True)
 panel=panel.merge(cards[['customer_id','card_id','credit_limit']],on=['customer_id','card_id'],how='left',validate='many_to_one')
 panel['date']=pd.to_datetime(panel.month+'-01')
 panel=panel.sort_values(['customer_id','card_id','date']).reset_index(drop=True)
 gr=panel.groupby(['customer_id','card_id'],sort=False)
 for lag in (1,2,3):
  panel[f'spend_lag_{lag}']=gr['spend'].shift(lag)
  panel[f'tx_lag_{lag}']=gr['transactions'].shift(lag)
 panel['spend_3m_avg']=gr['spend'].transform(lambda x:x.shift(1).rolling(3,min_periods=3).mean())
 panel['avg_ticket']=panel.spend/panel.transactions.replace(0,np.nan)
 panel['avg_ticket']=panel.avg_ticket.fillna(0)
 panel['month_num']=panel.date.dt.month
 panel['target_next_month_spend']=gr['spend'].shift(-1)
 panel['target_month']=(panel.date.dt.to_period('M')+1).astype(str)
 panel=panel.dropna(subset=['spend_lag_3','target_next_month_spend']).copy()
 macro=make_macro()
 panel=panel.merge(macro,on='month',how='left',validate='many_to_one')
 panel['dataset_source']='ibm_credit_transactions_and_lagged_macro'
 # Preserve IDs for time-safe cohort analytics, but DO NOT use identifiers as predictive features
 panel.to_csv(OUT/'cardiq_training.csv',index=False)
 with zipfile.ZipFile(ZIP_BC) as z:
  with z.open('BankChurners.csv') as f:bc=pd.read_csv(f)
 bc=bc.loc[:,~bc.columns.str.startswith('Naive_Bayes_Classifier')]
 bc.columns=[re.sub('[^a-z0-9]+','_',c.lower()).strip('_') for c in bc.columns]
 bc['dataset_source']='bankchurners_independent_cohort'
 bc.to_csv(OUT/'bankchurners_clean.csv',index=False)
 # USER-REQUESTED single CSV: typed union, NOT a valid customer-level join.
 union=pd.concat([panel,bc],ignore_index=True,sort=False)
 union.to_csv(OUT/'cardiq_all_sources_one_file.csv',index=False)
 del union
 details={'transaction_rows_scanned':int(processed),'credit_cards':len(eligible),'card_month_training_rows':len(panel),'customers':int(panel.customer_id.nunique()),'first_feature_month':str(panel.month.min()),'last_feature_month':str(panel.month.max()),'macro_nonnull_rates':{c:round(float(panel[c].notna().mean()),4) for c in panel if c.startswith('macro_')},'bankchurners_rows':len(bc),'join_warning':'BankChurners not customer-matched to IBM; union is storage only, not a joined ML training cohort.','macro_note':'All macro values lagged by two calendar months; release availability still varies by series.','elapsed_seconds':round(time.time()-started,1)}
 (OUT/'data_audit.json').write_text(json.dumps(details,indent=2))
 print(json.dumps(details,indent=2),flush=True)
if __name__=='__main__':main()
