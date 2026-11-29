# CardIQ interview briefing — explain the first principles in 90 seconds

## The story (90 seconds)

"I created CardIQ, a financial-services analytics prototype answering a practical question: can a card issuer predict next month's customer purchase activity early enough to investigate changes? I started with a multi-gigabyte transaction table, filtered credit rather than debit cards, and aggregated purchases by card and month. I engineered lagged spending and transaction features and joined lagged economic indicators. The label is strictly the following month's card purchases, so I made chronological rather than random train–validation–test splits to avoid future-data leakage. I compared five regressors, including a three-layer neural network, against a transparent historical baseline. XGBoost won on validation MAE and earned a $547 test MAE and 0.831 R² on an untouched later period. I used SHAP and permutation importance to interpret the learned relationships. For additional scope, I trained an independently evaluated customer-attrition classifier and an economic-feature ablation test. The most important lessons were rigorous target construction, testing against a baseline, and communicating that predictive association does not establish a causal business intervention."

## First-principles interviewer follow-ups

**Why predict spending rather than card default?** Regression is the explicit assignment objective. Spending forecasts have a direct descriptive business use in volume planning; default is a separate supervised classification problem requiring separate evaluation and governance.

**What is the unit of analysis?** Credit card × month. Features describe month t and its prior history; label is purchases in month t+1. A card-month panel preserves order and prevents event-level leakage.

**Why chronological split?** Random card-month splits would let a model learn from later calendar months while evaluated on earlier periods. A calendar holdout is a better forward-prediction proxy, though it does not prove generalization to entirely new cardholders.

**Why choose MAE?** Mean absolute error is interpretable in dollars and less sensitive to large spending outliers than RMSE. Report RMSE and R² in parallel to reveal large misses and explained variation.

**Why five models?** Ridge establishes whether simple linear structure suffices, forests/boosting learn nonlinear interactions, and a three-layer neural net tests another function class. The neural network underperformed boosting here, a meaningful technical finding rather than a failure.

**What is the naive baseline?** Predict next month's purchases equal this month's purchases; on the same 3,000-row held-out sample, this was $676 MAE versus XGBoost's $546 MAE.

**Does inflation cause spending changes?** Not established. Macroeconomic variables were lagged and tested as predictors, but confounding, changing cohorts, and the synthetic nature of the dataset prevent causal inference.

**What about the second Kaggle cohort?** BankChurners has no linked identity with the IBM users. I used it for an independent retention classifier instead of constructing a fictional customer join. Its 0.977 ROC-AUC is an in-sample-distribution holdout statistic, not evidence of live retention uplift.

**What did you not finish?** The rubric also requires a pretrained TabPFN foundation regressor and W&B cloud experiments. The scripted integrations exist, but this sandbox cannot fetch the model weights or authenticate cloud runs; the five conventional models and local tuning experiments are evaluated on real Kaggle files.

## Show the interviewer

1. Executive briefing → articulate stakeholder decision.
2. Dataset/EDA → explain transaction-to-panel engineering and temporal data leakage.
3. Prediction studio → change historical spend and compare working fitted models.
4. Evaluation → focus on MAE, untouched test, failure modes, and naive baseline.
5. Explainability → SHAP attributions and caveat on causal interpretations.
6. Hyperparameter tuning and churn economics → demonstrate research discipline and constrained scope.

## Credibility risks to avoid

Do not say "24 million bank customers" (the large number refers to **transactions**, and the users are simulated). Do not say "three datasets were joined by customer ID" (they were not). Do not claim "production deployment", "TabPFN evaluated", "W&B logged", "reduced attrition", or "caused higher spend" without actual proof.
