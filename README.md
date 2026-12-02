# CardIQ — Consumer Spending & Portfolio Intelligence

### End-to-End Machine Learning | Financial Analytics | Explainable AI

**CardIQ** is an end-to-end data science project designed to help financial institutions understand consumer spending behavior and anticipate future credit-card purchase activity.

Built with Python, Streamlit, and machine learning, CardIQ transforms historical transaction data into predictive forecasts, interactive visualizations, and interpretable insights for financial-services decision-making.

The project demonstrates fundamental data science skills: data preparation, feature engineering, model development, chronological validation, hyperparameter tuning, explainable AI, and business communication.

## Explore the Project

- **[GitHub Repository — Source Code](https://github.com/ihendrix/CardIQ-Consumer-Spending-Intelligence)**
- **[Interactive Streamlit Application](https://credit-consumer-spending-intelligence.streamlit.app/)**
- **[Hugging Face — Project Showcase](https://huggingface.co/spaces/ih2585/DS_FINAL)**
- **[Model Card and Evaluation Methodology](https://github.com/ihendrix/CardIQ-Consumer-Spending-Intelligence/blob/main/MODEL_CARD.md)**
- **[Presentation and Grading Requirements](https://github.com/ihendrix/CardIQ-Consumer-Spending-Intelligence/blob/main/PRESENTATION_AND_RUBRIC.md)**
- **[Internship Interview Project Brief](https://github.com/ihendrix/CardIQ-Consumer-Spending-Intelligence/blob/main/INTERVIEW_BRIEF.md)**

*The Streamlit app is separately hosted; verify its availability before sharing.*

## Machine Learning Performance

Five regression models were evaluated on historical, synthetic IBM credit-card transaction data.

| Model | Test MAE | Test R² |
|---|---:|---:|
| XGBoost | **$547.18** | **0.831** |
| Histogram Gradient Boosting | $550.26 | 0.830 |
| Ridge Regression | $570.99 | 0.824 |
| Random Forest | $588.05 | 0.817 |
| Deep Neural Network (MLP) | $711.60 | 0.767 |

**Best evaluated model:** XGBoost, selected using validation mean absolute error.

## Three Analytical Components

**1. Consumer Spending Forecasting**

Predict next-month credit-card purchases using historical transaction patterns and engineered features.

**2. Customer Retention Analytics**

Analyze customer attrition using an independent credit-card customer dataset.

**3. Economic Conditions and Model Experimentation**

Evaluate whether lagged macroeconomic indicators contribute useful predictive information and compare hyperparameter configurations through Weights & Biases.

## Technology Stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · Neural Networks · SHAP · Streamlit · Weights & Biases · GitHub

## Data Sources

- IBM Credit Card Transactions — synthetic, historical transaction records
- BankChurners — independent customer retention dataset
- US Economic Indicators — historical macroeconomic data

## Project Limitations

This is an educational financial analytics case study. The IBM transactions are synthetic, the BankChurners population is analyzed separately, and the reported model performance is not evidence of performance on live banking data.

Predictions and model explanations are intended for analytical demonstration, not lending decisions.

**Developed as a final data science project and technical portfolio case study.**
