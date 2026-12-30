# SDS Hackathon 2025: Predicting Insurance Charges 🩺

**Team:** NUS Statistics & Data Science Society  
**Achievement:** Top 3 out of 40 teams  

### 📘 Overview
This project predicts medical insurance charges using demographic and lifestyle data
and identifies the most influential cost drivers.

### 🧩 Key Features
- Exploratory Data Analysis (EDA) in R  
- Feature Engineering (categorical encoding, log transformation, interaction terms)  
- Model Comparison: Linear, Ridge, Lasso, Elastic Net, Random Forest, XGBoost  
- Feature Importance via AIC & SHAP  
- Fairness Analysis using Equalized Odds  

### ⚙️ Tech Stack
R 4.3  |  tidyverse  |  MASS  |  car  |  glmnet  |  randomForest  |  xgboost  

### 📊 Results
- Smoking status and its interactions with BMI & Age were the most influential.  
- Achieved R² > 0.85 on log-transformed charges.  
- Fairness checked across sex, region, and smoker groups.

### 🏁 Acknowledgement
Submitted for the **NUS SDS Mini-Datathon 2025**,  
where our team placed **Top 3 out of 40 teams**.

### How to run
The main analysis is in `SDS Hackathon.Rmd`, with notebooks in `Hackathon.ipynb` and `SDS_Hackathon.ipynb`. The Python scripts in this repo cover the decision tree, random forest, SHAP and fairness checks.
