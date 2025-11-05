import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# This script retrains the Random Forest using the same preprocessing as
# run_random_forest.py, then computes SHAP values and saves SHAP plots and
# aggregated factor-level SHAP importances.

# Load and preprocess (mirror run_random_forest.py)
df = pd.read_csv('insurance.csv')
for c in ['sex', 'smoker', 'region']:
    if c in df.columns:
        df[c] = df[c].astype('category')

# Standardize age/bmi
df['age_std'] = (df['age'] - df['age'].mean()) / df['age'].std(ddof=0)
df['bmi_std'] = (df['bmi'] - df['bmi'].mean()) / df['bmi'].std(ddof=0)

# smoker flag
df['smoker_flag'] = (df['smoker'] == 'yes').astype(int)
# interactions
df['bmi_smoker'] = df['bmi_std'] * df['smoker_flag']
df['age_smoker'] = df['age_std'] * df['smoker_flag']
# standardized interactions
if df['bmi_smoker'].std(ddof=0) != 0:
    df['bmi_smoker_std'] = (df['bmi_smoker'] - df['bmi_smoker'].mean()) / df['bmi_smoker'].std(ddof=0)
else:
    df['bmi_smoker_std'] = df['bmi_smoker']
if df['age_smoker'].std(ddof=0) != 0:
    df['age_smoker_std'] = (df['age_smoker'] - df['age_smoker'].mean()) / df['age_smoker'].std(ddof=0)
else:
    df['age_smoker_std'] = df['age_smoker']

# keep log_charges for inspection, but remove before encoding
import numpy as _np
if 'charges' in df.columns:
    df['log_charges'] = _np.log1p(df['charges'])

# sample weights
counts = df['smoker'].value_counts()
class_weight = {cls: len(df) / (len(counts) * cnt) for cls, cnt in counts.items()}
df['sample_weight'] = df['smoker'].map(class_weight)

# drop raw age,bmi
if 'age' in df.columns:
    df = df.drop(columns=['age'])
if 'bmi' in df.columns:
    df = df.drop(columns=['bmi'])

# extract weights and log_charges BEFORE get_dummies
sample_weights = df.pop('sample_weight') if 'sample_weight' in df.columns else pd.Series(np.ones(len(df)), index=df.index)
log_charges = df.pop('log_charges') if 'log_charges' in df.columns else None

# encode
df_enc = pd.get_dummies(df, drop_first=False)
# Ensure all encoded columns are numeric (convert categories/objects -> numeric). If
# conversion produces NaNs, fill with 0 (safe short-term fix for SHAP computations).
df_enc = df_enc.apply(pd.to_numeric, errors='coerce').fillna(0)

# features/target
X = df_enc.drop('charges', axis=1)
y = df_enc['charges']

# split
X_train, X_test, y_train, y_test, sw_train, sw_test = train_test_split(X, y, sample_weights, test_size=0.2, random_state=42)

# fit RF (same hyperparams)
rf = RandomForestRegressor(n_estimators=400, max_features=None, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train, sample_weight=sw_train)

# Save a model for later use (optional)
try:
    import joblib
    joblib.dump(rf, 'rf_model.joblib')
    print('Saved rf_model.joblib')
except Exception:
    pass

# Recompute predictions (just for reference)
y_pred = rf.predict(X_test)

# Attempt to import SHAP and compute Tree SHAP values
try:
    import shap
except Exception as e:
    print('shap is not installed or failed to import:', e)
    raise

# Create explainer and compute SHAP values. Use TreeExplainer if available.
try:
    # Use TreeExplainer without passing the background dataset to avoid
    # masked-data comparisons that may fail if dtypes mismatch. For tree
    # models, TreeExplainer works fine without an explicit background.
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
except Exception:
    # Fallback to a generic explainer using model.predict; this may be
    # slower but works for many models.
    explainer = shap.Explainer(rf.predict, X_train.values)
    shap_res = explainer(X_test.values)
    shap_values = shap_res.values

# Summary plot (save as PNG)
plt.figure(figsize=(8,6))
# use shap.summary_plot but capture figure; shap can draw to matplotlib
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig('shap_summary.png', dpi=300)
plt.close()
print('Saved: shap_summary.png')

# Dependence plots for bmi_smoker_std and age_smoker_std (fallback to non-std if missing)
for feat_name, out_name in [('bmi_smoker_std', 'shap_dependence_bmi_smoker.png'), ('age_smoker_std', 'shap_dependence_age_smoker.png')]:
    if feat_name not in X_test.columns:
        # try alternative
        alt = feat_name.replace('_std', '')
        if alt in X_test.columns:
            feat = alt
        else:
            print(f'Feature {feat_name} not found in X_test; skipping dependence plot')
            continue
    else:
        feat = feat_name
    plt.figure(figsize=(8,6))
    shap.dependence_plot(feat, shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(out_name, dpi=300)
    plt.close()
    print('Saved:', out_name)

# Compute per-feature mean(|SHAP|) and aggregate by factor
abs_mean = np.abs(shap_values).mean(axis=0)
shap_feat_imp = pd.Series(abs_mean, index=X_test.columns).sort_values(ascending=False)
shap_feat_imp.to_csv('shap_feature_importances.csv')
print('Saved: shap_feature_importances.csv')

# mapping to requested factors
def factor_name(feat: str) -> str:
    fname = feat.lower()
    if 'bmi_smoker' in fname:
        return 'Smoker_BMI'
    if 'age_smoker' in fname:
        return 'Smoker_Age'
    if 'age' in fname:
        return 'Age'
    if 'bmi' in fname:
        return 'BMI'
    if 'children' in fname:
        return 'Children'
    if fname.startswith('sex_') or fname == 'sex':
        return 'Sex'
    if fname.startswith('smoker_') or 'smoker' in fname or 'smoker_flag' in fname:
        return 'Smoker'
    if fname.startswith('region_') or 'region' in fname:
        return 'Region'
    return 'Other'

fi_df = shap_feat_imp.reset_index()
fi_df.columns = ['feature', 'shap_abs_mean']
fi_df['factor'] = fi_df['feature'].apply(factor_name)
factor_shap = fi_df.groupby('factor')['shap_abs_mean'].sum().reset_index()
# ensure requested ordering
requested_factors = ['Age', 'Sex', 'BMI', 'Children', 'Smoker', 'Region', 'Smoker_BMI', 'Smoker_Age']
fs = pd.DataFrame({'factor': requested_factors})
fs = fs.merge(factor_shap, on='factor', how='left').fillna(0)
fs = fs.rename(columns={'shap_abs_mean': 'importance'}).sort_values('importance', ascending=False)
fs.to_csv('shap_factor_importances.csv', index=False)
print('Saved: shap_factor_importances.csv')

# Plot factor importances
plt.figure(figsize=(8,4))
sns.barplot(x='importance', y='factor', data=fs, orient='h')
plt.title('SHAP Factor Importances')
plt.tight_layout()
plt.savefig('shap_factor_importances.png', dpi=300)
plt.close()
print('Saved: shap_factor_importances.png')

print('\nTop SHAP features:')
print(shap_feat_imp.head(15).to_string())
print('\nTop SHAP factors:')
print(fs.to_string(index=False))
