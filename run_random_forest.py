import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error, mean_absolute_percentage_error
from sklearn.inspection import permutation_importance

# Load and encode
df = pd.read_csv('insurance.csv')
# --- Feature engineering (categorical casting, standardize, interactions, sample weights) ---
# Ensure categorical columns are proper dtypes (sex, smoker, region)
for c in ['sex', 'smoker', 'region']:
    if c in df.columns:
        df[c] = df[c].astype('category')

# Standardize age and BMI (z-score). We compute these first on the raw columns
# and keep standardized columns for modeling (drop raw later).
df['age_std'] = (df['age'] - df['age'].mean()) / df['age'].std(ddof=0)
df['bmi_std'] = (df['bmi'] - df['bmi'].mean()) / df['bmi'].std(ddof=0)

# Binary smoker flag for interactions/sample weights
df['smoker_flag'] = (df['smoker'] == 'yes').astype(int)

# Interaction terms: BMI * I(smoker=yes) and Age * I(smoker=yes)
# Use the standardized age/bmi so interactions are on comparable scales.
df['bmi_smoker'] = df['bmi_std'] * df['smoker_flag']
df['age_smoker'] = df['age_std'] * df['smoker_flag']

# Standardize the interaction terms as well (z-score)
df['bmi_smoker_std'] = (df['bmi_smoker'] - df['bmi_smoker'].mean()) / df['bmi_smoker'].std(ddof=0)
df['age_smoker_std'] = (df['age_smoker'] - df['age_smoker'].mean()) / df['age_smoker'].std(ddof=0)

# Optional numeric transformation of the target (log transform) for inspection
# We'll keep both raw `charges` and `log_charges` available; model below still uses `charges`.
df['log_charges'] = np.log1p(df['charges'])

# Compute simple class/sample weights to upweight the minority smoker class.
# Weight formula: n_samples / (n_classes * count[class]) — common balanced weighting.
counts = df['smoker'].value_counts()
class_weight = {cls: len(df) / (len(counts) * cnt) for cls, cnt in counts.items()}
df['sample_weight'] = df['smoker'].map(class_weight)

# Drop the raw 'age' and 'bmi' columns (we keep standardized versions and interactions)
df = df.drop(columns=['age', 'bmi'])

# Extract sample weights and any transformed target BEFORE one-hot encoding so
# they are not treated as categorical features by `get_dummies`.
sample_weights = df.pop('sample_weight') if 'sample_weight' in df.columns else pd.Series(np.ones(len(df)), index=df.index)
# Keep log_charges available for inspection but remove it from the feature set
log_charges = df.pop('log_charges') if 'log_charges' in df.columns else None

# One-hot encode categorical variables (keep all dummies). Doing this after
# numeric feature construction keeps engineered numeric features intact.
df_enc = pd.get_dummies(df, drop_first=False)

# Features / target
X = df_enc.drop('charges', axis=1)
y = df_enc['charges']

# Split (keep sample weights aligned by passing it to train_test_split)
X_train, X_test, y_train, y_test, sw_train, sw_test = train_test_split(
    X, y, sample_weights, test_size=0.2, random_state=42
)

# Train Random Forest
rf = RandomForestRegressor(n_estimators=400, max_features=None, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train, sample_weight=sw_train)

# Predict
y_pred = rf.predict(X_test)

# Metrics
mae = mean_absolute_error(y_test, y_pred)
medae = median_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = mean_absolute_percentage_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Random Forest R^2: {r2:.4f}")
print(f"Random Forest RMSE: {rmse:.4f}")

# Save metrics
metrics = {'model': 'RandomForest', 'r2': r2, 'rmse': rmse, 'mae': mae, 'medae': medae, 'mape': mape}
pd.DataFrame([metrics]).to_csv('rf_metrics.csv', index=False)
print('Saved: rf_metrics.csv')

# Predictions
preds = X_test.copy()
preds['true_charges'] = y_test.values
preds['pred_charges'] = y_pred
preds.to_csv('rf_predictions.csv', index=False)
print('Saved: rf_predictions.csv')

# Feature importances (impurity)
fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
fi.to_csv('rf_feature_importances.csv')
print('Saved: rf_feature_importances.csv')

# Permutation importance
pi = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
pi_df = pd.DataFrame({'feature': X.columns, 'pi_mean': pi.importances_mean, 'pi_std': pi.importances_std}).sort_values('pi_mean', ascending=False)
pi_df.to_csv('rf_permutation_importances.csv', index=False)
print('Saved: rf_permutation_importances.csv')

# Factor aggregation (age/bmi/children/sex/smoker/region)
def factor_name(feat: str) -> str:
    # Map feature names to the exact factor labels you requested.
    # We prioritize specific engineered names first (smoker interactions), then
    # fall back to broader groups.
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

fi_df = fi.reset_index()
fi_df.columns = ['feature', 'importance']
fi_df['factor'] = fi_df['feature'].apply(factor_name)
# Aggregate importances by the requested factor labels and only keep those labels
factor_importance = fi_df.groupby('factor')['importance'].sum().reset_index()

# Ensure we report exactly the requested factors (missing ones get zero importance)
requested_factors = ['Age', 'Sex', 'BMI', 'Children', 'Smoker', 'Region', 'Smoker_BMI', 'Smoker_Age']
fi_factors = pd.DataFrame({'factor': requested_factors})
fi_factors = fi_factors.merge(factor_importance, on='factor', how='left').fillna(0)
fi_factors = fi_factors.rename(columns={'importance': 'importance'}).sort_values('importance', ascending=False)
fi_factors.to_csv('rf_factor_importances.csv', index=False)
print('Saved: rf_factor_importances.csv')

# Plots
plt.figure(figsize=(10,6))
sns.barplot(x='importance', y='feature', data=fi_df.head(20), orient='h')
plt.title('Random Forest Feature Importances')
plt.tight_layout()
plt.savefig('rf_feature_importances.png', dpi=300)
plt.close()
print('Saved: rf_feature_importances.png')

plt.figure(figsize=(10,6))
sns.barplot(x='pi_mean', y='feature', data=pi_df.head(20), orient='h')
plt.title('Random Forest Permutation Importances')
plt.tight_layout()
plt.savefig('rf_permutation_importances.png', dpi=300)
plt.close()
print('Saved: rf_permutation_importances.png')

plt.figure(figsize=(8,4))
sns.barplot(x='importance', y='factor', data=factor_importance, orient='h')
plt.title('Random Forest Factor Importances')
plt.tight_layout()
plt.savefig('rf_factor_importances.png', dpi=300)
plt.close()
print('Saved: rf_factor_importances.png')

print('\nTop features (by impurity importance):')
print(fi.head(10).to_string())
