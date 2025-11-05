import pandas as pd
import numpy as np
import matplotlib
# Use non-interactive backend to avoid tkinter/main-loop errors when saving figures from scripts
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from datetime import datetime

# Utility: safe file writers that fall back to timestamped filenames if the original is locked
def safe_to_csv(df: pd.DataFrame, filename: str, index: bool = False) -> str:
    try:
        df.to_csv(filename, index=index)
        print(f"Saved: {filename}")
        return filename
    except PermissionError:
        base, ext = os.path.splitext(filename)
        alt = f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
        df.to_csv(alt, index=index)
        print(f"Permission denied for {filename}. Saved instead as: {alt}")
        return alt

def safe_write_json(obj, filename: str) -> str:
    try:
        with open(filename, 'w') as f:
            json.dump(obj, f, indent=2)
        print(f"Saved: {filename}")
        return filename
    except PermissionError:
        base, ext = os.path.splitext(filename)
        alt = f"{base}_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
        with open(alt, 'w') as f:
            json.dump(obj, f, indent=2)
        print(f"Permission denied for {filename}. Saved instead as: {alt}")
        return alt

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Load the data
data = pd.read_csv("insurance.csv")

print("=" * 80)
print("EXPLORATORY DATA ANALYSIS - INSURANCE DATASET")
print("=" * 80)

# 1. Basic Information
print("\n1. DATASET OVERVIEW")
print("-" * 80)
print(f"Dataset Shape: {data.shape[0]} rows, {data.shape[1]} columns")
print("\nFirst 5 rows:")
print(data.head())
print("\nLast 5 rows:")
print(data.tail())

# 2. Data Types and Missing Values
print("\n\n2. DATA TYPES AND MISSING VALUES")
print("-" * 80)
print(data.info())
print("\nMissing Values:")
print(data.isnull().sum())
print(f"\nTotal Missing Values: {data.isnull().sum().sum()}")

# 3. Statistical Summary
print("\n\n3. STATISTICAL SUMMARY")
print("-" * 80)
print("\nNumerical Variables:")
print(data.describe())
print("\nCategorical Variables:")
print(data.describe(include=['object']))

# 4. Unique Values in Categorical Columns
print("\n\n4. UNIQUE VALUES IN CATEGORICAL COLUMNS")
print("-" * 80)
for col in data.select_dtypes(include=['object']).columns:
    print(f"\n{col}:")
    print(data[col].value_counts())

# 5. Target Variable Analysis (charges)
print("\n\n5. TARGET VARIABLE ANALYSIS (Charges)")
print("-" * 80)
print(f"Mean: ${data['charges'].mean():.2f}")
print(f"Median: ${data['charges'].median():.2f}")
print(f"Std Dev: ${data['charges'].std():.2f}")
print(f"Min: ${data['charges'].min():.2f}")
print(f"Max: ${data['charges'].max():.2f}")
print(f"Skewness: {data['charges'].skew():.2f}")
print(f"Kurtosis: {data['charges'].kurtosis():.2f}")

# 6. Correlation Analysis
print("\n\n6. CORRELATION ANALYSIS")
print("-" * 80)
# Create numerical dataframe for correlation
numeric_data = data.select_dtypes(include=[np.number])
correlation_matrix = numeric_data.corr()
print("\nCorrelation with Charges:")
print(correlation_matrix['charges'].sort_values(ascending=False))


# Create a figure with multiple subplots
fig = plt.figure(figsize=(20, 15))

# Distribution of charges
plt.subplot(3, 3, 1)
plt.hist(data['charges'], bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('Charges')
plt.ylabel('Frequency')
## 7. Visualizations
## Note: Combined multi-plot figures have been removed per request.
print("\n\n7. VISUALIZATIONS")
print("-" * 80)
print("Creating and saving individual figures only (no compiled subplots)...")

print("\n\n" + "=" * 80)
print("EDA SETUP COMPLETE (individual figures will be saved below)")
print("=" * 80)

# Standardized bins for histograms
hist_bins = {
    'charges': 10,
    'age': 10,
    'bmi': 10,
    # Add more columns here if needed
}

# 5. Individual Visualizations (One Figure Per Plot)
print("\n\n5. INDIVIDUAL VISUALIZATIONS (ONE FIGURE PER PLOT)")
print("-" * 80)

# Distribution of Insurance Charges
plt.figure(figsize=(8, 5))
plt.hist(data['charges'], bins=hist_bins.get('charges', 10), edgecolor='black', alpha=0.7)
plt.xlabel('Charges')
plt.ylabel('Frequency')
plt.title('Distribution of Insurance Charges')
plt.tight_layout()
plt.savefig('charges_hist.png', dpi=300)
plt.close()
print("Saved: charges_hist.png")

# Distribution of Age
plt.figure(figsize=(8, 5))
plt.hist(data['age'], bins=hist_bins.get('age', 10), edgecolor='black', alpha=0.7, color='green')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.title('Distribution of Age')
plt.tight_layout()
plt.savefig('age_hist.png', dpi=300)
plt.close()
print("Saved: age_hist.png")

# Distribution of BMI
plt.figure(figsize=(8, 5))
plt.hist(data['bmi'], bins=hist_bins.get('bmi', 10), edgecolor='black', alpha=0.7, color='orange')
plt.xlabel('BMI')
plt.ylabel('Frequency')
plt.title('Distribution of BMI')
plt.tight_layout()
plt.savefig('bmi_hist.png', dpi=300)
plt.close()
print("Saved: bmi_hist.png")

# Charges by Smoker Status (Boxplot)
plt.figure(figsize=(8, 5))
sns.boxplot(x='smoker', y='charges', data=data)
plt.title('Charges by Smoker Status')
plt.tight_layout()
plt.savefig('charges_by_smoker_boxplot.png', dpi=300)
plt.close()
print("Saved: charges_by_smoker_boxplot.png")

# Charges by Sex (Boxplot)
plt.figure(figsize=(8, 5))
sns.boxplot(x='sex', y='charges', data=data)
plt.title('Charges by Sex')
plt.tight_layout()
plt.savefig('charges_by_sex_boxplot.png', dpi=300)
plt.close()
print("Saved: charges_by_sex_boxplot.png")

# Charges by Region (Boxplot)
plt.figure(figsize=(8, 5))
sns.boxplot(x='region', y='charges', data=data)
plt.xticks(rotation=45)
plt.title('Charges by Region')
plt.tight_layout()
plt.savefig('charges_by_region_boxplot.png', dpi=300)
plt.close()
print("Saved: charges_by_region_boxplot.png")

# Age vs Charges (Scatter)
plt.figure(figsize=(8, 5))
plt.scatter(data['age'], data['charges'], alpha=0.5)
plt.xlabel('Age')
plt.ylabel('Charges')
plt.title('Age vs Charges')
plt.tight_layout()
plt.savefig('age_vs_charges_scatter.png', dpi=300)
plt.close()
print("Saved: age_vs_charges_scatter.png")

# BMI vs Charges (Scatter)
plt.figure(figsize=(8, 5))
plt.scatter(data['bmi'], data['charges'], alpha=0.5, color='orange')
plt.xlabel('BMI')
plt.ylabel('Charges')
plt.title('BMI vs Charges')
plt.tight_layout()
plt.savefig('bmi_vs_charges_scatter.png', dpi=300)
plt.close()
print("Saved: bmi_vs_charges_scatter.png")

# Distribution of Number of Children (Bar)
plt.figure(figsize=(8, 5))
data['children'].value_counts().sort_index().plot(kind='bar', color='purple', alpha=0.7)
plt.xlabel('Number of Children')
plt.ylabel('Count')
plt.title('Distribution of Number of Children')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('children_barplot.png', dpi=300)
plt.close()
print("Saved: children_barplot.png")

# Additional individual visualizations (one figure per plot)

# Correlation Heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300)
plt.close()
print("Saved: correlation_heatmap.png")

# Age vs Charges by Smoker Status
plt.figure(figsize=(8, 5))
for smoker_status in data['smoker'].unique():
    subset = data[data['smoker'] == smoker_status]
    plt.scatter(subset['age'], subset['charges'], label=smoker_status, alpha=0.6)
plt.xlabel('Age')
plt.ylabel('Charges')
plt.title('Age vs Charges by Smoker Status')
plt.legend(title='Smoker')
plt.tight_layout()
plt.savefig('age_vs_charges_by_smoker.png', dpi=300)
plt.close()
print("Saved: age_vs_charges_by_smoker.png")

# BMI vs Charges by Smoker Status
plt.figure(figsize=(8, 5))
for smoker_status in data['smoker'].unique():
    subset = data[data['smoker'] == smoker_status]
    plt.scatter(subset['bmi'], subset['charges'], label=smoker_status, alpha=0.6)
plt.xlabel('BMI')
plt.ylabel('Charges')
plt.title('BMI vs Charges by Smoker Status')
plt.legend(title='Smoker')
plt.tight_layout()
plt.savefig('bmi_vs_charges_by_smoker.png', dpi=300)
plt.close()
print("Saved: bmi_vs_charges_by_smoker.png")

# Charges by Number of Children (Boxplot)
plt.figure(figsize=(8, 5))
sns.boxplot(x='children', y='charges', data=data)
plt.title('Charges by Number of Children')
plt.tight_layout()
plt.savefig('charges_by_children_boxplot.png', dpi=300)
plt.close()
print("Saved: charges_by_children_boxplot.png")

# Age Distribution by Sex
plt.figure(figsize=(8, 5))
for sex in data['sex'].unique():
    subset = data[data['sex'] == sex]
    plt.hist(subset['age'], bins=hist_bins.get('age', 10), alpha=0.6, label=sex)
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.title('Age Distribution by Sex')
plt.legend(title='Sex')
plt.tight_layout()
plt.savefig('age_distribution_by_sex.png', dpi=300)
plt.close()
print("Saved: age_distribution_by_sex.png")

# 9. DUPLICATE AND OUTLIER CHECKS
print("\n\n9. DATA QUALITY CHECKS: DUPLICATES AND OUTLIERS")
print("-" * 80)

# 9.1 Duplicate check (full-row duplicates)
dup_count = data.duplicated().sum()
print(f"Duplicate rows found: {dup_count}")
if dup_count > 0:
    duplicates_rows = data[data.duplicated(keep=False)].copy()
    # Group identical duplicate rows for a concise summary
    dup_groups = (
        duplicates_rows.groupby(list(data.columns))
        .size()
        .reset_index(name='duplicate_count')
        .sort_values('duplicate_count', ascending=False)
    )
    duplicates_rows.to_csv('duplicates_rows.csv', index=False)
    dup_groups.to_csv('duplicates_summary.csv', index=False)
    print("Saved: duplicates_rows.csv (all duplicate occurrences)")
    print("Saved: duplicates_summary.csv (unique duplicate rows with counts)")
else:
    print("No duplicate rows detected.")

# 9.2 Outlier check using IQR for each numeric column
numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
outlier_summary = []
outlier_flags = pd.DataFrame(index=data.index)

for col in numeric_cols:
    q1 = data[col].quantile(0.25)
    q3 = data[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = (data[col] < lower) | (data[col] > upper)
    count = int(mask.sum())
    percent = (count / len(data)) * 100 if len(data) else 0
    outlier_flags[f'outlier_{col}'] = mask

    outlier_summary.append({
        'column': col,
        'q1': q1,
        'q3': q3,
        'iqr': iqr,
        'lower_bound': lower,
        'upper_bound': upper,
        'outliers_count': count,
        'outliers_percent': percent,
        'min': data[col].min(),
        'max': data[col].max()
    })

    print(f"\nOutliers in {col}:")
    print(f"  Q1={q1:.3f}, Q3={q3:.3f}, IQR={iqr:.3f}")
    print(f"  Lower bound={lower:.3f}, Upper bound={upper:.3f}")
    print(f"  Count={count} ({percent:.2f}%)")

outlier_summary_df = pd.DataFrame(outlier_summary)
outlier_summary_df.to_csv('outliers_summary.csv', index=False)
print("\nSaved: outliers_summary.csv (IQR stats and counts per numeric column)")

if not outlier_flags.empty:
    any_outlier_mask = outlier_flags.any(axis=1)
    outlier_rows = data.loc[any_outlier_mask].copy()
    # Merge the flag columns to show which columns triggered outliers
    outlier_rows = outlier_rows.join(outlier_flags.loc[any_outlier_mask])
    outlier_rows.to_csv('outliers_rows.csv', index=False)
    print(f"Rows with outliers in any numeric column: {any_outlier_mask.sum()}")
    print("Saved: outliers_rows.csv (rows flagged with per-column outlier flags)")
else:
    print("No numeric columns found for outlier detection.")

# 10. ONE-HOT ENCODING FOR CATEGORICAL VARIABLES
print("\n\n10. ONE-HOT ENCODING FOR CATEGORICAL VARIABLES")
print("-" * 80)

# Create a copy of the data for encoding
data_encoded = data.copy()

# Apply one-hot encoding to sex, smoker, and region
# Using drop_first=False to keep all dummy variables (you can set drop_first=True to avoid multicollinearity)
data_encoded = pd.get_dummies(data_encoded, columns=['sex', 'smoker', 'region'], drop_first=False, dtype=int)

print(f"\nOriginal dataset shape: {data.shape}")
print(f"Encoded dataset shape: {data_encoded.shape}")
print(f"\nNew columns after one-hot encoding:")
print(data_encoded.columns.tolist())

print("\nFirst 5 rows of encoded dataset:")
print(data_encoded.head())

# Save the encoded dataset (handle file-in-use)
encoded_path = safe_to_csv(data_encoded, 'insurance_encoded.csv', index=False)

print("\n" + "=" * 80)
print("ONE-HOT ENCODING COMPLETE!")
print("=" * 80)

# 11. FEATURE ENGINEERING (Standardization, Log Transform, Class Weights)
print("\n\n11. FEATURE ENGINEERING")
print("-" * 80)

# We'll base features on the encoded dataset created above
fe_df = data_encoded.copy()

# Standardize age and bmi (z-score)
age_mean, age_std = float(data['age'].mean()), float(data['age'].std())
bmi_mean, bmi_std = float(data['bmi'].mean()), float(data['bmi'].std())
fe_df['age_std'] = (fe_df['age'] - age_mean) / (age_std if age_std != 0 else 1.0)
fe_df['bmi_std'] = (fe_df['bmi'] - bmi_mean) / (bmi_std if bmi_std != 0 else 1.0)

# Log-transform charges to reduce right skew; use log1p to be safe (charges >= 0)
fe_df['log_charges'] = np.log1p(fe_df['charges'])

# Do not scale 'children' as it's small range (0-5)

# Smoker class weights for imbalance handling (balanced weighting)
smoker_counts = data['smoker'].value_counts()
num_classes = smoker_counts.shape[0]
total = len(data)
class_weights = {cls: total / (num_classes * cnt) for cls, cnt in smoker_counts.items()}
fe_df['smoker_weight'] = data['smoker'].map(class_weights)

# Save engineered dataset
fe_output_csv = safe_to_csv(fe_df, 'insurance_features.csv', index=False)

# Persist parameters for reproducibility
fe_params = {
    'standardization': {
        'age': {'mean': age_mean, 'std': age_std},
        'bmi': {'mean': bmi_mean, 'std': bmi_std},
    },
    'log_transform': {'column': 'charges', 'method': 'log1p'},
    'class_weights': {'smoker': class_weights},
    'one_hot_columns': [c for c in fe_df.columns if c.startswith('sex_') or c.startswith('smoker_') or c.startswith('region_')],
    'generated_columns': ['age_std', 'bmi_std', 'log_charges', 'smoker_weight'],
}
params_path = safe_write_json(fe_params, 'feature_engineering_params.json')

print(f"Engineered dataset saved: {fe_output_csv}")
print(f"Parameters saved: {params_path}")
print("Columns added: age_std, bmi_std, log_charges, smoker_weight")
print("\n" + "=" * 80)
print("FEATURE ENGINEERING COMPLETE!")
print("=" * 80)

# 11.5 MULTICOLLINEARITY CHECKS
print("\n\n11.5 MULTICOLLINEARITY CHECKS")
print("-" * 80)

# Build feature matrix used for modeling (same as later)
one_hot_cols = [c for c in fe_df.columns if c.startswith('sex_') or c.startswith('smoker_') or c.startswith('region_')]
feature_cols = ['age_std', 'bmi_std', 'children'] + one_hot_cols
X_mc = fe_df[feature_cols].copy()

# 1) Correlation pairs (absolute correlation > 0.8)
corr_matrix = X_mc.corr().abs()
high_corr_pairs = []
cols = corr_matrix.columns
for i in range(len(cols)):
    for j in range(i+1, len(cols)):
        if corr_matrix.iloc[i, j] > 0.8:
            high_corr_pairs.append((cols[i], cols[j], corr_matrix.iloc[i, j]))

if high_corr_pairs:
    print("High absolute correlations (>|0.8|) found:")
    for a, b, v in high_corr_pairs:
        print(f"  {a} <-> {b}: {v:.3f}")
    pd.DataFrame(high_corr_pairs, columns=['feature_1', 'feature_2', 'abs_corr']).to_csv('high_correlation_pairs.csv', index=False)
    print("Saved: high_correlation_pairs.csv")
else:
    print("No feature pairs with absolute correlation > 0.8 found.")

# 2) VIF (variance inflation factor)
print("\nComputing VIF for each feature (this may take a moment)...")
try:
    from sklearn.linear_model import LinearRegression
    vif_list = []
    for i, col in enumerate(feature_cols):
        y_vif = X_mc[col].values
        X_vif = X_mc.drop(columns=[col]).values
        # Fit linear model to compute R^2
        lr = LinearRegression()
        lr.fit(X_vif, y_vif)
        r2 = lr.score(X_vif, y_vif)
        vif = 1.0 / (1.0 - r2) if r2 < 0.9999 else float('inf')
        vif_list.append({'feature': col, 'r2': r2, 'vif': vif})
    vif_df = pd.DataFrame(vif_list).sort_values('vif', ascending=False)
    vif_df['high_vif'] = vif_df['vif'] > 5.0
    vif_df.to_csv('vif_report.csv', index=False)
    print("Saved: vif_report.csv")
    print(vif_df)
except Exception as e:
    print("Could not compute VIF (sklearn LinearRegression required). Error:", e)

# 3) Condition number of feature matrix (after scaling)
from sklearn.preprocessing import StandardScaler
scaler_mc = StandardScaler()
X_scaled = scaler_mc.fit_transform(X_mc)
try:
    cond_number = np.linalg.cond(X_scaled)
    print(f"\nCondition number of scaled feature matrix: {cond_number:.3f}")
    if cond_number > 30:
        print("  Condition number suggests potential multicollinearity (rule-of-thumb: > 30). Consider investigating high-VIF features or applying dimensionality reduction.")
    else:
        print("  Condition number is within acceptable range.")
    # Save a short multicollinearity summary
    mc_summary = {
        'n_features': X_mc.shape[1],
        'n_samples': X_mc.shape[0],
        'condition_number': float(cond_number),
        'high_corr_pairs': len(high_corr_pairs),
    }
    pd.DataFrame([mc_summary]).to_csv('multicollinearity_summary.csv', index=False)
    print('Saved: multicollinearity_summary.csv')
except Exception as e:
    print('Could not compute condition number:', e)


# 12. RANDOM FOREST REGRESSION WITH VALIDATION SET
print("\n\n12. RANDOM FOREST REGRESSION (with validation set)")
print("-" * 80)

try:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        r2_score,
        median_absolute_error,
        mean_absolute_percentage_error,
    )
    from sklearn.inspection import permutation_importance
except Exception as e:
    print("scikit-learn is required for this step. Please install it with: pip install scikit-learn")
    print(f"Details: {e}")
else:
    # Prepare features: standardized age/bmi, children, and all one-hot columns
    one_hot_cols = [c for c in fe_df.columns if c.startswith('sex_') or c.startswith('smoker_') or c.startswith('region_')]
    feature_cols = ['age_std', 'bmi_std', 'children'] + one_hot_cols

    # Train/validation split
    RANDOM_STATE = 42
    TEST_SIZE = 0.2

    def evaluate_target(target_col: str, inverse_fn=None):
        X = fe_df[feature_cols]
        y = fe_df[target_col]

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )

        rf = RandomForestRegressor(
            n_estimators=400,
            max_features=None,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            oob_score=False,
        )
        rf.fit(X_train, y_train)

        y_pred_val = rf.predict(X_val)

        # Metrics in model space
        mae = mean_absolute_error(y_val, y_pred_val)
        medae = median_absolute_error(y_val, y_pred_val)
        # Compute RMSE as sqrt of MSE to support older sklearn versions
        rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
        mape = mean_absolute_percentage_error(y_val, y_pred_val)
        r2 = r2_score(y_val, y_pred_val)

        results = {
            'target': target_col,
            'mae_model_space': mae,
            'rmse_model_space': rmse,
            'medae_model_space': medae,
            'mape_model_space': mape,
            'r2_model_space': r2,
        }

        # If an inverse transform is provided (e.g., expm1 for log target),
        # also compute metrics in original charges scale
        preds_df = pd.DataFrame(index=y_val.index)
        preds_df[f'true_{target_col}'] = y_val
        preds_df[f'pred_{target_col}'] = y_pred_val

        if inverse_fn is not None:
            y_val_orig = inverse_fn(y_val)
            y_pred_orig = inverse_fn(y_pred_val)
            mae_orig = mean_absolute_error(y_val_orig, y_pred_orig)
            medae_orig = median_absolute_error(y_val_orig, y_pred_orig)
            rmse_orig = np.sqrt(mean_squared_error(y_val_orig, y_pred_orig))
            mape_orig = mean_absolute_percentage_error(y_val_orig, y_pred_orig)
            r2_orig = r2_score(y_val_orig, y_pred_orig)
            results.update({
                'mae_original_scale': mae_orig,
                'medae_original_scale': medae_orig,
                'rmse_original_scale': rmse_orig,
                'mape_original_scale': mape_orig,
                'r2_original_scale': r2_orig,
            })
            preds_df['true_charges'] = y_val_orig
            preds_df['pred_charges'] = y_pred_orig

        # Save predictions
        preds_path = safe_to_csv(
            preds_df.reset_index(drop=True),
            f'rf_predictions_{target_col}.csv',
            index=False,
        )

        # Feature importances (impurity-based)
        fi_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': rf.feature_importances_,
        }).sort_values('importance', ascending=False)
        fi_path = safe_to_csv(fi_df, f'rf_feature_importances_{target_col}.csv', index=False)

        # Permutation importance on validation set
        pi = permutation_importance(rf, X_val, y_val, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
        pi_df = pd.DataFrame({
            'feature': feature_cols,
            'permutation_importance_mean': pi.importances_mean,
            'permutation_importance_std': pi.importances_std,
        }).sort_values('permutation_importance_mean', ascending=False)
        pi_path = safe_to_csv(pi_df, f'rf_permutation_importances_{target_col}.csv', index=False)

        # Aggregate importances by factor (age/bmi/children/sex/smoker/region)
        def factor_name(feat: str) -> str:
            if feat == 'age_std':
                return 'age'
            if feat == 'bmi_std':
                return 'bmi'
            if feat == 'children':
                return 'children'
            if feat.startswith('sex_'):
                return 'sex'
            if feat.startswith('smoker_'):
                return 'smoker'
            if feat.startswith('region_'):
                return 'region'
            return 'other'

        fi_df['factor'] = fi_df['feature'].apply(factor_name)
        factor_fi = fi_df.groupby('factor')['importance'].sum().reset_index().sort_values('importance', ascending=False)
        factor_fi_path = safe_to_csv(factor_fi, f'rf_factor_importances_{target_col}.csv', index=False)

        # Plot feature importances
        plt.figure(figsize=(10, 6))
        top_n = min(20, len(fi_df))
        sns.barplot(x='importance', y='feature', data=fi_df.head(top_n), orient='h')
        plt.title(f'Random Forest Feature Importances ({target_col})')
        plt.tight_layout()
        plt.savefig(f'rf_feature_importances_{target_col}.png', dpi=300)
        plt.close()

        # Plot factor importances
        plt.figure(figsize=(8, 5))
        sns.barplot(x='importance', y='factor', data=factor_fi, orient='h')
        plt.title(f'Random Forest Factor Importances ({target_col})')
        plt.tight_layout()
        plt.savefig(f'rf_factor_importances_{target_col}.png', dpi=300)
        plt.close()

        # Save metrics to CSV
        metrics_df = pd.DataFrame([results])
        metrics_path = safe_to_csv(metrics_df, f'rf_metrics_{target_col}.csv', index=False)

        return {
            'model': rf,
            'metrics': results,
            'metrics_path': metrics_path,
            'preds_path': preds_path,
            'fi_path': fi_path,
            'pi_path': pi_path,
            'factor_fi_path': factor_fi_path,
        }

    # Evaluate on raw charges
    print("\nTraining on target: charges")
    res_charges = evaluate_target('charges', inverse_fn=None)
    print("Metrics (model scale = original charges):")
    for k in ['mae_model_space','medae_model_space','rmse_model_space','mape_model_space','r2_model_space']:
        print(f"  {k}: {res_charges['metrics'][k]:.4f}")
    print(f"Saved metrics: {res_charges['metrics_path']}")

    # Evaluate on log-transformed charges
    print("\nTraining on target: log_charges (will also report metrics on original scale)")
    res_log = evaluate_target('log_charges', inverse_fn=np.expm1)
    print("Metrics (model scale = log1p(charges)):")
    for k in ['mae_model_space','medae_model_space','rmse_model_space','mape_model_space','r2_model_space']:
        print(f"  {k}: {res_log['metrics'][k]:.4f}")
    print("Metrics (original charges scale):")
    for k in ['mae_original_scale','medae_original_scale','rmse_original_scale','mape_original_scale','r2_original_scale']:
        print(f"  {k}: {res_log['metrics'][k]:.4f}")
    print(f"Saved metrics: {res_log['metrics_path']}")

    # Quick recommendation based on R2 and RMSE on original scale (when available)
    def best_target_suggestion():
        # Prefer comparison on original scale
        if 'r2_original_scale' in res_log['metrics']:
            r2_ch = res_charges['metrics']['r2_model_space']
            r2_log = res_log['metrics']['r2_original_scale']
            rmse_ch = res_charges['metrics']['rmse_model_space']
            rmse_log = res_log['metrics']['rmse_original_scale']
            if (r2_log > r2_ch) and (rmse_log < rmse_ch):
                return "log_charges"
            else:
                return "charges"
        # Fallback if no original scale metrics
        return "charges"

    suggestion = best_target_suggestion()
    print("\nTarget choice suggestion:")
    if suggestion == 'log_charges':
        print("  Using log_charges tends to stabilize variance and can improve fit. Based on validation metrics, log_charges looks preferable.")
    else:
        print("  Using raw charges performs as well or better on validation. Keeping charges as the target is reasonable.")

    print("\nArtifacts saved:")
    print("  - Predictions CSVs: rf_predictions_charges.csv, rf_predictions_log_charges.csv")
    print("  - Feature importances (CSV/PNG) for both targets")
    print("  - Factor-level importances (CSV/PNG) for both targets")


# Optional: fit a Gamma distribution to the charges and save a plot
try:
    from scipy.stats import gamma
except Exception as e:
    print("scipy not available — skipping Gamma fit. Install with: pip install scipy")
else:
    try:
        # use the main DataFrame `data` loaded earlier and select the 'charges' column
        charges_series = data['charges'].astype(float)

        # Fit a Gamma distribution (fix location to 0 since charges are non-negative)
        shape, loc, scale = gamma.fit(charges_series, floc=0)

        # Plot histogram and fitted PDF, save to PNG
        plt.figure(figsize=(8, 5))
        plt.hist(charges_series, bins=30, density=True, alpha=0.6, color='blue', edgecolor='black')
        xmin, xmax = plt.xlim()
        x = np.linspace(xmin, xmax, 200)
        p = gamma.pdf(x, shape, loc, scale)
        plt.plot(x, p, 'r-', lw=2, label=f'Gamma fit (shape={shape:.2f}, scale={scale:.2f})')
        plt.title('Histogram and Gamma Distribution Fit')
        plt.xlabel('Charges')
        plt.ylabel('Density')
        plt.legend()
        plt.tight_layout()
        plt.savefig('charges_gamma_fit.png', dpi=300)
        plt.close()
        print('Saved: charges_gamma_fit.png')
    except Exception as e:
        print('Could not fit Gamma distribution or plot it:', e)

