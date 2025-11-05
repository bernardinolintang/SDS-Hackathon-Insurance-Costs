"""
compute_fairness.py — reweight experiment

This script retrains the RandomForest with different smoker-weight multipliers
and records group-wise MAE/MSE/RMSE/R2 for each multiplier.

It saves results to `fairness_reweight_results.csv`.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_PATH = 'insurance.csv'
MULTIPLIERS = [1.0, 1.5, 2.0]


def prepare_features(df):
    for c in ['sex', 'smoker', 'region']:
        if c in df.columns:
            df[c] = df[c].astype('category')
    df['age_std'] = (df['age'] - df['age'].mean()) / df['age'].std(ddof=0)
    df['bmi_std'] = (df['bmi'] - df['bmi'].mean()) / df['bmi'].std(ddof=0)
    df['smoker_flag'] = (df['smoker'] == 'yes').astype(int)
    df['bmi_smoker'] = df['bmi_std'] * df['smoker_flag']
    df['age_smoker'] = df['age_std'] * df['smoker_flag']
    if df['bmi_smoker'].std(ddof=0) != 0:
        df['bmi_smoker_std'] = (df['bmi_smoker'] - df['bmi_smoker'].mean()) / df['bmi_smoker'].std(ddof=0)
    else:
        df['bmi_smoker_std'] = df['bmi_smoker']
    if df['age_smoker'].std(ddof=0) != 0:
        df['age_smoker_std'] = (df['age_smoker'] - df['age_smoker'].mean()) / df['age_smoker'].std(ddof=0)
    else:
        df['age_smoker_std'] = df['age_smoker']
    df['log_charges'] = np.log1p(df['charges'])
    return df


def group_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else float('nan')
    return mae, mse, rmse, r2


def derive_label_from_dummies(df, prefix, fallback_name=None):
    cols = [c for c in df.columns if c.startswith(prefix + '_')]
    if cols:
        def pick(row):
            for c in cols:
                if row.get(c, 0) == 1:
                    return c.split(prefix + '_', 1)[1]
            vals = row[cols].values
            return cols[int(np.nanargmax(vals))].split(prefix + '_', 1)[1]
        return df.apply(pick, axis=1)
    if fallback_name and fallback_name in df.columns:
        return df[fallback_name].map({1: 'yes', 0: 'no'})
    if prefix in df.columns:
        return df[prefix]
    return pd.Series([None]*len(df))


def run_reweight_experiment(multipliers=MULTIPLIERS, cv_folds=1):
    df0 = pd.read_csv(DATA_PATH)
    results = []
    for mult in multipliers:
        df = df0.copy()
        df = prepare_features(df)
        counts = df['smoker'].value_counts()
        base_class_weight = {cls: len(df) / (len(counts) * cnt) for cls, cnt in counts.items()}
        # Ensure sample_weight is numeric (float) so multiplication works
        df['sample_weight'] = df['smoker'].map(base_class_weight).astype(float)
        df.loc[df['smoker'] == 'yes', 'sample_weight'] = df.loc[df['smoker'] == 'yes', 'sample_weight'].astype(float) * float(mult)
        if 'age' in df.columns and 'bmi' in df.columns:
            df = df.drop(columns=['age', 'bmi'])
        sample_weights = df.pop('sample_weight') if 'sample_weight' in df.columns else pd.Series(np.ones(len(df)), index=df.index)
        _ = df.pop('log_charges') if 'log_charges' in df.columns else None
        df_enc = pd.get_dummies(df, drop_first=False)
        df_enc = df_enc.apply(pd.to_numeric, errors='coerce').fillna(0)
        X = df_enc.drop('charges', axis=1)
        y = df_enc['charges']
        if cv_folds <= 1:
            X_train, X_test, y_train, y_test, sw_train, sw_test = train_test_split(X, y, sample_weights, test_size=0.2, random_state=42)
            rf = RandomForestRegressor(n_estimators=400, max_features=None, random_state=42, n_jobs=-1)
            rf.fit(X_train, y_train, sample_weight=sw_train)
            y_pred = rf.predict(X_test)
            mae, mse, rmse, r2 = group_metrics(y_test, y_pred)
            results.append({'multiplier': mult, 'group_var': 'Overall', 'group_value': 'Overall', 'count': len(y_test), 'mae': mae, 'mse': mse, 'rmse': rmse, 'r2': r2})
            preds = X_test.copy()
            preds['true_charges'] = y_test.values
            preds['pred_charges'] = y_pred
            sex_series = derive_label_from_dummies(preds, 'sex')
            if sex_series.isnull().all():
                sex_series = preds['sex'] if 'sex' in preds.columns else pd.Series(['unknown']*len(preds))
            smoker_series = preds['smoker_flag'].map({1: 'yes', 0: 'no'}) if 'smoker_flag' in preds.columns else derive_label_from_dummies(preds, 'smoker')
            if smoker_series.isnull().all():
                smoker_series = preds['smoker'] if 'smoker' in preds.columns else pd.Series(['unknown']*len(preds))
            region_series = derive_label_from_dummies(preds, 'region')
            if region_series.isnull().all():
                region_series = preds['region'] if 'region' in preds.columns else pd.Series(['unknown']*len(preds))
            preds['sex_label'] = sex_series
            preds['smoker_label'] = smoker_series
            preds['region_label'] = region_series
            for val, sub in preds.groupby('sex_label'):
                mae, mse, rmse, r2 = group_metrics(sub['true_charges'], sub['pred_charges'])
                results.append({'multiplier': mult, 'group_var': 'Sex', 'group_value': val, 'count': len(sub), 'mae': mae, 'mse': mse, 'rmse': rmse, 'r2': r2})
            for val, sub in preds.groupby('region_label'):
                mae, mse, rmse, r2 = group_metrics(sub['true_charges'], sub['pred_charges'])
                results.append({'multiplier': mult, 'group_var': 'Region', 'group_value': val, 'count': len(sub), 'mae': mae, 'mse': mse, 'rmse': rmse, 'r2': r2})
            for val, sub in preds.groupby('smoker_label'):
                mae, mse, rmse, r2 = group_metrics(sub['true_charges'], sub['pred_charges'])
                results.append({'multiplier': mult, 'group_var': 'Smoker', 'group_value': val, 'count': len(sub), 'mae': mae, 'mse': mse, 'rmse': rmse, 'r2': r2})
            if set(preds['smoker_label'].unique()) >= {'yes', 'no'}:
                s_yes = preds[preds['smoker_label'] == 'yes']
                s_no = preds[preds['smoker_label'] == 'no']
                mae_yes = mean_absolute_error(s_yes['true_charges'], s_yes['pred_charges'])
                mae_no = mean_absolute_error(s_no['true_charges'], s_no['pred_charges'])
                print(f"mult={mult}: MAE (smokers)={mae_yes:.2f}, MAE (non-smokers)={mae_no:.2f}, diff={mae_yes - mae_no:.2f}")
        else:
            kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            fold = 0
            for train_idx, test_idx in kf.split(X):
                fold += 1
                X_tr, X_val = X.iloc[train_idx], X.iloc[test_idx]
                y_tr, y_val = y.iloc[train_idx], y.iloc[test_idx]
                sw_tr, sw_val = sample_weights.iloc[train_idx], sample_weights.iloc[test_idx]
                rf = RandomForestRegressor(n_estimators=400, max_features=None, random_state=42, n_jobs=-1)
                rf.fit(X_tr, y_tr, sample_weight=sw_tr)
                y_pred = rf.predict(X_val)
                mae, mse, rmse, r2 = group_metrics(y_val, y_pred)
                results.append({'multiplier': mult, 'fold': fold, 'group_var': 'Overall', 'group_value': 'Overall', 'count': len(y_val), 'mae': mae, 'mse': mse, 'rmse': rmse, 'r2': r2})
                preds = X_val.copy()
                preds['true_charges'] = y_val.values
                preds['pred_charges'] = y_pred
                sex_series = derive_label_from_dummies(preds, 'sex')
                if sex_series.isnull().all():
                    sex_series = preds['sex'] if 'sex' in preds.columns else pd.Series(['unknown']*len(preds))
                smoker_series = preds['smoker_flag'].map({1: 'yes', 0: 'no'}) if 'smoker_flag' in preds.columns else derive_label_from_dummies(preds, 'smoker')
                if smoker_series.isnull().all():
                    smoker_series = preds['smoker'] if 'smoker' in preds.columns else pd.Series(['unknown']*len(preds))
                region_series = derive_label_from_dummies(preds, 'region')
                if region_series.isnull().all():
                    region_series = preds['region'] if 'region' in preds.columns else pd.Series(['unknown']*len(preds))
                preds['sex_label'] = sex_series
                preds['smoker_label'] = smoker_series
                preds['region_label'] = region_series
                for val, sub in preds.groupby('sex_label'):
                    mae, mse, rmse, r2 = group_metrics(sub['true_charges'], sub['pred_charges'])
                    results.append({'multiplier': mult, 'fold': fold, 'group_var': 'Sex', 'group_value': val, 'count': len(sub), 'mae': mae, 'mse': mse, 'rmse': rmse, 'r2': r2})
                for val, sub in preds.groupby('region_label'):
                    mae, mse, rmse, r2 = group_metrics(sub['true_charges'], sub['pred_charges'])
                    results.append({'multiplier': mult, 'fold': fold, 'group_var': 'Region', 'group_value': val, 'count': len(sub), 'mae': mae, 'mse': mse, 'rmse': rmse, 'r2': r2})
                for val, sub in preds.groupby('smoker_label'):
                    mae, mse, rmse, r2 = group_metrics(sub['true_charges'], sub['pred_charges'])
                    results.append({'multiplier': mult, 'fold': fold, 'group_var': 'Smoker', 'group_value': val, 'count': len(sub), 'mae': mae, 'mse': mse, 'rmse': rmse, 'r2': r2})
    out = pd.DataFrame(results)
    out.to_csv('fairness_reweight_results.csv', index=False)
    print('Saved: fairness_reweight_results.csv')
    return out


if __name__ == '__main__':
    df_results = run_reweight_experiment()
    print('\nSummary (first rows):')
    print(df_results.head(20).to_string(index=False))
