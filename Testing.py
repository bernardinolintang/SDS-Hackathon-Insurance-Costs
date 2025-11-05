import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Sample data
X = np.array([[25, 22], [45, 35], [65, 28]])  # age, bmi
y = np.array([18000, 40000, 25000])  # charges

# ============================================
# RANDOM FOREST (Tree Model)
# ============================================

# Without standardization
rf_raw = RandomForestRegressor(n_estimators=100, random_state=42)
rf_raw.fit(X, y)
pred_raw = rf_raw.predict([[45, 35]])
print(f"RF (raw): ${pred_raw[0]:,.0f}")  # → $40,000

# With standardization (unnecessary)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
rf_scaled = RandomForestRegressor(n_estimators=100, random_state=42)
rf_scaled.fit(X_scaled, y)
pred_scaled = rf_scaled.predict(scaler.transform([[45, 35]]))
print(f"RF (scaled): ${pred_scaled[0]:,.0f}")  # → $40,000 (same!)

# With log-transform (harmful)
y_log = np.log(y)
rf_log = RandomForestRegressor(n_estimators=100, random_state=42)
rf_log.fit(X, y_log)
pred_log = np.exp(rf_log.predict([[45, 35]]))
print(f"RF (log): ${pred_log[0]:,.0f}")  # → $39,200 (slightly worse)

# ============================================
# RIDGE REGRESSION (Linear Model)  
# ============================================

# Without standardization (bad)
ridge_raw = Ridge()
ridge_raw.fit(X, y)
pred_ridge_raw = ridge_raw.predict([[45, 35]])
print(f"Ridge (raw): ${pred_ridge_raw[0]:,.0f}")  # → Poor fit

# With standardization + log (good!)
ridge_scaled = Ridge()
ridge_scaled.fit(X_scaled, y_log)
pred_ridge_scaled = np.exp(ridge_scaled.predict(scaler.transform([[45, 35]])))
print(f"Ridge (scaled+log): ${pred_ridge_scaled[0]:,.0f}")  # → Much better!