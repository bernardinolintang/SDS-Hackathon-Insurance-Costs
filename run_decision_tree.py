import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.tree import DecisionTreeRegressor, plot_tree, export_text

# Load data
insurance = pd.read_csv("insurance.csv")

# One-hot encode categorical variables (keep all dummies)
insurance_enc = pd.get_dummies(insurance, drop_first=False)

# Features and target
X = insurance_enc.drop('charges', axis=1)
y = insurance_enc['charges']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Decision Tree
tree_model = DecisionTreeRegressor(max_depth=5, random_state=42)
tree_model.fit(X_train, y_train)

y_pred = tree_model.predict(X_test)

# Metrics
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"Decision Tree R^2: {r2:.4f}")
print(f"Decision Tree RMSE: {rmse:.4f}")

# Save metrics
metrics_df = pd.DataFrame([{'model': 'DecisionTree', 'r2': r2, 'rmse': rmse}])
metrics_df.to_csv('dt_metrics.csv', index=False)
print('Saved: dt_metrics.csv')

# Feature importances
fi = pd.Series(tree_model.feature_importances_, index=X.columns).sort_values(ascending=False)
fi.to_csv('dt_feature_importances.csv')
print('Saved: dt_feature_importances.csv')

# Plot and save the tree
plt.figure(figsize=(20, 10))
plot_tree(tree_model, feature_names=X.columns, filled=True, rounded=True, fontsize=10)
plt.tight_layout()
plt.savefig('decision_tree.png', dpi=300)
plt.close()
print('Saved: decision_tree.png')

# Export textual representation
text = export_text(tree_model, feature_names=list(X.columns))
with open('decision_tree_text.txt', 'w') as f:
    f.write(text)
print('Saved: decision_tree_text.txt')

# Optionally print top 10 features
print('\nTop feature importances:')
print(fi.head(10).to_string())
