# =========================================
# MULTI-OUTPUT RF (COMBINED BAR GRAPHS)
# =========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ----------------------------------------
# 1. Load Dataset
# ----------------------------------------
df = pd.read_csv("material_dataset_100rows.csv")

# ----------------------------------------
# 2. Split Inputs and Outputs
# ----------------------------------------
X = df.iloc[:, :30]
y = df.iloc[:, 30:]

target_cols = y.columns

# ----------------------------------------
# 3. Train-Test Split
# ----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------------
# 4. Train Model
# ----------------------------------------
model = RandomForestRegressor(n_estimators=300, random_state=42)
model.fit(X_train, y_train)

# ----------------------------------------
# 5. Predictions
# ----------------------------------------
y_pred = model.predict(X_test)

# ----------------------------------------
# 6. Compute Metrics for Each Output
# ----------------------------------------
mae_list = []
r2_list = []

for i, col in enumerate(target_cols):
    mae = mean_absolute_error(y_test[col], y_pred[:, i])
    r2 = r2_score(y_test[col], y_pred[:, i])
    
    mae_list.append(mae)
    r2_list.append(r2)

# ----------------------------------------
# 7. GRAPH 1: Actual vs Predicted (R2 Scores)
# ----------------------------------------
plt.figure()
plt.bar(target_cols, r2_list)
plt.xticks(rotation=45)
plt.xlabel("Material Properties")
plt.ylabel("R2 Score")
plt.title("Model Accuracy (Actual vs Predicted for 10 Outputs)")
plt.show()

# ----------------------------------------
# 8. GRAPH 2: Error Comparison (MAE)
# ----------------------------------------
plt.figure()
plt.bar(target_cols, mae_list)
plt.xticks(rotation=45)
plt.xlabel("Material Properties")
plt.ylabel("MAE")
plt.title("Prediction Error (All 10 Outputs)")
plt.show()

# ----------------------------------------
# 9. GRAPH 3: Feature Importance
# ----------------------------------------
importances = model.feature_importances_

plt.figure()
plt.barh(X.columns, importances)
plt.xlabel("Importance")
plt.title("Feature Importance")
plt.show()