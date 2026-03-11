import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import roc_curve, auc

# Load data
data = pd.read_csv("UCI_Credit_Card.csv")

X = data.drop("default.payment.next.month", axis=1)
y = data["default.payment.next.month"]

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling for baseline
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------- BEFORE: Logistic Regression --------
lr_model = LogisticRegression()
lr_model.fit(X_train_scaled, y_train)
lr_probs = lr_model.predict_proba(X_test_scaled)[:,1]

fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_probs)
auc_lr = auc(fpr_lr, tpr_lr)

# -------- AFTER: XGBoost --------
xgb_model = XGBClassifier(eval_metric="logloss")
xgb_model.fit(X_train, y_train)
xgb_probs = xgb_model.predict_proba(X_test)[:,1]

fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_probs)
auc_xgb = auc(fpr_xgb, tpr_xgb)

# -------- Chart 1 & 2: ROC Curves --------
plt.plot(fpr_lr, tpr_lr, label="Logistic Regression")
plt.plot(fpr_xgb, tpr_xgb, label="XGBoost")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve: Before vs After XGBoost")
plt.legend()
plt.show()

# -------- Chart 3: Performance Difference --------
models = ["Logistic Regression", "XGBoost"]
scores = [auc_lr, auc_xgb]

plt.bar(models, scores)
plt.ylabel("ROC-AUC Score")
plt.title("Model Performance Comparison")
plt.show()

print("Baseline AUC:", auc_lr)
print("XGBoost AUC:", auc_xgb)
