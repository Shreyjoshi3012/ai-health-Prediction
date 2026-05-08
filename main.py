import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import pickle


# Define Column Names

columns = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak",
    "slope", "ca", "thal", "target"
]

# 2. Load Dataset

data = pd.read_csv("data\heart.csv", names=columns, na_values="?")

# Drop missing values
data = data.dropna()

# Convert target to binary (0 = No Disease, 1 = Disease)
data["target"] = data["target"].apply(lambda x: 1 if x > 0 else 0)

print("Dataset Loaded Successfully ✅")
print(data.head())


# Feature & Target Split

X = data.drop("target", axis=1)
y = data["target"]


# Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# 5. Feature Scaling
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# 6. Train Model
# -----------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# 7. Predictions
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# 8. Evaluation
# -----------------------------
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# 9. Save Model
# -----------------------------
pickle.dump(model, open("heart_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("\nModel and Scaler saved successfully 🎯")

# -----------------------------
# 10. Feature Importance (Visualization)
# -----------------------------
feature_importances = pd.Series(model.feature_importances_, index=X.columns)
feature_importances.sort_values().plot(kind='barh')
plt.title("Feature Importance")
plt.show()