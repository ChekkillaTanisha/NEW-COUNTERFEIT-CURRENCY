import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

X = np.load("X.npy")
y = np.load("y.npy")

print("Training samples:", len(X))

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    random_state=42
)

model.fit(X, y)

joblib.dump(model, "currency_model.pkl")

print("Model trained successfully ✔")