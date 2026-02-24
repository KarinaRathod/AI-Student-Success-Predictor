import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Load data
df = pd.read_csv("student_data.csv")

# Encode categorical features
le_gender = LabelEncoder()
le_major = LabelEncoder()

df["Gender"] = le_gender.fit_transform(df["Gender"])
df["Major"] = le_major.fit_transform(df["Major"])

X = df.drop(["Student_ID", "Final_CGPA"], axis=1)
y = df["Final_CGPA"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Compare models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor()
}

best_model = None
best_score = -1

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    score = r2_score(y_test, preds)
    print(f"{name} R2 Score: {score:.3f}")

    if score > best_score:
        best_score = score
        best_model = model

# Save model and encoders
joblib.dump(best_model, "model.pkl")
joblib.dump(le_gender, "le_gender.pkl")
joblib.dump(le_major, "le_major.pkl")

print("Best model saved successfully!")