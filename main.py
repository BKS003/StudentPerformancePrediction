import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ======================================
# Load Dataset
# ======================================
df = pd.read_csv("dataset/student_data.csv")

print("\nFirst 5 rows of dataset:\n")
print(df.head())

# ======================================
# Features and Target
# ======================================
X = df[
    [
        "Hours_Studied",
        "Attendance",
        "Previous_Score",
        "Sleep_Hours",
        "Extracurricular"
    ]
]

y = df["Final_Score"]

# ======================================
# Split Dataset
# ======================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ======================================
# Models
# ======================================
linear_model = LinearRegression()

decision_tree = DecisionTreeRegressor(
    random_state=42
)

random_forest = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

# ======================================
# Train Models
# ======================================
linear_model.fit(X_train, y_train)

decision_tree.fit(X_train, y_train)

random_forest.fit(X_train, y_train)

# ======================================
# Predictions
# ======================================
linear_pred = linear_model.predict(X_test)

tree_pred = decision_tree.predict(X_test)

forest_pred = random_forest.predict(X_test)

# ======================================
# Scores
# ======================================
linear_r2 = r2_score(y_test, linear_pred)
tree_r2 = r2_score(y_test, tree_pred)
forest_r2 = r2_score(y_test, forest_pred)

linear_mae = mean_absolute_error(y_test, linear_pred)
tree_mae = mean_absolute_error(y_test, tree_pred)
forest_mae = mean_absolute_error(y_test, forest_pred)

# ======================================
# Performance Report
# ======================================
print("\n===== MODEL PERFORMANCE =====")

print("\nLinear Regression")
print("R² Score :", round(linear_r2,4))
print("MAE      :", round(linear_mae,4))

print("\nDecision Tree")
print("R² Score :", round(tree_r2,4))
print("MAE      :", round(tree_mae,4))

print("\nRandom Forest")
print("R² Score :", round(forest_r2,4))
print("MAE      :", round(forest_mae,4))

# ======================================
# Save Best Model
# ======================================
joblib.dump(
    random_forest,
    "models/student_model.pkl"
)

print("\nRandom Forest model saved successfully!")

# ======================================
# Example Prediction
# ======================================
sample_student = [[7,90,85,8,1]]

prediction = random_forest.predict(
    sample_student
)

print(
    "\nPredicted Score for sample student :",
    round(prediction[0],2)
)

# ======================================
# Model Comparison Graph
# ======================================
models = [
    "Linear Regression",
    "Decision Tree",
    "Random Forest"
]

scores = [
    linear_r2,
    tree_r2,
    forest_r2
]

plt.figure(figsize=(8,5))

bars = plt.bar(
    models,
    scores
)

plt.ylabel("R² Score")

plt.title(
    "Comparison of Machine Learning Models"
)

plt.ylim(0,1)

plt.show()

# ======================================
# Feature Importance Graph
# ======================================
importance = random_forest.feature_importances_

feature_names = [
    "Hours Studied",
    "Attendance",
    "Previous Score",
    "Sleep Hours",
    "Extracurricular"
]

plt.figure(figsize=(8,5))

plt.barh(
    feature_names,
    importance
)

plt.xlabel("Importance")

plt.title(
    "Feature Importance in Random Forest"
)

plt.show()