import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("/Users/shrutimishra/Downloads/multil_salary_pred - Sheet1.csv")

print("Dataset Preview:")
print(df.head())

# Features and target
X = df[["Experience_years", "Education_Level", "Skills_Count", "Performance_Rating"]]
y = df["Salary_lpa"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("\nActual vs Predicted:")
for actual, pred in zip(y_test, y_pred):
    print(f"Actual: {actual:.2f}, Predicted: {pred:.2f}")

# Metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMean Absolute Error:", mae)
print("R2 Score:", r2)

# Predict salary for new employee
new_employee = pd.DataFrame({
    "Experience_years": [6],
    "Education_Level": [2],
    "Skills_Count": [7],
    "Performance_Rating": [4]
})

predicted_salary = model.predict(new_employee)
print(f"\nPredicted Salary (LPA): {predicted_salary[0]:.2f}")