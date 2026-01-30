import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import os
# Load dataset from CSV
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'test.csv')
df = pd.read_csv(csv_path)
X = df[['x']].values
y = df[['y']].values

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

print(f"Intercept: {model.intercept_[0]:.4f}")
print(f"Coefficient: {model.coef_[0][0]:.4f}")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)

print("\n===Ket quả đánh giá mô hình=== ")
print(f"R2 Score: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")

# Visualize results
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(X_train, y_train, color='blue', label='Tap huan luyen', alpha=0.6)
plt.scatter(X_test, y_test, color='green', label='Tap kiem tra', alpha=0.6)
plt.plot(X_test, y_pred, color='red', linewidth=2, label='Duong hoi quy')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Linear Regression Fit')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred, color='green', alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2, label='Du doan hoan hao')
plt.xlabel('Gia tri thuc')
plt.ylabel('Gia tri du doan')
plt.title('Actual vs Predicted')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Make predictions on new values
new_X = np.array([[10], [50], [100]])
predictions = model.predict(new_X)
print("\n===Du doan gia tri moi=== ")
for x_val, pred in zip(new_X, predictions):
    print(f"X: {x_val[0]:.2f} => Predicted y: {pred[0]:.4f}")