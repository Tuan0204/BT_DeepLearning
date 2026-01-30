import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

# Load dataset from CSV
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'Student_Performance.csv')
df = pd.read_csv(csv_path)

print("=== THÔNG TIN DATASET ===")
print(f"Dataset shape: {df.shape}")
print(f"\nCác cột:")
print(df.columns.tolist())
print(f"\nMẫu dữ liệu:")
print(df.head())

# Xử lý cột categorical "Extracurricular Activities" (Yes/No -> 1/0)
le = LabelEncoder()
df['Extracurricular Activities'] = le.fit_transform(df['Extracurricular Activities'])

# SỬ DỤNG TẤT CẢ CÁC FEATURES
feature_columns = ['Hours Studied', 'Previous Scores', 'Extracurricular Activities', 
                   'Sleep Hours', 'Sample Question Papers Practiced']
X = df[feature_columns].values
y = df['Performance Index'].values.reshape(-1, 1)

print(f"\n=== THỐNG KÊ DỮ LIỆU (TRƯỚC CHUẨN HÓA) ===")
print(f"Số lượng mẫu: {len(df)}")
print(f"Số features: {len(feature_columns)}")
for col in feature_columns:
    print(f"{col}: {df[col].min():.2f} - {df[col].max():.2f}")
print(f"Performance Index: {y.min():.2f} - {y.max():.2f}\n")

# CHUẨN HÓA DỮ LIỆU
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

print(f"=== SAU CHUẨN HÓA ===")
print(f"X range: {X_scaled.min():.2f} - {X_scaled.max():.2f}")
print(f"y range: {y_scaled.min():.2f} - {y_scaled.max():.2f}\n")

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

print("=== THÔNG TIN MÔ HÌNH (NORMALIZED) ===")
print(f"Intercept (b): {model.intercept_[0]:.4f}")
print("Coefficients (w - normalized):")
for i, col in enumerate(feature_columns):
    print(f"  {col}: {model.coef_[0][i]:.4f}")

# Make predictions
y_pred = model.predict(X_test)

# CHUYỂN VỀ SCALE GỐC ĐỂ ĐÁNH GIÁ
y_pred_original = scaler_y.inverse_transform(y_pred)
y_test_original = scaler_y.inverse_transform(y_test)

# Evaluate the model
r2 = r2_score(y_test_original, y_pred_original)
rmse = np.sqrt(mean_squared_error(y_test_original, y_pred_original))
mae = mean_absolute_error(y_test_original, y_pred_original)

print("\n=== KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH === ")
print(f"R² Score: {r2:.4f} (Càng gần 1 càng tốt)")
print(f"RMSE (original scale): {rmse:.4f}")
print(f"MAE (original scale): {mae:.4f}")

# Visualize results
fig = plt.figure(figsize=(16, 5))

# Subplot 1: Actual vs Predicted (SCALE GỐC)
plt.subplot(1, 3, 1)
plt.scatter(y_test_original, y_pred_original, alpha=0.4, s=30, color='blue')
plt.plot([y_test_original.min(), y_test_original.max()], 
         [y_test_original.min(), y_test_original.max()], 
         'r--', linewidth=2, label='Perfect prediction')
plt.xlabel('Actual Performance Index')
plt.ylabel('Predicted Performance Index')
plt.title(f'Actual vs Predicted (R²={r2:.4f})')
plt.legend()
plt.grid(True, alpha=0.3)

# Subplot 2: Residuals (Errors) - SCALE GỐC
plt.subplot(1, 3, 2)
residuals = y_test_original - y_pred_original
plt.scatter(y_pred_original, residuals, alpha=0.4, s=30, color='green')
plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
plt.xlabel('Predicted Performance Index')
plt.ylabel('Residuals (Errors)')
plt.title('Residual Plot')
plt.grid(True, alpha=0.3)

# Subplot 3: Feature Importance (Coefficients - NORMALIZED)
plt.subplot(1, 3, 3)
coefficients = model.coef_[0]
feature_names = [col.replace(' ', '\n') for col in feature_columns]
colors = ['green' if c > 0 else 'red' for c in coefficients]
plt.barh(feature_names, coefficients, color=colors, alpha=0.7)
plt.xlabel('Coefficient Value (normalized)')
plt.title('Feature Importance (Normalized)')
plt.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.show()

# Make predictions on new values
print("\n=== DỰ ĐOÁN MẪU MỚI ===")
new_samples = np.array([
    [5, 80, 1, 7, 5],   # 5h học, điểm cũ 80, có hoạt động, 7h ngủ, 5 đề
    [8, 90, 1, 8, 7],   # 8h học, điểm cũ 90, có hoạt động, 8h ngủ, 7 đề
    [3, 50, 0, 5, 2],   # 3h học, điểm cũ 50, không hoạt động, 5h ngủ, 2 đề
])

# CHUẨN HÓA DỮ LIỆU MỚI
new_samples_scaled = scaler_X.transform(new_samples)
predictions_scaled = model.predict(new_samples_scaled)
# CHUYỂN VỀ SCALE GỐC
predictions = scaler_y.inverse_transform(predictions_scaled)

sample_descriptions = [
    "Học sinh trung bình (5h, điểm cũ 80, có hoạt động)",
    "Học sinh giỏi (8h, điểm cũ 90, có hoạt động)",
    "Học sinh yếu (3h, điểm cũ 50, không hoạt động)"
]

for desc, sample, pred in zip(sample_descriptions, new_samples, predictions):
    print(f"\n{desc}")
    print(f"  Input: Hours={sample[0]}, PrevScore={sample[1]}, Extra={sample[2]}, "
          f"Sleep={sample[3]}, Papers={sample[4]}")
    print(f"  → Dự đoán Performance Index: {pred[0]:.2f}")