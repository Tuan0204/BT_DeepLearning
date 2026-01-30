# Code hoàn chỉnh: Hồi quy tuyến tính đa biến với PyTorch

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# === BƯỚC 1: ĐỊNH NGHĨA MÔ HÌNH ===
class LinearRegressionModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LinearRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)

# === BƯỚC 2: TẠO DỮ LIỆU ===
# Load dataset from CSV
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, 'Student_Performance.csv')
df = pd.read_csv(csv_path)

print("=== THÔNG TIN DATASET ===")
print(f"Dataset shape: {df.shape}")
print(f"Số lượng mẫu: {len(df)}\n")

# Xử lý cột categorical
le = LabelEncoder()
df['Extracurricular Activities'] = le.fit_transform(df['Extracurricular Activities'])

# SỬ DỤNG TẤT CẢ CÁC FEATURES
feature_columns = ['Hours Studied', 'Previous Scores', 'Extracurricular Activities', 
                   'Sleep Hours', 'Sample Question Papers Practiced']
X_data = df[feature_columns].values.astype(np.float32)
y_data = df['Performance Index'].values.astype(np.float32).reshape(-1, 1)

print(f"Số features: {X_data.shape[1]}")
print("Features:", feature_columns)
print(f"\nX shape: {X_data.shape}")
print(f"y shape: {y_data.shape}\n")

# CHUẨN HÓA DỮ LIỆU
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X_data)
y_scaled = scaler_y.fit_transform(y_data)

# Split data
X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42
)

# Convert to PyTorch tensors
X_train = torch.from_numpy(X_train_np.astype(np.float32))
y_train = torch.from_numpy(y_train_np.astype(np.float32))
X_test = torch.from_numpy(X_test_np.astype(np.float32))
y_test = torch.from_numpy(y_test_np.astype(np.float32))

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples\n")

# === BƯỚC 3: KHỞI TẠO MÔ HÌNH VÀ CÔNG CỤ ===
input_dim = X_train.shape[1]  # 5 features
model = LinearRegressionModel(input_dim=input_dim, output_dim=1)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# === BƯỚC 4: HUẤN LUYỆN MÔ HÌNH ===
num_epochs = 2000
losses = []

print("=== BẮT ĐẦU HUẤN LUYỆN ===")
for epoch in range(num_epochs):
    model.train()
    y_pred = model(X_train)
    loss = criterion(y_pred, y_train)
    losses.append(loss.item())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# === BƯỚC 5: ĐÁNH GIÁ MÔ HÌNH ===
model.eval()
with torch.no_grad():
    y_pred_test = model(X_test)
    test_loss = criterion(y_pred_test, y_test)

# Tính R² score
ss_res = torch.sum((y_test - y_pred_test) ** 2)
ss_tot = torch.sum((y_test - torch.mean(y_test)) ** 2)
r2_score = 1 - ss_res / ss_tot

# CHUYỂN VỀ SCALE GỐC
y_pred_test_original = scaler_y.inverse_transform(y_pred_test.numpy())
y_test_original = scaler_y.inverse_transform(y_test.numpy())

# Metrics
rmse = np.sqrt(np.mean((y_test_original - y_pred_test_original) ** 2))
mae = np.mean(np.abs(y_test_original - y_pred_test_original))

print("\n=== KẾT QUẢ ===")
print(f"Test Loss (MSE - normalized): {test_loss.item():.4f}")
print(f"RMSE (original scale): {rmse:.4f}")
print(f"MAE (original scale): {mae:.4f}")
print(f"R² Score: {r2_score.item():.4f}")

print("\n=== THÔNG TIN MÔ HÌNH ===")
print(f"Bias (b): {model.linear.bias.item():.4f}")
print("Weights (w):")
weights = model.linear.weight.detach().numpy()[0]
for i, (col, w) in enumerate(zip(feature_columns, weights)):
    print(f"  {col}: {w:.4f}")

# === BƯỚC 6: TRỰC QUAN HÓA ===
plt.figure(figsize=(16, 5))

# Subplot 1: Loss curve
plt.subplot(1, 3, 1)
plt.plot(losses)
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Training Loss qua các Epochs')
plt.grid(True, alpha=0.3)

# Subplot 2: Actual vs Predicted
plt.subplot(1, 3, 2)
plt.scatter(y_test_original, y_pred_test_original, alpha=0.4, s=30)
plt.plot([y_test_original.min(), y_test_original.max()],
         [y_test_original.min(), y_test_original.max()],
         'r--', linewidth=2, label='Perfect prediction')
plt.xlabel('Actual Performance Index')
plt.ylabel('Predicted Performance Index')
plt.title(f'Actual vs Predicted (R²={r2_score.item():.4f})')
plt.legend()
plt.grid(True, alpha=0.3)

# Subplot 3: Feature Importance
plt.subplot(1, 3, 3)
feature_names = [col.replace(' ', '\n') for col in feature_columns]
colors = ['green' if w > 0 else 'red' for w in weights]
plt.barh(feature_names, weights, color=colors, alpha=0.7)
plt.xlabel('Weight Value (normalized)')
plt.title('Feature Importance (Weights)')
plt.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.show()

# === DỰ ĐOÁN MẪU MỚI ===
print("\n=== DỰ ĐOÁN MẪU MỚI ===")
new_samples = np.array([
    [5, 80, 1, 7, 5],   # Trung bình
    [8, 90, 1, 8, 7],   # Giỏi
    [3, 50, 0, 5, 2],   # Yếu
], dtype=np.float32)

new_samples_scaled = scaler_X.transform(new_samples)
new_samples_tensor = torch.from_numpy(new_samples_scaled.astype(np.float32))

with torch.no_grad():
    predictions_scaled = model(new_samples_tensor)
    predictions = scaler_y.inverse_transform(predictions_scaled.numpy())

sample_descriptions = [
    "Học sinh trung bình",
    "Học sinh giỏi",
    "Học sinh yếu"
]

for desc, sample, pred in zip(sample_descriptions, new_samples, predictions):
    print(f"\n{desc}")
    print(f"  Hours={sample[0]:.0f}, PrevScore={sample[1]:.0f}, Extra={sample[2]:.0f}, "
          f"Sleep={sample[3]:.0f}, Papers={sample[4]:.0f}")
    print(f"  → Dự đoán Performance Index: {pred[0]:.2f}")