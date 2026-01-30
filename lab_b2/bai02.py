# Code hoàn chỉnh: Hồi quy tuyến tính với PyTorch

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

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
csv_path = os.path.join(script_dir, 'Salary_dataset.csv')
df = pd.read_csv(csv_path)

# Sử dụng YearsExperience làm X và Salary làm y
X_data = df[['YearsExperience']].values.astype(np.float32)
y_data = df[['Salary']].values.astype(np.float32)

print(f"Dataset shape: {df.shape}")
print(f"X range (trước chuẩn hóa): {X_data.min():.2f} - {X_data.max():.2f} years")
print(f"Y range (trước chuẩn hóa): {y_data.min():.2f} - {y_data.max():.2f} $\n")

# CHUẨN HÓA DỮ LIỆU (StandardScaler)
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X_data)
y_scaled = scaler_y.fit_transform(y_data)

print(f"X range (sau chuẩn hóa): {X_scaled.min():.2f} - {X_scaled.max():.2f}")
print(f"Y range (sau chuẩn hóa): {y_scaled.min():.2f} - {y_scaled.max():.2f}\n")

# Split data into training and test sets (80% train, 20% test)
from sklearn.model_selection import train_test_split
X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42
)

# Convert to PyTorch tensors
X_train = torch.from_numpy(X_train_np.astype(np.float32))
y_train = torch.from_numpy(y_train_np.astype(np.float32))
X_test = torch.from_numpy(X_test_np.astype(np.float32))
y_test = torch.from_numpy(y_test_np.astype(np.float32))

# === BƯỚC 3: KHỞI TẠO MÔ HÌNH VÀ CÔNG CỤ ===
model = LinearRegressionModel(input_dim=1, output_dim=1)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)  # Learning rate thấp hơn

# === BƯỚC 4: HUẤN LUYỆN MÔ HÌNH ===
num_epochs = 2000
losses = []

for epoch in range(num_epochs):
    # Forward pass
    y_pred = model(X_train)
    loss = criterion(y_pred, y_train)
    losses.append(loss.item())

    # Backward pass và optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # In thông tin mỗi 200 epochs
    if (epoch + 1) % 200 == 0:
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')

# === BƯỚC 5: ĐÁNH GIÁ MÔ HÌNH ===
model.eval()  # Chuyển sang chế độ evaluation
with torch.no_grad():  # Tắt gradient computation
    y_pred_test = model(X_test)
    test_loss = criterion(y_pred_test, y_test)

# Tính R² score
ss_res = torch.sum((y_test - y_pred_test) ** 2)
ss_tot = torch.sum((y_test - torch.mean(y_test)) ** 2)
r2_score = 1 - ss_res / ss_tot

# CHUYỂN DỰ ĐOÁN VỀ SCALE GỐC
y_pred_test_original = scaler_y.inverse_transform(y_pred_test.numpy())
y_test_original = scaler_y.inverse_transform(y_test.numpy())

# Tính RMSE và MAE trên scale gốc
rmse = np.sqrt(np.mean((y_test_original - y_pred_test_original) ** 2))
mae = np.mean(np.abs(y_test_original - y_pred_test_original))

print("\n=== KẾT QUẢ ===")
print(f"Test Loss (MSE - normalized): {test_loss.item():.4f}")
print(f"RMSE (original scale): ${rmse:.2f}")
print(f"MAE (original scale): ${mae:.2f}")
print(f"R² Score: {r2_score.item():.4f}")
print(f"Learned w (coefficient - normalized): {model.linear.weight.item():.4f}")
print(f"Learned b (intercept - normalized): {model.linear.bias.item():.4f}")

# === BƯỚC 6: TRỰC QUAN HÓA ===
plt.figure(figsize=(15, 5))

# Subplot 1: Loss curve
plt.subplot(1, 3, 1)
plt.plot(losses)
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Training Loss qua các Epochs')
plt.grid(True, alpha=0.3)

# Subplot 2: Training data và đường hồi quy (SCALE GỐC)
plt.subplot(1, 3, 2)
# Chuyển về scale gốc để hiển thị
X_train_original = scaler_X.inverse_transform(X_train.numpy())
y_train_original = scaler_y.inverse_transform(y_train.numpy())
X_test_original = scaler_X.inverse_transform(X_test.numpy())

plt.scatter(X_train_original, y_train_original, alpha=0.6, s=80, label='Training data')
plt.scatter(X_test_original, y_test_original, color='green', alpha=0.6, s=80, label='Test data')

# Vẽ đường hồi quy
X_range = torch.linspace(X_train.min(), X_train.max(), 100).reshape(-1, 1)
with torch.no_grad():
    y_range = model(X_range)
X_range_original = scaler_X.inverse_transform(X_range.numpy())
y_range_original = scaler_y.inverse_transform(y_range.numpy())

plt.plot(X_range_original, y_range_original, 'r-', linewidth=2, label='Regression line')
plt.xlabel('Years of Experience')
plt.ylabel('Salary ($)')
plt.title('Mô hình hồi quy tuyến tính - PyTorch')
plt.legend()
plt.grid(True, alpha=0.3)

# Subplot 3: Actual vs Predicted (SCALE GỐC)
plt.subplot(1, 3, 3)
plt.scatter(y_test_original, y_pred_test_original, alpha=0.6, s=80)
plt.plot([y_test_original.min(), y_test_original.max()],
         [y_test_original.min(), y_test_original.max()],
         'r--', linewidth=2, label='Perfect prediction')

plt.xlabel('Actual Salary ($)')
plt.ylabel('Predicted Salary ($)')
plt.title('Actual vs Predicted (Test Set)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Dự đoán cho các giá trị mới
print("\n=== Dự đoán lương cho số năm kinh nghiệm mới ===")
new_years = np.array([[2.0], [5.0], [8.0], [12.0]])
new_years_scaled = scaler_X.transform(new_years)
new_years_tensor = torch.from_numpy(new_years_scaled.astype(np.float32))

with torch.no_grad():
    predictions_scaled = model(new_years_tensor)
    predictions = scaler_y.inverse_transform(predictions_scaled.numpy())
    for years, pred in zip(new_years, predictions):
        print(f"{years[0]:.0f} năm kinh nghiệm => Dự đoán lương: ${pred[0]:,.2f}")