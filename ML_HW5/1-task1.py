import numpy as np
import matplotlib.pyplot as plt

# 載入 input.data
data = np.loadtxt('/data/yutinghu/ML_HW5/data-2/input.data')
X_train = data[:, 0:1]  # 取第一欄，形狀為 (34, 1)
Y_train = data[:, 1]    # 取第二欄，形狀為 (34,)

# Rational Quadratic Kernel 定義
def rational_quadratic_kernel(x1, x2, alpha=1.0, length_scale=1.0):
    dists = np.sum((x1[:, None] - x2[None, :]) ** 2, axis=2) # 算平方距離
    return (1 + dists / (2 * alpha * length_scale ** 2)) ** (-alpha) 
# k(x, x') = (1 + (||x - x'||^2) / (2 * alpha * length_scale^2))^(-alpha)

# 計算 kernel matrix
def compute_kernel(X1, X2, alpha=1.0, length_scale=1.0):
    X1 = X1.reshape(-1, 1)
    X2 = X2.reshape(-1, 1)
    dists = np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=2)
    return (1 + dists / (2 * alpha * length_scale ** 2)) ** (-alpha)

# Gaussian Process Regression
def gaussian_process_regression(X_train, Y_train, X_test, alpha=1.0, length_scale=1.0, beta=5.0):
    K = compute_kernel(X_train, X_train, alpha, length_scale) # 計算訓練資料的 kernel 矩陣
    K_s = compute_kernel(X_train, X_test, alpha, length_scale) # 計算訓練資料與預測點之間的 kernel 矩陣
    K_ss = compute_kernel(X_test, X_test, alpha, length_scale) # 計算預測點之間的 kernel 矩陣
    K_inv = np.linalg.inv(K + (1 / beta) * np.eye(len(K))) # 加上觀測誤差項 β^-1 * I，再做矩陣反轉
    
    mu_s = K_s.T @ K_inv @ Y_train
    cov_s = K_ss - K_s.T @ K_inv @ K_s
    # 預測平均值（μ）與共變異數矩陣（Σ）

    return mu_s, cov_s

# 預測區間 [-60, 60]等距取 500 個點
X_test = np.linspace(-60, 60, 500).reshape(-1, 1)
# 使用指定的超參數進行高斯過程回歸
mu_s, cov_s = gaussian_process_regression(X_train, Y_train, X_test, alpha=1.0, length_scale=10.0, beta=5.0)
# 抽出對角線標準差，用來畫 95% 信賴區間
std_s = np.sqrt(np.diag(cov_s))

save_path = "/data/yutinghu/ML_HW5/Gaussian_Process_Result.png"

# 繪圖
plt.figure(figsize=(10, 6))
plt.plot(X_train, Y_train, 'ko', label='Training Data')
plt.plot(X_test, mu_s, 'b-', label='Predicted Mean')
# 填滿 95% 信賴區間
plt.fill_between(X_test.ravel(), mu_s - 1.96 * std_s, mu_s + 1.96 * std_s, alpha=0.3, label='95% Confidence Interval')
plt.xlabel("X")
plt.ylabel("f(X)")
plt.title("Gaussian Process Regression with Rational Quadratic Kernel")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(save_path)
save_path