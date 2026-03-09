import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

# 載入 input.data
data = np.loadtxt('/data/yutinghu/ML_HW5/data-2/input.data')
X_train = data[:, 0:1]
Y_train = data[:, 1]

# Rational Quadratic Kernel 定義
def compute_kernel(X1, X2, alpha=1.0, length_scale=1.0):
    X1 = X1.reshape(-1, 1)
    X2 = X2.reshape(-1, 1)
    dists = np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=2)
    return (1 + dists / (2 * alpha * length_scale ** 2)) ** (-alpha)

# Gaussian Process Regression
def gaussian_process_regression(X_train, Y_train, X_test, alpha=1.0, length_scale=1.0, beta=5.0):
    K = compute_kernel(X_train, X_train, alpha, length_scale)
    K_s = compute_kernel(X_train, X_test, alpha, length_scale)
    K_ss = compute_kernel(X_test, X_test, alpha, length_scale)
    K_inv = np.linalg.inv(K + (1 / beta) * np.eye(len(K)))
    mu_s = K_s.T @ K_inv @ Y_train
    cov_s = K_ss - K_s.T @ K_inv @ K_s
    return mu_s, cov_s

# 定義 negative log marginal likelihood
def negative_log_marginal_likelihood(params, X_train, Y_train, beta=5.0):
    alpha, length_scale = np.exp(params) # 用 exp 保證參數為正
    K = compute_kernel(X_train, X_train, alpha, length_scale)
    K += (1 / beta) * np.eye(len(K))# 加上 noise term
    #原本是：K=K(X,X) 後來：K=K(X,X)+(1/bata)*I
    try:
        L = np.linalg.cholesky(K)#Cholesky decomposition #K=L*L^T
        inv_L = np.linalg.inv(L)
        inv_K = inv_L.T @ inv_L
    except np.linalg.LinAlgError:
        return np.inf# 如果矩陣不可逆就傳回無窮大（避免當作最小值）
    # 負對數邊際似然（NLL）的計算式
    # NLL = (1/2 * Y^T * K^(-1) * Y) + (1/2 * log|K|) + (n/2 * log(2*pi))
    nll = 0.5 * Y_train.T @ inv_K @ Y_train + np.sum(np.log(np.diag(L))) + 0.5 * len(X_train) * np.log(2 * np.pi)
    return nll

# 最佳化參數
init_params = np.log([1.0, 1.0])# 初始化參數（log scale）
# 使用 L-BFGS-B 方法進行最佳化
res = minimize(
    negative_log_marginal_likelihood,
    init_params, #初始猜測（對 log(α), log(ℓ)）
    args=(X_train, Y_train),
    method='L-BFGS-B',
    bounds=[(np.log(1e-3), np.log(1e3)), (np.log(1e-3), np.log(1e3))]# 限定α, ℓ 搜尋範圍
)
# 將最佳化結果還原成原始比例
opt_alpha, opt_length_scale = np.exp(res.x)

# 預測與繪圖
X_test = np.linspace(-60, 60, 500).reshape(-1, 1)
mu_opt, cov_opt = gaussian_process_regression(X_train, Y_train, X_test, alpha=opt_alpha, length_scale=opt_length_scale, beta=5.0)
std_opt = np.sqrt(np.diag(cov_opt))

# 儲存圖片
opt_save_path = "/data/yutinghu/ML_HW5/Gaussian_Process_Optimized_Result.png"
plt.figure(figsize=(10, 6))
plt.plot(X_train, Y_train, 'ko', label='Training Data')
plt.plot(X_test, mu_opt, 'g-', label='Optimized Mean')
plt.fill_between(X_test.ravel(), mu_opt - 1.96 * std_opt, mu_opt + 1.96 * std_opt, alpha=0.3, color='green', label='95% Confidence Interval')
plt.xlabel("X")
plt.ylabel("f(X)")
plt.title("Gaussian Process with Optimized Kernel Params")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(opt_save_path)

opt_save_path, opt_alpha, opt_length_scale
# 顯示結果
print("Best alpha:", opt_alpha)
print("Best length scale:", opt_length_scale)
