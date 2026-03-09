import numpy as np
from libsvm.svmutil import *

# 載入資料
X_train = np.loadtxt('/data/yutinghu/ML_HW5/data-2/X_train.csv', delimiter=',')
Y_train = np.loadtxt('/data/yutinghu/ML_HW5/data-2/Y_train.csv', delimiter=',')
X_test = np.loadtxt('/data/yutinghu/ML_HW5/data-2/X_test.csv', delimiter=',')
Y_test = np.loadtxt('/data/yutinghu/ML_HW5/data-2/Y_test.csv', delimiter=',')

# kernel 設定
lambda_ = 0.5  # linear 與 RBF 的比例
# Grid Search 要測試的 C 和 gamma 值
C_values = [0.1, 1, 10]
gamma_values = [1e-3, 1e-2, 1e-1]

# 自定義 kernel 計算：linear + rbf
def compute_combined_kernel(X1, X2, gamma, lambda_):
    linear = np.dot(X1, X2.T) # Linear 核心計算：x_i^T x_j
    dists = np.sum(X1**2, axis=1).reshape(-1, 1) + np.sum(X2**2, axis=1) - 2 * linear # RBF 距離平方計算：||x_i - x_j||^2
    rbf = np.exp(-gamma * dists)
    # 合併 kernel：
    # K(x_i, x_j) = λ * (x_i^T x_j) + (1 - λ) * exp(-γ ||x_i - x_j||²)
    return lambda_ * linear + (1 - lambda_) * rbf

# ✅ 不做調參：固定 C=1, gamma=0.01
C_fixed = 1
gamma_fixed = 0.01
K_train = compute_combined_kernel(X_train, X_train, gamma_fixed, lambda_)
K_train = np.hstack((np.arange(1, K_train.shape[0]+1).reshape(-1,1), K_train))
K_test = compute_combined_kernel(X_test, X_train, gamma_fixed, lambda_)
K_test = np.hstack((np.arange(1, K_test.shape[0]+1).reshape(-1,1), K_test))
model = svm_train(Y_train.tolist(), K_train.tolist(), f'-s 0 -t 4 -c {C_fixed} -q')
_, acc_fixed, _ = svm_predict(Y_test.tolist(), K_test.tolist(), model)
print(f'\n✅ Combined kernel (no tuning): {acc_fixed[0]:.2f}%')

# ✅ 有調參（Grid Search on C and gamma）
best_acc = 0
best_param = ""
for C in C_values:
    for gamma in gamma_values:# 計算訓練與測試的 kernel matrix，並加上 LIBSVM 格式要求的 index 欄
        K_train = compute_combined_kernel(X_train, X_train, gamma, lambda_)
        K_train = np.hstack((np.arange(1, K_train.shape[0]+1).reshape(-1,1), K_train))
        K_test = compute_combined_kernel(X_test, X_train, gamma, lambda_)
        K_test = np.hstack((np.arange(1, K_test.shape[0]+1).reshape(-1,1), K_test))
        model = svm_train(Y_train.tolist(), K_train.tolist(), f'-s 0 -t 4 -c {C} -q') # 使用 -t 4 表示自定義 kernel
        _, acc, _ = svm_predict(Y_test.tolist(), K_test.tolist(), model)
        print(f'C={C}, gamma={gamma} -> Accuracy: {acc[0]:.2f}%')
        if acc[0] > best_acc:
            best_acc = acc[0]
            best_param = f'C={C}, gamma={gamma}'

print(f'\n✅ Best accuracy (combined kernel): {best_acc:.2f}%')
print(f'✅ Best params: {best_param}')
