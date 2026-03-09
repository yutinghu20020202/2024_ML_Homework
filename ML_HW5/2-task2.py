import numpy as np
from libsvm.svmutil import *

# 讀取資料
X_train = np.loadtxt('/data/yutinghu/ML_HW5/data-2/X_train.csv', delimiter=',')
Y_train = np.loadtxt('/data/yutinghu/ML_HW5/data-2/Y_train.csv', delimiter=',')
X_test = np.loadtxt('/data/yutinghu/ML_HW5/data-2/X_test.csv', delimiter=',')
Y_test = np.loadtxt('/data/yutinghu/ML_HW5/data-2/Y_test.csv', delimiter=',')

# 轉成 libsvm 格式
X_train = X_train.tolist()
Y_train = Y_train.flatten().tolist()
X_test = X_test.tolist()
Y_test = Y_test.flatten().tolist()

# Grid Search 參數
C_values = [0.1, 1, 10, 100] # C 是 SVM 的 soft margin 參數
gamma_values = [1e-4, 1e-3, 1e-2, 1e-1] # gamma 是 RBF 和 polynomial kernel 的參數
degree_values = [2, 3, 4]  # 只給 polynomial 用

# 儲存最佳結果
best_acc = 0
best_params = ""
best_kernel = ""

# 🔹 Linear kernel: 只調整 C
# 線性核函數公式：
# K(x_i, x_j) = x_i^T x_j
# 表示原始空間內直接做線性分類
print("\n--- Linear Kernel Grid Search ---")
for C in C_values:
    param = f'-s 0 -t 0 -c {C} -q'
    model = svm_train(Y_train, X_train, param)
    pred, acc, _ = svm_predict(Y_test, X_test, model)
    print(f"C={C} -> Accuracy: {acc[0]:.2f}%")
    # 紀錄最佳結果
    if acc[0] > best_acc:
        best_acc = acc[0]
        best_params = param
        best_kernel = "linear"

# 🔹 Polynomial kernel: 調整 C, γ, degree
# 多項式核函數公式：
# K(x_i, x_j) = (γ x_i^T x_j + r)^d
# 其中：
# - γ：控制輸入向量之間的內積縮放
# - r：偏移量（預設為 1）
# - d：多項式次數
# 這可以將資料映射到高維空間，學習非線性邊界
print("\n--- Polynomial Kernel Grid Search ---")
for C in C_values:
    for gamma in gamma_values:
        for degree in degree_values:
            param = f'-s 0 -t 1 -c {C} -g {gamma} -d {degree} -r 1 -q'
            model = svm_train(Y_train, X_train, param)
            pred, acc, _ = svm_predict(Y_test, X_test, model)
            print(f"C={C}, gamma={gamma}, degree={degree} -> Accuracy: {acc[0]:.2f}%")
            if acc[0] > best_acc:
                best_acc = acc[0]
                best_params = param
                best_kernel = "polynomial"

# 🔹 RBF kernel: 調整 C, γ
# RBF 核函數公式：
# K(x_i, x_j) = exp(-γ ||x_i - x_j||^2)
# 表示將資料映射到無限維空間，適合高度非線性的資料分佈
# - γ 越大表示越敏感（容易 overfit）
# - γ 越小表示模型越平滑（容易 underfit）
print("\n--- RBF Kernel Grid Search ---")
for C in C_values:
    for gamma in gamma_values:
        param = f'-s 0 -t 2 -c {C} -g {gamma} -q'
        model = svm_train(Y_train, X_train, param)
        pred, acc, _ = svm_predict(Y_test, X_test, model)
        print(f"C={C}, gamma={gamma} -> Accuracy: {acc[0]:.2f}%")
        if acc[0] > best_acc:
            best_acc = acc[0]
            best_params = param
            best_kernel = "rbf"

# 🔚 顯示最佳結果
print("\n✅ Best Kernel:", best_kernel)
print("✅ Best Accuracy:", best_acc)
print("✅ Best Parameters:", best_params)
