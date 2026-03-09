import numpy as np
from libsvm.svmutil import *

# 讀入 CSV 檔案為 numpy 陣列
# （灰階影像 28x28 已攤平成長度為 784 的向量）
X_train = np.loadtxt('/data/yutinghu/ML_HW5/data-2/X_train.csv', delimiter=',')
Y_train = np.loadtxt('/data/yutinghu/ML_HW5/data-2/Y_train.csv', delimiter=',')
X_test = np.loadtxt('/data/yutinghu/ML_HW5/data-2/X_test.csv', delimiter=',')
Y_test = np.loadtxt('/data/yutinghu/ML_HW5/data-2/Y_test.csv', delimiter=',')

# 確保是 numpy 陣列，且轉成 list 格式供 libsvm 使用
X_train = X_train.astype(float).tolist()
Y_train = Y_train.astype(float).flatten().tolist()
X_test = X_test.astype(float).tolist()
Y_test = Y_test.astype(float).flatten().tolist()

# 定義 kernel 類型：0=linear, 1=polynomial, 2=RBF
kernels = {
    'linear': 0, # 線性核函數
    'polynomial': 1, # 多項式核函數
    'rbf': 2 # RBF
}

# 逐一訓練每種 kernel 並評估準確率
for name, k in kernels.items():
    print(f'--- Training with {name} kernel ---')
    # SVM 訓練參數說明：
    # -s 0：C-SVC（支援向量分類）
    # -t k：指定 kernel 類型
    # -c 1：C 為 soft margin 參數（越大代表對錯誤容忍越小）
    # -q：靜音模式，不顯示訓練細節
    param = f'-s 0 -t {k} -c 1 -q' 
    # 使用 LIBSVM 訓練模型
    model = svm_train(Y_train, X_train, param)
    # 在測試資料上做預測，算準確率
    pred, acc, _ = svm_predict(Y_test, X_test, model)
    print(f'Accuracy with {name} kernel: {acc[0]:.2f}%\n')
