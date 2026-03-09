import os
import cv2
import numpy as np
from scipy.spatial.distance import cdist
from collections import defaultdict
from random import sample

# 載入影像
def load_images_labels(folder_path):
    images = []
    labels = []
    for fname in sorted(os.listdir(folder_path)):
        if fname.endswith(".pgm"):
            fpath = os.path.join(folder_path, fname)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            img = img / 255.0  # 將像素值標準化到 [0,1]
            if img is not None:
                images.append(img.flatten())
                label = fname.split('.')[0]
                labels.append(label)
                last_shape = img.shape
    return np.array(images).T, np.array(labels), last_shape

# 計算 Kernel Matrix（linear、poly、rbf）
def compute_kernel(X, kernel_type="rbf", gamma=1e-5, degree=3):
    X = X.T  # shape: (n_samples, n_features)
    if kernel_type == "linear":
        return X @ X.T
    elif kernel_type == "poly":
        return (X @ X.T + 1) ** degree
    elif kernel_type == "rbf":
        sq_dists = cdist(X, X, 'sqeuclidean')
        return np.exp(-gamma * sq_dists)
    else:
        raise ValueError("Unknown kernel type")

# 中心化 Kernel
def center_kernel(K):
    n = K.shape[0]
    one_n = np.ones((n, n)) / n
    return K - one_n @ K - K @ one_n + one_n @ K @ one_n

# Kernel PCA
def kernel_pca(K, n_components):
    eigvals, eigvecs = np.linalg.eigh(K)
    idx = np.argsort(-eigvals)
    eigvals = eigvals[idx][:n_components]
    eigvecs = eigvecs[:, idx][:, :n_components]
    return eigvecs * np.sqrt(1 / eigvals), eigvals, eigvecs

# 將測試資料投影進訓練的 kernel 空間
def project_test_kernel(X_train, X_test, X_train_raw, kernel_type="rbf", gamma=1e-5, degree=3):
    X_train = X_train_raw.T
    X_test = X_test.T
    gamma = 1 / X_train.shape[1]

    if kernel_type == "linear":
        return X_test @ X_train.T
    elif kernel_type == "poly":
        return (X_test @ X_train.T + 1) ** degree
    elif kernel_type == "rbf":
        sq_dists = cdist(X_test, X_train, 'sqeuclidean')
        return np.exp(-gamma * sq_dists)
    else:
        raise ValueError("Unknown kernel type")

# kNN 分類
def knn_classify(X_train_proj, y_train, X_test_proj, k=1):
    dists = cdist(X_test_proj, X_train_proj, metric='euclidean')
    nearest = np.argsort(dists, axis=1)[:, :k]
    preds = []
    for n in nearest:
        votes = y_train[n]
        preds.append(np.bincount(votes).argmax())
    return np.array(preds)

# Kernel LDA（直接在 kernel space 裡做）
def kernel_lda(K, labels, n_components):
    classes = np.unique(labels)
    n = len(labels)
    N_c = {c: np.where(labels == c)[0] for c in classes}

    one_n = np.ones((n, n)) / n
    K_centered = center_kernel(K)

    mean_total = np.mean(K_centered, axis=0, keepdims=True).T

    S_B = np.zeros((n, n))
    S_W = np.zeros((n, n))
    for c in classes:
        K_c = K_centered[:, N_c[c]]
        mean_c = np.mean(K_c, axis=1, keepdims=True)
        n_c = K_c.shape[1]
        S_B += n_c * (mean_c - mean_total) @ (mean_c - mean_total).T
        S_W += (K_c - mean_c) @ (K_c - mean_c).T

    eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(S_W) @ S_B)
    idx = np.argsort(-np.real(eigvals))
    eigvecs = np.real(eigvecs[:, idx[:n_components]])
    return eigvecs

# ---------- 開始主程式 ----------

train_path = "/data/yutinghu/ML_HW7/Yale_Face_Database/Training"
test_path = "/data/yutinghu/ML_HW7/Yale_Face_Database/Testing"

X_train, y_train, img_shape = load_images_labels(train_path)
X_test, y_test, _ = load_images_labels(test_path)
_
label_map = defaultdict(lambda: len(label_map))
y_train_int = np.array([label_map[l] for l in y_train])
y_test_int = np.array([label_map[l] for l in y_test])

# ---------- Kernel PCA ----------
for kernel in ["linear", "poly", "rbf"]:
    print(f"=== Kernel PCA ({kernel}) ===")
    K_train = compute_kernel(X_train, kernel)
    K_train_centered = center_kernel(K_train)
    eigvecs, eigvals, raw_eigvecs = kernel_pca(K_train_centered, n_components=25)
    X_train_kpca = eigvecs  # shape: (n_train, 25)

    # 測試資料 kernel
    K_test = project_test_kernel(X_train, X_test, X_train, kernel)  # (n_test, n_train)

    # 正確中心化測試資料的 kernel
    K_mean_rows = np.mean(K_train, axis=0)         # (n_train,)
    K_mean_all = np.mean(K_mean_rows)              # scalar
    K_test_centered = K_test.copy()                # (n_test, n_train)
    K_test_centered = (
        K_test
        - np.mean(K_train, axis=0)[None, :]
        - np.mean(K_test, axis=1)[:, None]
        + np.mean(K_train)
    )


    # 投影測試資料
    X_test_kpca = K_test_centered @ raw_eigvecs[:, :25]
    X_test_kpca = X_test_kpca * (1 / np.sqrt(eigvals))

    preds = knn_classify(X_train_kpca, y_train_int, X_test_kpca)
    acc = np.mean(preds == y_test_int)
    print(f"Kernel PCA Accuracy: {acc:.4f}")

# ---------- Kernel LDA ----------
for kernel in ["linear", "poly", "rbf"]:
    print(f"\n=== Kernel LDA ({kernel}) ===")
    K_train = compute_kernel(X_train, kernel)
    K_train_centered = center_kernel(K_train)
    lda_proj = kernel_lda(K_train, y_train_int, n_components=len(np.unique(y_train)) - 1)
    X_train_klda = lda_proj.T @ K_train_centered  # shape: (C-1, n_train)

    # 測試資料 kernel
    K_test = project_test_kernel(X_train, X_test, X_train, kernel)  # (n_test, n_train)

    # 中心化測試資料 kernel
    K_mean_rows = np.mean(K_train, axis=0)         # (n_train,)
    K_mean_all = np.mean(K_mean_rows)              # scalar
    K_test_centered = K_test.copy()
    K_test_centered = (
        K_test
        - np.mean(K_train, axis=0)[None, :]
        - np.mean(K_test, axis=1)[:, None]
        + np.mean(K_train)
    )

    # 投影
    X_test_klda = lda_proj.T @ K_test_centered.T  # (C-1, n_test)

    preds = knn_classify(X_train_klda.T, y_train_int, X_test_klda.T)
    acc = np.mean(preds == y_test_int)
    print(f"Kernel LDA Accuracy: {acc:.4f}")
