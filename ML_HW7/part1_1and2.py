import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from random import sample

# 資料夾
train_path = "/data/yutinghu/ML_HW7/Yale_Face_Database/Training"
output_path = "/data/yutinghu/ML_HW7/output_1"
os.makedirs(output_path, exist_ok=True)

# 讀圖函數
def load_images_labels(folder_path):
    images = []
    labels = []
    for fname in sorted(os.listdir(folder_path)):
        if fname.endswith(".pgm"):
            fpath = os.path.join(folder_path, fname)
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                images.append(img.flatten())
                # 根據檔名切出 subject01 等當 label
                label = fname.split('.')[0]
                labels.append(label)
                last_shape = img.shape
    return np.array(images).T, np.array(labels), last_shape

X_train, y_train, img_shape = load_images_labels(train_path)

# 中心化
mean_face = np.mean(X_train, axis=1, keepdims=True)
X_centered = X_train - mean_face

# PCA 小型共變異數矩陣
cov_small = X_centered.T @ X_centered
eigvals, eigvecs_small = np.linalg.eigh(cov_small)

eigvecs = X_centered @ eigvecs_small
eigvecs = eigvecs / np.linalg.norm(eigvecs, axis=0)
eigvecs = eigvecs[:, ::-1]
eigenfaces = eigvecs[:, :25]

# 儲存前 25 張 eigenfaces
plt.figure(figsize=(10, 10))
for i in range(25):
    plt.subplot(5, 5, i+1)
    plt.imshow(eigenfaces[:, i].reshape(img_shape), cmap='gray')
    plt.axis('off')
    plt.title(f'PC{i+1}')
plt.tight_layout()
plt.savefig(os.path.join(output_path, "pca_eigenfaces.png"))
plt.close()

# 重建隨機 10 張圖片
sample_idx = sample(range(X_train.shape[1]), 10)
plt.figure(figsize=(10, 4))
for i, idx in enumerate(sample_idx):
    coeffs = eigenfaces.T @ (X_train[:, idx] - mean_face.flatten())
    recon = eigenfaces @ coeffs + mean_face.flatten()
    plt.subplot(2, 5, i+1)
    plt.imshow(recon.reshape(img_shape), cmap='gray')
    plt.axis('off')
    plt.title(f'Recon {i+1}')
plt.tight_layout()
plt.savefig(os.path.join(output_path, "pca_recon_10samples.png"))
plt.close()

#----------------------------PCA(part1)-----------------------------#

# LDA：先用 PCA 降維再做 LDA
n_classes = len(np.unique(y_train))
n_components_lda = min(n_classes - 1, 25)  # LDA 最多 C-1 個

# 使用前 k 個 PCA 特徵做投影，避免維度過高導致 S_W 不可逆
k_pca = 100  # 可自行調整
X_pca = eigenfaces[:, :k_pca].T @ X_centered  # shape: (k_pca, n_samples)

# 計算 LDA 的類內與類間散布矩陣
def lda(X, labels):
    classes = np.unique(labels)
    mean_total = np.mean(X, axis=1, keepdims=True)

    S_W = np.zeros((X.shape[0], X.shape[0]))
    S_B = np.zeros((X.shape[0], X.shape[0]))

    for c in classes:
        X_c = X[:, labels == c]
        mean_c = np.mean(X_c, axis=1, keepdims=True)
        S_W += (X_c - mean_c) @ (X_c - mean_c).T
        n_c = X_c.shape[1]
        mean_diff = mean_c - mean_total
        S_B += n_c * (mean_diff @ mean_diff.T)

    eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(S_W) @ S_B)
    idx = np.argsort(-np.real(eigvals))
    eigvecs = np.real(eigvecs[:, idx])
    return eigvecs[:, :n_components_lda]

# 將 label string 轉為 int
from collections import defaultdict
label_map = defaultdict(lambda: len(label_map))
y_int = np.array([label_map[l] for l in y_train])

W_lda = lda(X_pca, y_int)

# Fisherfaces = PCA 基底 * LDA 投影
fisherfaces = eigenfaces[:, :k_pca] @ W_lda

# 顯示前 25 張 fisherfaces（不夠就補空圖）
plt.figure(figsize=(10, 10))
for i in range(25):
    plt.subplot(5, 5, i+1)
    if i < fisherfaces.shape[1]:
        plt.imshow(fisherfaces[:, i].reshape(img_shape), cmap='gray')
        plt.title(f'LD{i+1}')
    else:
        plt.imshow(np.zeros(img_shape), cmap='gray')
        plt.title('N/A')
    plt.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(output_path, "lda_fisherfaces.png"))
plt.close()

# Fisherfaces 重建：隨機選 10 張樣本
plt.figure(figsize=(10, 4))
for i, idx in enumerate(sample_idx):
    coeffs = fisherfaces.T @ (X_train[:, idx] - mean_face.flatten())
    recon = fisherfaces @ coeffs + mean_face.flatten()
    plt.subplot(2, 5, i+1)
    plt.imshow(recon.reshape(img_shape), cmap='gray')
    plt.axis('off')
    plt.title(f'Fisher {i+1}')
plt.tight_layout()
plt.savefig(os.path.join(output_path, "lda_recon_10samples.png"))
plt.close()

#----------------------------LDA(part1)-----------------------------#

from scipy.spatial.distance import cdist

# 載入測試資料
test_path = "/data/yutinghu/ML_HW7/Yale_Face_Database/Testing"
X_test, y_test, _ = load_images_labels(test_path)

# label 一致編碼
y_test_int = np.array([label_map[l] for l in y_test])

### ----------- PCA 模型識別 -----------
# 使用前 k 個 PCA 特徵投影訓練與測試資料
X_train_pca = eigenfaces.T @ (X_train - mean_face)
X_test_pca = eigenfaces.T @ (X_test - mean_face)

# KNN：計算距離並取最近的那一張
def knn_classify(X_train_proj, y_train, X_test_proj, k=1):
    dists = cdist(X_test_proj.T, X_train_proj.T, metric='euclidean')
    nearest = np.argsort(dists, axis=1)[:, :k]
    preds = []
    for n in nearest:
        votes = y_train[n]
        preds.append(np.bincount(votes).argmax())
    return np.array(preds)

# PCA 預測與準確率
pca_preds = knn_classify(X_train_pca, y_int, X_test_pca)
pca_acc = np.mean(pca_preds == y_test_int)
print(f"PCA Accuracy: {pca_acc:.4f}")

### ----------- LDA 模型識別 -----------
# 投影到 PCA → LDA 子空間
X_train_lda = W_lda.T @ X_train_pca
X_test_lda = W_lda.T @ X_test_pca

# LDA 預測與準確率
lda_preds = knn_classify(X_train_lda, y_int, X_test_lda)
lda_acc = np.mean(lda_preds == y_test_int)
print(f"LDA Accuracy: {lda_acc:.4f}")

#----------------------------PCA+Knn(part2)-----------------------------#
#----------------------------LDA+Knn(part2)-----------------------------#
