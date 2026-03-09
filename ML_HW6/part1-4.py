# 移除 sklearn 後的完整 Spectral & Kernel K-means 實作（含所有主程式）
import numpy as np
import imageio
import matplotlib.pyplot as plt
from PIL import Image
from numpy.linalg import eigh
from scipy.spatial.distance import cdist
from tqdm import tqdm
import time

# ========== 輔助函式 ==========
# 讀取圖片並取得座標與像素顏色
def load_image(path):
    img = Image.open(path).convert("RGB")
    img = np.array(img)
    h, w, _ = img.shape
    coords = np.indices((h, w)).transpose(1, 2, 0).reshape(-1, 2)
    colors = img.reshape(-1, 3)
    return coords, colors, h, w

# 計算圖像中點之間的 RBF kernel（空間距離+顏色距離）
def compute_kernel(coords, colors, gamma_s=1e-3, gamma_c=1e-3):
    spatial_dist = cdist(coords, coords, 'sqeuclidean')
    color_dist = cdist(colors, colors, 'sqeuclidean')
    return np.exp(-gamma_s * spatial_dist) * np.exp(-gamma_c * color_dist)

# 根據 label 給定顏色（自動產生 palette）
def colorize(labels, palette=None):
    n_clusters = np.max(labels) + 1
    if palette is None or len(palette) < n_clusters:
        np.random.seed(0)
        palette = [tuple(np.random.randint(0, 256, size=3)) for _ in range(n_clusters)]
    return np.array([palette[i] for i in labels], dtype=np.uint8)

# 儲存 GIF
def save_gif(frames, h, w, path):
    images = [Image.fromarray(frame.reshape(h, w, 3)) for frame in frames]
    imageio.mimsave(path, images, duration=0.5)

# ========== 自寫 k-means 與 Spectral Clustering ==========
# 手刻 k-means 分群函數，可用 random 或 k-means++ 初始化
def kmeans_manual(X, n_clusters=2, max_iter=20, init='random'):
    N = len(X)
    if init == 'kmeans++':
        centers = kmeans_plus_plus_init(X, n_clusters)
    else:
        centers = X[np.random.choice(N, n_clusters, replace=False)]

    labels = np.zeros(N, dtype=int)# 每個資料點初始群組標籤（全部設為 0）
    frames = []# 用來儲存每輪的分群結果，做成動畫用
    for _ in range(max_iter):
        dists = np.linalg.norm(X[:, None] - centers[None], axis=2)# 計算每個資料點到各中心點的距離矩陣（N × k）
        new_labels = np.argmin(dists, axis=1)# 根據最短距離指定群組（標籤為離自己最近的中心點 index）
        frames.append(colorize(new_labels))# 儲存這一輪的可視化
        if np.array_equal(new_labels, labels): # 如果這一輪跟上一輪的分群完全一樣，就提早終止（收斂）
            break
        labels = new_labels.copy()# 更新 labels
        for k in range(n_clusters): # 根據新分群結果，更新每個群的中心點（取該群所有點的平均）
            points = X[labels == k]# 第 k 群所有資料點
            if len(points) > 0:
                centers[k] = points.mean(axis=0)# 取平均作為新中心
    return labels, frames

# 計算對稱或非對稱圖拉普拉斯的特徵向量（前 k 個）
def get_eigen_features(K, norm_type='rw', n_clusters=2):
    D = np.diag(K.sum(axis=1))# 建立度矩陣 D（將每列的權重加總放在對角線上）
    if norm_type == 'rw':# 非對稱圖拉普拉斯 L_rw = I - D^-1 W
        L = np.eye(len(K)) - np.linalg.inv(D) @ K
    else:# 對稱圖拉普拉斯 L_sym = I - D^(-1/2) W D^(-1/2)
        D_sqrt_inv = np.diag(1 / np.sqrt(np.diag(D)))
        L = np.eye(len(K)) - D_sqrt_inv @ K @ D_sqrt_inv
    vals, vecs = eigh(L) # L 的特徵值與特徵向量
    U = vecs[:, :n_clusters] # 取前 k 個特徵向量
    return U / np.linalg.norm(U, axis=1, keepdims=True) # 對每個 row 做 L2-normalization

# spectral clustering + k-means 分群（含動畫）
def spectral_clustering_iter(K, n_clusters=2, norm_type='rw', max_iter=20, init='random'):
    U_norm = get_eigen_features(K, norm_type, n_clusters) # 取得經過 normalization 的特徵向量
    return kmeans_manual(U_norm, n_clusters, max_iter, init=init)# 用 k-means 在特徵空間中做分群

#  kernel k-means 分群演算法（可以用 k-means++ 初始化）
def kernel_kmeans(K, n_clusters=2, max_iter=20, init='random', coords=None):
    N = K.shape[0]
    labels = np.random.choice(n_clusters, N)
    gif_frames = []
    for _ in range(max_iter):# max_iter 次迭代更新
        E = np.zeros((n_clusters, N))
        for k in range(n_clusters):
            idx = (labels == k) # 找出第 k 群的資料點
            N_k = np.sum(idx)# 該群的資料點數
            if N_k == 0: continue# 如果某群是空的就跳過
            K_in = K[:, idx]  # 取該群對所有點的 kernel 值
            # 公式: E = k(x,x) - 2/N_k sum k(x,x_j) + 1/N_k^2 sum k(x_i,x_j)
            E[k] = K.diagonal() - 2 * K_in.mean(axis=1) + K_in[idx, :].mean()
        new_labels = np.argmin(E, axis=0)# 對每個資料點找出最小誤差的群組
        gif_frames.append(colorize(new_labels))# 記錄這一輪的分群結果
        if np.array_equal(new_labels, labels):
            
            break  # 如果群組沒變，提早結束
        labels = new_labels.copy()# 更新 labels
    return labels, gif_frames

#  k-means++ 初始化函數
def kmeans_plus_plus_init(X, n_clusters):
    N = len(X)
    centers = []
    centers.append(X[np.random.randint(N)])
    centers.append(X[np.random.randint(N)])  # 第一個中心點隨機選
    for _ in range(1, n_clusters):# 計算所有點到已選中心點的最短距離
        dists = np.min([np.linalg.norm(X - c, axis=1) for c in centers], axis=0)
        probs = dists**2 / np.sum(dists**2)# 機率越遠越高（平方距離）
        next_idx = np.random.choice(N, p=probs) # 按機率選下一個中心
        centers.append(X[next_idx])
    return np.array(centers)


# ========== 主程式 Part1 ~ Part4 ==========
# Part 1: 兩群分群 + 動畫
def run_all(path, output_prefix):
    coords, colors, h, w = load_image(path)
    K = compute_kernel(coords, colors)
    labels_k, frames_k = kernel_kmeans(K)
    save_gif(frames_k, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_kernel_kmeans.gif")
    labels_n, frames_n = spectral_clustering_iter(K, norm_type='sym')
    save_gif(frames_n, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_spectral_norm.gif")
    labels_r, frames_r = spectral_clustering_iter(K, norm_type='rw')
    save_gif(frames_r, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_spectral_ratio.gif")

# Part 2: 多群分群（3群與4群）
def run_part2(path, output_prefix, n_clusters_list=[3, 4]):
    coords, colors, h, w = load_image(path)
    K = compute_kernel(coords, colors)
    for n_clusters in n_clusters_list:
        labels_k, frames_k = kernel_kmeans(K, n_clusters=n_clusters)
        save_gif(frames_k, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_kernel_kmeans_{n_clusters}c.gif")
        labels_n, frames_n = spectral_clustering_iter(K, n_clusters=n_clusters, norm_type='sym')
        save_gif(frames_n, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_spectral_norm_{n_clusters}c.gif")
        labels_r, frames_r = spectral_clustering_iter(K, n_clusters=n_clusters, norm_type='rw')
        save_gif(frames_r, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_spectral_ratio_{n_clusters}c.gif")

# Part 3: 初始化比較（random 與 k-means++）
def run_part3(path, output_prefix):
    coords, colors, h, w = load_image(path)
    K = compute_kernel(coords, colors)

    print(f"\n⏱ {output_prefix}: Kernel K-means + random")
    start = time.time()
    labels_r, frames_r = kernel_kmeans(K, n_clusters=2, init='random')
    save_gif(frames_r, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_kernel_random.gif")
    print(f"Time: {time.time() - start:.2f} seconds")

    print(f"\n⏱ {output_prefix}: Kernel K-means + k-means++")
    start = time.time()
    labels_kpp, frames_kpp = kernel_kmeans(K, n_clusters=2, init='kmeans++', coords=coords)
    save_gif(frames_kpp, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_kernel_kpp.gif")
    print(f"Time: {time.time() - start:.2f} seconds")

    print(f"\n⏱ {output_prefix}: Spectral + random + norm")
    start = time.time()
    labels_p, frames_p = spectral_clustering_iter(K, n_clusters=2, norm_type='sym', init='random')
    save_gif(frames_p, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_spectral_norm_random.gif")
    print(f"Time: {time.time() - start:.2f} seconds")

    print(f"\n⏱ {output_prefix}: Spectral + k-means++ + norm")
    start = time.time()
    labels_sym_pp, frames_sym_pp = spectral_clustering_iter(K, n_clusters=2, norm_type='sym', init='kmeans++')
    save_gif(frames_sym_pp, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_spectral_norm_kpp.gif")
    print(f"Time: {time.time() - start:.2f} seconds")

    print(f"\n⏱ {output_prefix}: Spectral + random + ratio")
    start = time.time()
    labels_n, frames_n = spectral_clustering_iter(K, n_clusters=2, norm_type='rw', init='random')
    save_gif(frames_n, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_spectral_ratio_random.gif")
    print(f"Time: {time.time() - start:.2f} seconds")

    print(f"\n⏱ {output_prefix}: Spectral + k-means++ + ratio")
    start = time.time()
    labels_rw_pp, frames_rw_pp = spectral_clustering_iter(K, n_clusters=2, norm_type='rw', init='kmeans++')
    save_gif(frames_rw_pp, h, w, f"/data/yutinghu/ML_HW6/{output_prefix}_spectral_ratio_kpp.gif")
    print(f"Time: {time.time() - start:.2f} seconds")


# Part 4: 特徵空間視覺化圖
def run_part4(path, output_prefix):
    coords, colors, h, w = load_image(path)
    K = compute_kernel(coords, colors)
    U_sym = get_eigen_features(K, norm_type='sym')
    labels_sym, _ = kmeans_manual(U_sym)
    plt.figure()
    plt.scatter(U_sym[:, 0], U_sym[:, 1], c=labels_sym, cmap='coolwarm', s=3)
    plt.title("Normalized Cut Eigen Space")
    plt.savefig(f"/data/yutinghu/ML_HW6/{output_prefix}_eigenspace_norm.png")
    plt.close()
    U_rw = get_eigen_features(K, norm_type='rw')
    labels_rw, _ = kmeans_manual(U_rw)
    plt.figure()
    plt.scatter(U_rw[:, 0], U_rw[:, 1], c=labels_rw, cmap='coolwarm', s=3)
    plt.title("Ratio Cut Eigen Space")
    plt.savefig(f"/data/yutinghu/ML_HW6/{output_prefix}_eigenspace_ratio.png")
    plt.close()

# ========== 執行 ==========
run_all("/data/yutinghu/ML_HW6/image1.png", "image1")
run_all("/data/yutinghu/ML_HW6/image2.png", "image2")
run_part2("/data/yutinghu/ML_HW6/image1.png", "image1")
run_part2("/data/yutinghu/ML_HW6/image2.png", "image2")
run_part3("/data/yutinghu/ML_HW6/image1.png", "image1")
run_part3("/data/yutinghu/ML_HW6/image2.png", "image2")
run_part4("/data/yutinghu/ML_HW6/image1.png", "image1")
run_part4("/data/yutinghu/ML_HW6/image2.png", "image2")
